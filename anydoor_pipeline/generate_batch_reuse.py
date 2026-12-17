"""Prepare a batch with reusable detector/segmenter, then reuse AnyDoor."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import Sam2Model, Sam2Processor
from generate_synthetic import file_hash, valid_box
from groundingDino import GroundingDino, MODEL_ID as DINO_MODEL
from sam2 import MODEL_ID as SAM_MODEL


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--prepare-limit', type=int, default=0, help='Optional test limit for prepared jobs')
    args = ap.parse_args()
    out = args.output_dir.resolve(strict=True)
    plan = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
    target = plan['count']
    def completed():
        return sum(1 for p in out.glob('attempt-*/outputs.json') if (p.parent / 'generated_0000.png').is_file())
    status_path = out / 'status.json'
    def update(state, **extra):
        data = {'requested': target, 'completed': completed(), 'state': state, **extra}
        save_json(status_path, data)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')

    while completed() < target:
        needed = target - completed()
        if args.prepare_limit:
            needed = min(needed, args.prepare_limit)
        update('preparing', prepared=0, needed=needed)
        detector = GroundingDino()
        source = ROOT / '.models' / 'sam2.1-hiera-tiny'
        processor = Sam2Processor.from_pretrained(str(source))
        sam = Sam2Model.from_pretrained(str(source)).to('cuda').eval()
        jobs = []
        for i, pair in enumerate(plan['pairs'], 1):
            run = out / f'attempt-{i:04d}'
            if (run / 'outputs.json').is_file() and (run / 'generated_0000.png').is_file():
                continue
            failure = out / f'attempt-{i:04d}.prepare-failed.txt'
            if failure.exists() or (run / 'generation_error.txt').exists():
                continue
            required = ['metadata.json', 'reference.png', 'background.png', 'reference_mask.png', 'placement_mask.png']
            if run.exists() and not all((run / name).is_file() for name in required):
                continue
            try:
                if not run.exists():
                    ref_path, bg_path = Path(pair['reference']), Path(pair['background'])
                    with Image.open(ref_path) as f:
                        ref = f.convert('RGB')
                    with Image.open(bg_path) as f:
                        bg = f.convert('RGB')
                    rd = detector.detect(ref, 'insect', 0.25)
                    pd = detector.detect(bg, 'leaf', 0.25)
                    if not valid_box(rd['box'], ref):
                        raise ValueError('Invalid insect detection box')
                    inputs = processor(images=ref, input_boxes=[[list(map(float, rd['box']))]], return_tensors='pt').to('cuda')
                    with torch.inference_mode():
                        pred = sam(**inputs, multimask_output=False)
                    masks = processor.post_process_masks(pred.pred_masks.cpu(), inputs['original_sizes'].cpu())
                    mask = masks[0][0, 0].numpy().astype(np.uint8)
                    del inputs, pred, masks
                    ys, xs = np.nonzero(mask)
                    if not len(xs):
                        raise ValueError('Empty SAM mask')
                    aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
                    x1, y1, x2, y2 = pd['box']
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(bg.width, x2), min(bg.height, y2)
                    width = min((x2 - x1) * 0.12, (y2 - y1) * 0.12 * aspect)
                    height = width / aspect
                    cx, cy = (x1+x2)/2, (y1+y2)/2
                    box = [round(cx-width/2), round(cy-height/2), round(cx+width/2), round(cy+height/2)]
                    if box[2]-box[0] < 8 or box[3]-box[1] < 8:
                        raise ValueError('Placement box is too small')
                    run.mkdir()
                    ref.save(run / 'reference.png')
                    bg.save(run / 'background.png')
                    Image.fromarray(mask * 255).save(run / 'reference_mask.png')
                    pm = Image.new('L', bg.size)
                    ImageDraw.Draw(pm).rectangle(box, fill=255)
                    pm.save(run / 'placement_mask.png')
                    save_json(run / 'metadata.json', {'reference': str(ref_path), 'reference_sha256': file_hash(ref_path),
                              'background': str(bg_path), 'background_sha256': file_hash(bg_path),
                              'reference_detection': rd, 'placement_detection': pd, 'placement_box_xyxy': box,
                              'reference_prompt': 'insect', 'placement_prompt': 'leaf', 'placement_scale': 0.12,
                              'threshold': 0.25, 'seed': pair['seed'], 'count': 1,
                              'grounding_dino_model': DINO_MODEL, 'sam2_model': SAM_MODEL,
                              'note': 'Review before training and verify source provenance.'})
                jobs.append({'run_dir': str(run), 'seed': pair['seed']})
                update('preparing', prepared=len(jobs), needed=needed)
                print(f'Prepared {len(jobs)}/{needed}: {run.name}', flush=True)
                if len(jobs) >= needed:
                    break
            except Exception:
                failure.write_text(traceback.format_exc(), encoding='utf-8')
                print(f'Preparation failed for attempt {i}; details in {failure}', flush=True)
        del detector, sam, processor
        gc.collect()
        torch.cuda.empty_cache()
        if not jobs:
            update('insufficient_source_pairs')
            raise SystemExit('No more usable source pairs')
        job_file = out / 'prepared-jobs.json'
        save_json(job_file, jobs)
        update('generating', prepared=len(jobs))
        anydoor = ROOT.parent / 'AnyDoor'
        command = [str(anydoor / '.venv' / 'Scripts' / 'python.exe'), str(SCRIPT_DIR / 'anyDoor.py'),
                   '--anydoor-dir', str(anydoor), '--batch-file', str(job_file)]
        subprocess.run(command, cwd=anydoor, check=True)
        if args.prepare_limit:
            update('test_complete', prepared=len(jobs))
            return
    update('complete')


if __name__ == '__main__':
    main()
