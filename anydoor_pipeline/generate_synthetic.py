"""Generate reviewable insect composites using Grounding DINO, SAM 2 and AnyDoor."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
from PIL import Image, ImageDraw
import torch

from groundingDino import GroundingDino, MODEL_ID as DINO_MODEL
from sam2 import segment_box, MODEL_ID as SAM_MODEL


def valid_box(box, image):
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Sharpshooter reference image")
    parser.add_argument("--background", type=Path, required=True, help="Background photograph")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for reviewable outputs")
    parser.add_argument("--anydoor-dir", type=Path, default=ROOT.parent / "AnyDoor")
    parser.add_argument("--reference-prompt", default="insect")
    parser.add_argument("--reference-box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="Optional reference box in pixels")
    parser.add_argument("--placement-prompt", default="leaf")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--placement-scale", type=float, default=0.35, help="Fraction of detected region width used for the insect box")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.placement_scale <= 1 or not 0 <= args.threshold <= 1 or args.count < 1:
        parser.error("placement-scale must be in (0, 1], threshold in [0, 1], and count positive")
    if args.seed < 0 or args.seed + args.count - 1 > 2**32 - 1:
        parser.error("seed and seed + count - 1 must be between 0 and 2^32 - 1")
    if not torch.cuda.is_available():
        parser.error("CUDA is not available in the project environment")
    ref_path, bg_path = args.reference.resolve(strict=True), args.background.resolve(strict=True)
    out = args.output_dir.resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}; choose a new directory")
    if any(part.lower() in {"validation", "val", "test"} for part in out.parts):
        parser.error("Output must not be placed inside a validation or test directory")
    for source in (ref_path, bg_path):
        if any(part.lower() in {"validation", "val", "test"} for part in source.parts):
            parser.error(f"Source is in a validation/test folder: {source}")
    anydoor = args.anydoor_dir.resolve(strict=True)
    python = anydoor / ".venv" / "Scripts" / "python.exe"
    if not python.is_file() or not (anydoor / "checkpoints" / "anydoor-pruned.ckpt").is_file():
        parser.error(f"AnyDoor environment or checkpoint missing in {anydoor}")
    with Image.open(ref_path) as f:
        reference = f.convert("RGB")
    with Image.open(bg_path) as f:
        background = f.convert("RGB")
    print("Detecting reference and placement region with Grounding DINO...", flush=True)
    detector = GroundingDino()
    ref_detection = ({"box": args.reference_box, "score": None, "label": "manual"}
                     if args.reference_box else detector.detect(reference, args.reference_prompt, args.threshold))
    placement = detector.detect(background, args.placement_prompt, args.threshold)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    box = ref_detection["box"]
    if not valid_box(box, reference):
        raise ValueError(f"Reference box outside image: {box}")
    print("Segmenting the reference with SAM 2...", flush=True)
    mask = segment_box(reference, box)
    gc.collect()
    torch.cuda.empty_cache()
    ys, xs = np.nonzero(mask)
    aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    x1, y1, x2, y2 = placement["box"]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(background.width, x2), min(background.height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Grounding DINO returned an invalid placement box")
    width = min((x2 - x1) * args.placement_scale, (y2 - y1) * args.placement_scale * aspect)
    height = width / aspect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    target_box = [round(cx - width / 2), round(cy - height / 2), round(cx + width / 2), round(cy + height / 2)]
    if target_box[2] - target_box[0] < 8 or target_box[3] - target_box[1] < 8:
        raise ValueError("Placement box is too small; choose a larger region or scale")
    out.mkdir(parents=True)
    reference.save(out / "reference.png")
    background.save(out / "background.png")
    Image.fromarray(mask * 255).save(out / "reference_mask.png")
    placement_mask = Image.new("L", background.size)
    ImageDraw.Draw(placement_mask).rectangle(target_box, fill=255)
    placement_mask.save(out / "placement_mask.png")
    metadata = {"reference": str(ref_path), "reference_sha256": file_hash(ref_path),
                "background": str(bg_path), "background_sha256": file_hash(bg_path),
                "reference_detection": ref_detection, "placement_detection": placement,
                "placement_box_xyxy": target_box, "reference_prompt": args.reference_prompt,
                "placement_prompt": args.placement_prompt, "placement_scale": args.placement_scale,
                "threshold": args.threshold, "seed": args.seed, "count": args.count,
                "grounding_dino_model": DINO_MODEL, "sam2_model": SAM_MODEL,
                "note": "Review images and masks before using for training; exclude validation/test sources."}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Generating composites with AnyDoor...", flush=True)
    subprocess.run([str(python), str(SCRIPT_DIR / "anyDoor.py"), "--anydoor-dir", str(anydoor),
                    "--run-dir", str(out), "--count", str(args.count), "--seed", str(args.seed)],
                   check=True, cwd=str(anydoor))


if __name__ == "__main__":
    main()
