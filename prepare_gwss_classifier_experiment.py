"""Prepare the reviewed GWSS augmentation experiment and official IP102 splits."""
import hashlib
import json
from pathlib import Path
import random
import shutil

import main as dataset_tools

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUTPUT = DATA / 'processed' / 'split_all'
REAL = DATA / 'processed' / 'gwss_real_split'
BATCH = DATA / 'generated' / 'anydoor' / 'candidates-300-20261217'
REVIEW = BATCH / 'images-for-review'
STYLEGAN = DATA / 'combined_gwss'
SEED = 42


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'{OUTPUT} already exists; preserving it')
    selected = sorted(REVIEW.glob('*.png'))
    if not selected:
        raise ValueError('No reviewed images found')
    real = {s: sorted((REAL / s / 'gwss').glob('*')) for s in ('train', 'validation', 'test')}
    if [len(real[s]) for s in real] != [71, 15, 16]:
        raise ValueError('The real GWSS split does not have the required 71/15/16 sizes')
    needed = 289 - len(real['train']) - len(selected)
    if needed < 0:
        raise ValueError('Reviewed images plus real training images exceed 289')
    used_refs = set()
    anydoor = []
    for image in selected:
        run = BATCH / image.stem
        original = run / 'generated_0000.png'
        metadata = json.loads((run / 'metadata.json').read_text(encoding='utf-8'))
        if not original.is_file() or digest(original) != digest(image):
            raise ValueError(f'Review image does not match a generated candidate: {image}')
        used_refs.add(Path(metadata['reference']).resolve())
        anydoor.append((image, metadata))
    candidates = [p for p in sorted(STYLEGAN.glob('*.png')) if p.resolve() not in used_refs]
    if len(candidates) < needed:
        raise ValueError('Not enough distinct StyleGAN reference files')
    style = random.Random(SEED).sample(candidates, needed)
    # The published IP102 split files are reused exactly as supplied.
    dataset_tools.reg_img_dir = DATA / 'raw' / 'ip102_images' / 'ip102_images'
    dataset_tools.files_dir = DATA / 'raw' / 'training_split'
    dataset_tools.class_file = DATA / 'raw' / 'classes.txt'
    dataset_tools.output_split_all = OUTPUT
    dataset_tools.organize_dataset()
    manifest = {'seed': SEED, 'target_gwss_train': 289, 'files': [],
                'note': 'Synthetic source model and background provenance must be verified against held-out images.'}
    def copy(source, split, prefix, kind, metadata=None):
        destination = OUTPUT / split / 'gwss' / (prefix + source.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copy2(source, destination)
        row = {'split': split, 'kind': kind, 'source': str(source),
               'destination': str(destination), 'sha256': digest(source)}
        if metadata is not None:
            row['anydoor_reference'] = metadata['reference']
            row['anydoor_background'] = metadata['background']
        manifest['files'].append(row)
    for split, files in real.items():
        for image in files:
            copy(image, split, 'real_', 'real')
    for image, metadata in anydoor:
        copy(image, 'train', 'anydoor_', 'anydoor', metadata)
    for image in style:
        copy(image, 'train', 'stylegan_', 'stylegan')
    manifest['counts'] = {'train_real': len(real['train']), 'train_anydoor': len(anydoor),
                          'train_stylegan': len(style), 'validation_real': len(real['validation']),
                          'test_real': len(real['test'])}
    (OUTPUT / 'gwss_experiment_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest['counts'], indent=2), flush=True)


if __name__ == '__main__':
    main()
