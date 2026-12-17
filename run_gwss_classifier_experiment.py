"""Run the existing classifier, preserving previous checkpoints and output."""
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('TORCH_HOME', str(ROOT / '.cache' / 'torch'))

import numpy as np
import torch
import classifier


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing an unexpectedly slow CPU run')
    run_dir = ROOT / 'outputs' / 'gwss-augmented-20261217'
    run_dir.mkdir(parents=True, exist_ok=True)
    classifier.data = ROOT / 'data' / 'processed' / 'split_all'
    classifier.model_path = run_dir / 'best_classifier.pth'
    if classifier.model_path.exists():
        raise FileExistsError('Experiment checkpoint already exists; preserving it')
    if not (classifier.data / 'gwss_experiment_manifest.json').is_file():
        raise FileNotFoundError('Dataset preparation did not finish')
    np.set_printoptions(threshold=sys.maxsize)
    original_epoch = classifier.run_epoch
    def timed_epoch(*args, **kwargs):
        label = 'training' if kwargs.get('optimizer') is not None else 'validation'
        print(f'Starting {label} pass...', flush=True)
        start = time.perf_counter()
        result = original_epoch(*args, **kwargs)
        print(f'{label.capitalize()} pass took {(time.perf_counter()-start)/60:.1f} minutes', flush=True)
        return result
    classifier.run_epoch = timed_epoch
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Data:', classifier.data, flush=True)
    print('Checkpoint:', classifier.model_path, flush=True)
    classifier.main()


if __name__ == '__main__':
    main()
