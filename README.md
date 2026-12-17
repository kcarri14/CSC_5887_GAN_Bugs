# CSC_5887_GAN_Bugs

For the latest local experiment, its dataset composition, results, and known
provenance limitations, see [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md).

## Project files

- `anydoor_pipeline/groundingDino.py`, `sam2.py`, `anyDoor.py` and `generate_synthetic.py` form
  the Grounding DINO → SAM 2 → AnyDoor generation pipeline.
- `generate_candidate_batch.py` creates a randomized batch plan and runs the
  original per-image workflow. `generate_batch_reuse.py` processes an existing
  batch plan with model reuse. Plans contain absolute source paths, so they
  must be adapted when moving a batch to another computer.
- `main.py` provides the original dataset preparation utilities.
  `prepare_gwss_classifier_experiment.py` records the source selection for the
  reviewed local experiment; its paths and counts are specific to this setup.
- `classifier.py` defines the EfficientNet classifier.
  `run_gwss_classifier_experiment.py` ran the local experiment using a separate
  output location so the existing `outputs/best_classifier.pth` is preserved.
  Its output path is specific to that run and it refuses to overwrite it.
- [WINDOWS_SETUP.md](WINDOWS_SETUP.md) documents the local Windows environment.

Local datasets, model caches, and new experiment output directories are ignored
by Git. Share the data, selected images, and desired results separately when
collaborating; the already tracked checkpoint remains tracked.

## Package Manager

We use **uv** for package management

- run `uv sync` to update the project's environment

## Data

1. Get the data from the google drive and unzip it
2. There are also .zip files in the first zip so unzip those as well
3. Check and update the dataset paths in `main.py` before running it. On this
   laptop the IP102 images are in `data/raw/ip102_images/ip102_images/` and the
   real GWSS split is in `data/processed/gwss_real_split/`; these do not match
   all of the defaults in `main.py`.
4. Run classifier.py
5. Run in the terminal
```
uv run python stylegan3/dataset_tool.py \
  --source=data/processed/stylegan/broad_insects \
  --dest=data/processed/stylegan/broad_insects_256.zip \
  --resolution=256x256

uv run python stylegan3/dataset_tool.py \
  --source=data/processed/split_all/train/gwss \
  --dest=data/processed/stylegan/gwss_train_256.zip \
  --resolution=256x256
```
6. Train StyleGAN3 separately with a compatible NVIDIA CUDA GPU and the
   required CUDA and compiler toolchain; see [WINDOWS_SETUP.md](WINDOWS_SETUP.md).

## AnyDoor synthetic images on Windows

`anydoor_pipeline/generate_synthetic.py` uses Grounding DINO to locate the reference insect
and a background region, SAM 2.1 to segment the reference, and the separate
`../AnyDoor` environment to produce a composite. The setup on this laptop
uses the CUDA-enabled project environment, the local models under `.models`,
and the AnyDoor checkpoint under `../AnyDoor/checkpoints`.

Run from the project directory in PowerShell, using your own **training-split**
reference and background images:

```powershell
.\.venv\Scripts\python.exe anydoor_pipeline\generate_synthetic.py `
  --reference "path\to\train\sharpshooter.jpg" `
  --background "path\to\train\background.jpg" `
  --placement-prompt "leaf" `
  --output-dir "data\generated\anydoor\run-001" `
  --count 4 --seed 42
```

If the automatic reference detection is inaccurate, provide a pixel box with
`--reference-box X1 Y1 X2 Y2`. The placement is a smaller rectangle centered
in the highest-scoring detected background region; adjust `--placement-scale`
and the prompt for the scene. Failure to find the requested object or region
stops the run rather than silently placing it elsewhere. The output directory
must not exist already.

The output includes the source images, the SAM mask, the placement mask,
generated images, and metadata containing source hashes, detections and seeds.
Review both masks and generated insects before use. The generated images are
not automatically added to the classifier. After review, copy selected
`generated_*.png` files into `data/processed/split_all/train/gwss`; retain the
baseline training data separately for a fair comparison. Never generate from
validation or test references or backgrounds. The path check catches sources
in folders named `validation`, `val`, or `test`, but cannot detect copies of
held-out images in other folders, so source provenance still needs checking.
The placement rectangle is an input hint, not a verified detection annotation.


