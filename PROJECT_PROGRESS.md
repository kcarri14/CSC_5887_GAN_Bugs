# Project progress report

**Current update: December 17, 2026**

- Generated 100 AnyDoor candidates from StyleGAN GWSS references and grape-leaf
  backgrounds. After manual review, 40 were selected. Contact sheets are in
  `outputs/anydoor-review-grids/`.
- Prepared the classifier dataset with 71 real, 40 reviewed AnyDoor, and 178
  StyleGAN GWSS images for training; validation and test contain 15 and 16 real
  GWSS images, respectively. The IP102 images use their supplied splits. The
  GWSS selection and source paths are in
  `data/processed/split_all/gwss_experiment_manifest.json`.
- Completed an eight-epoch EfficientNet-B0 run. Its test accuracy was 67.46%;
  GWSS test precision was 0.42, recall 0.81, and F1 0.55 (16 test images).
  The checkpoint and full log are in `outputs/gwss-augmented-20261217/`.
- The origins of the StyleGAN training data and grape-leaf backgrounds still
  need verification against the held-out images before interpreting the
  evaluation as fully independent. A comparable baseline is needed to isolate
  the effect of synthetic data.

The sections below are the **December 9, 2026 historical snapshot**. Their
remaining-work list and file locations reflect that date, not the current state.

## Goal

Create additional glassy-winged sharpshooter images and evaluate whether they
improve a downstream insect classifier. The planned workflow uses StyleGAN3
for insect generation, SAM 2 for foreground masks, Grounding DINO for
placement regions, and AnyDoor for composites.

## What is working

- Cloned the project and its StyleGAN3 submodule. A project-local Python
  environment is installed, and CUDA-enabled PyTorch successfully performed a
  calculation on the laptop's NVIDIA GeForce RTX 5070 Ti GPU.
- Installed CUDA 13.0 and Microsoft C++ build tools. StyleGAN3 recognized the
  prepared GWSS dataset in a **dry run**: 71 images at 256 x 256 pixels.
- Set up AnyDoor in a separate environment. Its bundled sample generated an
  image on the GPU; peak PyTorch GPU memory allocation was 9.25 GiB with
  memory-saving mode enabled.
- Connected Grounding DINO, SAM 2.1, and AnyDoor in `anydoor_pipeline/generate_synthetic.py`.
  An end-to-end test detected a real sharpshooter and an example tree branch,
  segmented the insect, and generated a composite. A separate two-image test
  produced distinct outputs using different seeds.
- Generation saves reference and placement masks, detection results, source
  file hashes, and seeds. Outputs are kept separate for review instead of
  being automatically added to the classifier's training set.

## Still to do

- The shared raw-data archive `data.zip` is downloaded but has **not** been
  unpacked into the project's expected data folders. The complete real
  training, validation, and test datasets have not been prepared here.
- StyleGAN3 training has **not** been verified or run: the dry run checked
  its configuration and dataset, not its GPU extensions or model training.
  The sample pipeline test used a real GWSS photo, not a StyleGAN-generated
  insect.
- Supply suitable training-split reference insects and background photos, then
  generate and manually review a larger set of candidates. The example
  composite is a functionality test, not a validated training example.
- Train and evaluate the baseline and augmented classifiers. No evidence yet
  shows that the synthetic images improve accuracy, recall, or other metrics.
  Keep validation and test images real and keep their sources out of synthetic
  generation. The pipeline rejects paths in folders named `validation`, `val`,
  or `test`, but cannot detect held-out images copied elsewhere.

## Where to start

- `README.md` describes the generation command and its inputs.
- `data/generated/anydoor/smoke-001/generated_0000.png` is the end-to-end test
  image; the same folder contains its masks and `metadata.json`.
- `WINDOWS_SETUP.md` contains the project environment and GPU-check commands.
- The AnyDoor checkout is the sibling `../AnyDoor` directory. Project and
  AnyDoor code changes are local and uncommitted. Git was available through
  Codex's bundled copy; a standalone Git installation was not verified.
