# Windows setup

Open a PowerShell terminal in this project directory. The project-local Python
environment is `.venv`, and `uv` is in `.tools`.

Check the GPU with:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

To update the environment from the project lockfile, run:

```powershell
.\.tools\uv.exe sync
```

On Windows the lockfile uses the PyTorch CUDA 13.0 packages. The StyleGAN3
training extensions also need the CUDA 13.0 toolkit and Visual Studio 2022 C++
Build Tools. A GPU check or training dry run alone does not verify those
extensions.

The shared `gwss_train_256.zip` dataset is expected at
`data/processed/stylegan/gwss_train_256.zip`. Check training configuration with:

```powershell
.\.venv\Scripts\python.exe stylegan3\train.py --outdir=data\smoke-runs --cfg=stylegan3-t --data=data\processed\stylegan\gwss_train_256.zip --gpus=1 --batch=4 --gamma=2 --metrics=none --dry-run
```

This only validates the configuration and dataset; it does not train a model.
The preprocessing and classifier scripts also require the raw data described
in the project README under `data/raw`.
