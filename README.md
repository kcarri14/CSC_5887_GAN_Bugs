# CSC_5887_GAN_Bugs

## Package Manager

We use **uv** for package management

- run `uv sync` to update the project's environment

## Data

1. Get the data from the google drive and unzip it
2. There are also .zip files in the first zip so unzip those as well
3. Run main.py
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
6. Ok so now you have to run the styleGAN but it doent work unless you have an NVIDIA GPU so I will figure that out later


