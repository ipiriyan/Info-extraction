# Multi-modal-Information-extraction-on-product-images-from-auction-websites
Using a multi-modal architecture to reading textual data in the form of ingredient lists from product images crawled from auction websites. 

## Layout
```
Configs/              model, dataset and training configs
notebooks/            exploratory notebooks
outputs/              saved training logs
scripts/              command line entry points
slurm/                cluster job scripts and their logs
src/info_extraction/  the package (loaders, models, utils)
```

## Setup
```
conda env create -f env.yml
conda activate yann_ip
pip install -e .
```
Text detection/recognition inference (`info_extraction.utils.inferencer`) also needs [MMOCR](https://github.com/open-mmlab/mmocr).

## Usage
Run everything from the repo root, since the config and data paths are relative to it.
```
# Download Pascal VOC 2007
python scripts/voc_init_train.py --target-dir ./data/ --split train

# Train the custom Faster R-CNN
python scripts/train.py Configs/cord_cfg1.yaml

# Train the torchvision Faster R-CNN
python scripts/frcnn_train.py Configs/torch_frcnn_cfg1.yaml
```
Training needs at least one CUDA GPU. Dataset locations are set in `Configs/_base_dataset_paths.yaml`.
