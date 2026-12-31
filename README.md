# Multi-modal Information Extraction on Product Images from Auction Websites

Detects and reads text, such as ingredient lists, in product images crawled from auction websites. Text regions are found with a Faster R-CNN detector (VGG16 backbone) and then transcribed with an [MMOCR](https://github.com/open-mmlab/mmocr) recognition model.

The repository contains:

- a custom Faster R-CNN implementation, and a torchvision Faster R-CNN to compare it against
- dataset loaders for [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) and Pascal VOC 2007
- YAML-configured multi-GPU training, COCO-style mAP evaluation and checkpointing
- an inference wrapper that combines detection and recognition

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Data and weights](#data-and-weights)
- [Training](#training)
- [Configuration](#configuration)
- [Inference](#inference)
- [Results](#results)
- [Running on Slurm](#running-on-slurm)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Requirements

- Linux with at least one NVIDIA GPU (training uses the NCCL backend, so there is no CPU mode)
- Python 3.8 or newer
- Enough RAM to hold the decoded dataset once **per GPU process**. The included Slurm jobs request 30–40 GB.

## Installation

```bash
git clone https://github.com/ipiriyan/Multi-modal-Information-extraction-on-product-images-from-auction-websites.git
cd Multi-modal-Information-extraction-on-product-images-from-auction-websites

python -m venv .venv
source .venv/bin/activate
```

Install the PyTorch and torchvision build for your CUDA version using the [PyTorch selector](https://pytorch.org/get-started/locally/), then install this package:

```bash
pip install -e .
```

Alternatively, create a conda environment with everything except the `inference` extra:

```bash
conda env create -f env.yml
conda activate yann_ip
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

| Extra | Command | Needed for |
| --- | --- | --- |
| `notebooks` | `pip install -e ".[notebooks]"` | Jupyter notebooks |
| `inference` | `pip install -e ".[inference]"` | `info_extraction.utils.inferencer` |

MMOCR also needs versions of MMEngine, MMCV and MMDetection that match your PyTorch build. Follow the [MMOCR installation guide](https://mmocr.readthedocs.io/en/latest/get_started/install.html) before installing the `inference` extra.

## Data and weights

Run all commands from the repository root, because config and data paths are relative to it. Dataset locations are set in `Configs/_base_dataset_paths.yaml`. `data/` is ignored by git.

### CORD v2

The loader expects the parquet files directly inside `data/cordv2/`, with their original names:

```bash
pip install -U huggingface_hub
hf download naver-clova-ix/cord-v2 --repo-type dataset --include "data/*.parquet" --local-dir data/cordv2_download
mkdir -p data/cordv2
mv data/cordv2_download/data/*.parquet data/cordv2/
```

### Pascal VOC 2007

Download both splits. Validation during training reads the test split.

```bash
python scripts/voc_init_train.py --target-dir ./data/ --split train
python scripts/voc_init_train.py --target-dir ./data/ --split test
```

Keep the trailing slash on `--target-dir`.

### VGG16 weights

`scripts/train.py` loads ImageNet weights from a local file:

```bash
mkdir -p data/pretrained/vgg16
curl -L -o data/pretrained/vgg16/vgg16-397923af.pth https://download.pytorch.org/models/vgg16-397923af.pth
```

`scripts/frcnn_train.py` downloads its own copy through torchvision.

## Training

```bash
# Custom Faster R-CNN on CORD
python scripts/train.py Configs/custom_cord_cfg3.yaml

# Custom Faster R-CNN on VOC 2007
python scripts/train.py Configs/custom_voc_cfg1.yaml

# torchvision Faster R-CNN on CORD
python scripts/frcnn_train.py Configs/torch_frcnn_cfg1.yaml
```

| Argument | Description |
| --- | --- |
| `config` | Path to the experiment YAML (required) |
| `--socket` | Port for distributed training. Defaults to `28960` (`train.py`) or `28961` (`frcnn_train.py`). |
| `--resume-path` | Checkpoint to resume from, such as `checkpoint_20.pt`. See [Known limitations](#known-limitations) first. |

One process starts per visible GPU. To choose GPUs, set `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py Configs/custom_cord_cfg3.yaml
```

### Outputs

Files are written to the config's `SAVE_PATH_CHECKPOINT` and `SAVE_PATH_BEST`:

| File | Contents |
| --- | --- |
| `Best_Model/best_model.pt` | Checkpoint with the highest validation mAP |
| `checkpoint_<epoch>.pt` | Checkpoint every `SAVE_ENTRY` epochs and at the final epoch |
| `settings.yaml` | Fully resolved config, needed to rebuild the model |
| `log.txt` | `epoch=loss=mAP` every `LOG_ENTRY` epochs (mAP is `-1` if not evaluated) |

Use new save paths for each experiment. Reusing them overwrites checkpoints and appends to `log.txt`.

## Configuration

Settings are merged in this order, with later files taking priority:

1. `Configs/_base_dataset_paths.yaml`
2. `Configs/_base_model_config.yaml`
3. the experiment config passed on the command line

To add an experiment, copy an existing config and change only what differs from the base.

| Key | Description |
| --- | --- |
| `DATASET` | `cordv2` or `voc2007` |
| `CLASS_TYPE` | CORD label grouping: `text`, `price` or `all` |
| `BATCH`, `VAL_BATCH` | Images per GPU. `train.py` uses `BATCH` for validation too. |
| `EPOCHS`, `VAL_EPOCH` | Training length and validation interval |
| `OPT_TYPE` | `SGD` or `ADAM` (`train.py` only; `frcnn_train.py` always uses SGD) |
| `L_RATE`, `STEP_SIZE`, `GAMMA` | Learning rate and step decay |
| `MIN_SIZE`, `MAX_SIZE` | Image resize limits (custom model only) |
| `ANCHOR_SCALES`, `ANCHOR_RATIOS` | Anchor shapes; use larger scales for VOC than for text |
| `TRANSFORMS` | Any of `totensor`, `horizontalflip`, `verticalflip` |
| `SAVE_PATH_CHECKPOINT`, `SAVE_PATH_BEST` | Output directories |

`NUM_CLASSES` is always replaced by the number of classes in the dataset, including background.

## Inference

`Inferencer` runs a detector, crops each detected region and passes the crops to an MMOCR recogniser (`satrn` or `crnn`). This example uses a trained custom detector:

```python
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from info_extraction.models.faster_rcnn_detector import FRCNNDetector
from info_extraction.utils.config_loader import ConfigLoader
from info_extraction.utils.inferencer import Inferencer

run_dir = "Saved_Models/custom_cordv2_price_E40_lr0.009"
device = torch.device("cuda")

# Use the saved settings so that the class count matches the checkpoint
settings = ConfigLoader(f"{run_dir}/settings.yaml")
settings.setValue("PRETRAINED", False)

detector = FRCNNDetector(settings)
checkpoint = torch.load(f"{run_dir}/Best_Model/best_model.pt", map_location=device)
detector.load_state_dict(checkpoint["model_dict"])
detector.to(device).eval()

inferencer = Inferencer(det_model=detector, rec_model="satrn", print_vis=False, device=device)

image = to_tensor(Image.open("product.jpg").convert("RGB")).to(device)
with torch.no_grad():
    results = inferencer([image])
```

There is one result per image, with the keys `boxes`, `scores`, `text` and `text_scores`. Load checkpoints only from sources you trust.

## Results

Best validation mAP in each training log in `outputs/` (CORD v2, VGG16 backbone, one GPU, batch size 1, initial learning rate 0.009):

| Log | Image size | Epochs | Best epoch | mAP | mAP@50 | mAP@75 |
| --- | --- | --- | --- | --- | --- | --- |
| `cord_b1_e40_lr0.009.txt` | 400–800 | 40 | 24 | **57.8** | 87.7 | 67.2 |
| `cord_0.009v2.txt` | 512×512 | 30 | 26 | 52.5 | 85.3 | 58.7 |
| `cord_0.009_s12.txt` | 512×512 | 30 | 26 | 52.1 | 86.0 | 58.0 |
| `cord_0.009.txt` | 512×512 | 20 | 20 | 50.1 | 84.8 | 53.5 |

The logs do not record `CLASS_TYPE` or the exact config, and they predate the current code layout, so expect some variation when reproducing them.

## Running on Slurm

The jobs in `slurm/slurm_runs/` were written for one specific cluster. Before submitting, change:

- the partition, GPU count, and time limit
- the `module load` lines and environment paths
- the config argument, as the training jobs name configs that are not in this repository
- the `--target-dir` in the VOC download job

Then submit from the repository root:

```bash
sbatch slurm/slurm_runs/alpha_train.slurm
```

## Project layout

```
Configs/              dataset, model and experiment configs
notebooks/            exploratory notebooks
outputs/              saved training logs
scripts/              command line entry points
slurm/                cluster job scripts and their logs
src/info_extraction/
  loaders/            CORD and VOC datasets, transforms
  models/             custom Faster R-CNN (backbone, RPN, ROI)
  utils/              config, training, evaluation, logging, inference
```

## Known limitations

- **Resuming resets the best mAP.** The first evaluation after a resume overwrites `best_model.pt`, even if it scores lower. Copy the file first if you need it.
- **More GPUs do not shorten an epoch.** There is no distributed sampler, so every process trains on the full dataset.
- **`CLASS_TYPE: main` fails** on CORD, because categories are mapped to names outside its class list.
- **`print_vis=True` fails with MMOCR's built-in detectors** (`DBnet`, `MaskRCNN`). Pass `print_vis=False`.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Training exits immediately with no output | No GPU is visible. Run the check in [Installation](#installation). |
| `FileNotFoundError` for a config or data file | The command was not run from the repository root, or the data is not in the expected location |
| `Address already in use` | Another run is using the port. Pass a different `--socket`. |
| CUDA out of memory | Lower `BATCH`, or `MIN_SIZE` and `MAX_SIZE` for the custom model |
| Process killed while loading data | Not enough RAM. Use fewer GPUs, as each process loads its own copy. |

## License

Released under the [MIT License](LICENSE). Datasets and pretrained weights have their own licences.
