# PV Module Technology Classification

This repository implements a photovoltaic (PV) module technology classification workflow for multispectral remote-sensing imagery. The code constructs spatial–spectral neighborhood samples around pixels with valid class labels and performs pixel-wise classification using the CAF-mode architecture of [SpectralFormer](https://ieeexplore.ieee.org/document/9627165). The project covers data loading, sample construction, class-weighted training, validation, checkpoint saving, classification-metric calculation, and result-map export. Further details are available in the original SpectralFormer [GitHub repository](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer).

## 1. Key Features

- Reads multiband TIFF imagery and normalizes pixel values using a scaling factor of `10000`.
- Extracts valid pixels with class values in `1...N` from label masks and converts them to zero-based training labels.
- Constructs a spatial neighborhood around each valid pixel, with a default size of 5 × 5 pixels.
- Builds related-band neighborhoods through cyclic band expansion, using a default band window of 5.
- Supports standard `ViT` mode and `CAF` mode with cross-layer feature concatenation.
- Uses cross-entropy loss with normalized inverse-frequency class weights to mitigate class imbalance.
- Calculates overall accuracy (OA), average accuracy (AA), Cohen's Kappa, and per-class accuracy.
- Restores pixel-wise predictions to spatial classification maps and exports PNG results.

## 2. Project Structure

```text
pv_cls/
├── README.md
├── requirements.txt
├── train.py
├── val.py
├── vit_pytorch.py
└── utils.py
```

| File | Role | Significance |
| --- | --- | --- |
| `train.py` | Parses training arguments, reads training and validation imagery, constructs spatial–spectral samples, trains the ViT/CAF model, and saves checkpoints. | Defines the complete training protocol, including sampling, class weighting, optimization, learning-rate scheduling, and model selection. |
| `val.py` | Loads a trained checkpoint, processes validation images individually, calculates classification metrics, and exports predicted classification maps. | Provides an independent entry point for model evaluation and spatial inspection of the results. |
| `vit_pytorch.py` | Implements residual connections, PreNorm, feed-forward networks, multi-head self-attention, stacked Transformer layers, and the final ViT classifier. | Defines the core classification model and supports both `ViT` and `CAF` feature-propagation modes. |
| `utils.py` | Defines the five-class color palette, PNG classification-map export functions, and command-line argument reporting. | Ensures that classification results use a fixed color mapping and that experimental parameters remain traceable. |

## 3. Method Overview

### 3.1 Spatial–Spectral Sample Construction

For each pixel with a label value greater than 0, the code performs the following operations:

1. Converts the multispectral TIFF image to a NumPy array and divides it by `10000`.
2. Applies mirrored boundary padding according to `--patches`.
3. Extracts a spatial neighborhood centered on the target pixel, with a default size of 5 × 5 pixels.
4. Reshapes the spatial neighborhood into a sequence of length `patches²`.
5. Applies cyclic band expansion according to `--band_patches` to construct spatial–spectral features.
6. Subtracts 1 from each label value, converting the original classes `1...N` to the PyTorch-compatible range `0...(N-1)`.

During training, up to 2,000 pixels are randomly sampled from each class in each image. During validation and independent testing, all valid class pixels in the mask are used.

### 3.2 ViT and CAF Modes

The model treats each spectral band as a token. The input dimension of each token is:

```text
patches × patches × band_patches
```

The default model configuration is:

| Configuration | Value |
| --- | ---: |
| Embedding dimension | `64` |
| Transformer depth | `5` |
| Attention heads | `4` |
| Head dimension | `16` |
| MLP dimension | `8` |
| Dropout | `0.1` |
| Embedding dropout | `0.1` |

In `ViT` mode, the Transformer layers are executed sequentially. In `CAF` mode, outputs from earlier layers are retained; beginning with the third layer, the current representation is concatenated with the representation from two layers earlier through a convolutional operation. Both modes ultimately use the classification-token representation to generate class logits.

## 4. Data Organization and File Naming

The default dataset root is:

```text
data/Global_PV_cls_dataset/
├── train/
│   ├── images/
│   │   ├── sample_0001_full.tif
│   │   └── sample_0002_full.tif
│   └── labels/
│       ├── sample_0001_mask.png
│       └── sample_0002_mask.png
└── val/
    ├── images/
    │   └── sample_1001_full.tif
    └── labels/
        └── sample_1001_mask.png
```

Files are paired according to the following rules:

- Image file: `<sample_name>_full.tif`
- Label file: `<sample_name>_mask.png`
- `train.py` obtains the sample prefix by removing the final underscore-delimited field from the image filename.
- `val.py` locates the label by replacing `images` with `labels` in the path and replacing `_full.tif` with `_mask.png`.

The data must satisfy the following constraints:

- TIFF arrays must have the shape `[height, width, bands]`.
- Each label mask must have the same spatial dimensions as its paired image.
- Valid class values must begin at 1 and be consecutive. A value of 0 is treated as unlabeled or background and is excluded from sample extraction.
- The training and validation sets must use the same number of bands, band order, and class encoding.
- `val.py` iterates over every directory entry in `val/images`; this directory should therefore contain only image files readable by `skimage.io.imread`.
- The current code does not provide a class-name mapping. Color indices correspond only to numeric classes; the dataset metadata must define the technology represented by each class.

## 5. Environment and Dependencies

A dedicated Conda or Python virtual environment is recommended. The training and validation scripts call `.cuda()` directly and therefore require an available NVIDIA GPU, a compatible CUDA driver, and a matching PyTorch build by default.

```bash
cd pv_cls/
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` does not pin a specific CUDA build of PyTorch. Install the `torch` build appropriate for the local CUDA environment before installing the remaining dependencies. For formal experiments, retain a complete specification of the validated software environment.

## 6. Training

Run all commands from this directory (`pv_cls/`) because the scripts use local module imports and relative paths.

### 6.1 Training with Default Arguments

```bash
python train.py
```

The principal training arguments are:

| Argument | Default | Description |
| --- | ---: | --- |
| `--train_data_path` | `./data/Global_PV_cls_dataset/train` | Training-data directory. |
| `--val_data_path` | `./data/Global_PV_cls_dataset/val` | Validation-data directory. |
| `--ckpt_save_path` | `./checkpoint/` | Checkpoint-output directory. |
| `--mode` | `CAF` | Model mode; valid choices are `ViT` and `CAF`. |
| `--gpu_id` | `0` | GPU selected through `CUDA_VISIBLE_DEVICES`. |
| `--seed` | `5` | Random seed for Python, NumPy, and PyTorch. |
| `--batch_size` | `128` | Training and validation batch size. |
| `--test_freq` | `5` | Interval for validation and periodic checkpoint saving. |
| `--patches` | `5` | Spatial-neighborhood width. |
| `--band_patches` | `5` | Related-band window size. |
| `--epoches` | `100` | Number of training epochs. The argument name retains the spelling used in the source code. |
| `--learning_rate` | `0.001` | Initial Adam learning rate. |
| `--gamma` | `0.9` | StepLR decay factor. |
| `--weight_decay` | `0.005` | Adam weight decay. |

### 6.2 Custom Training Example

```bash
python train.py \
  --train_data_path /path/to/Global_PV_cls_dataset/train \
  --val_data_path /path/to/Global_PV_cls_dataset/val \
  --ckpt_save_path ./checkpoint \
  --mode CAF \
  --gpu_id 0 \
  --batch_size 128 \
  --patches 5 \
  --band_patches 5 \
  --epoches 100 \
  --learning_rate 0.001 \
  --gamma 0.9 \
  --weight_decay 0.005 \
  --seed 5
```

Training uses the following fixed strategy:

- Loss function: class-weighted `CrossEntropyLoss`
- Class weights: `(total number of training samples / number of samples in each class)`, normalized to sum to 1
- Optimizer: Adam
- Learning-rate schedule: StepLR with `step_size=epoches // 10` and the user-specified `gamma`
- Model-selection metric: validation-set AA
- Validation condition: `epoch % test_freq == 0` or the final epoch

## 7. Validation and Classification-Map Export

The weights of our model trained on the Global_PV_cls_dataset are available at [model_weight](https://drive.google.com/file/d/1g_KziiTGRVhR2x_wsHEmbfIXsBoKUBh7).

### 7.1 Validation with Default Arguments

```bash
python val.py
```

The principal validation arguments are:

| Argument | Default | Description |
| --- | ---: | --- |
| `--val_data_path` | `./data/Global_PV_cls_dataset/val` | Validation-data directory. |
| `--ckpt_path` | `./checkpoint/pv.pt` | Model weights to load. |
| `--vis_path` | `./results` | Classification-map output directory. |
| `--mode` | `CAF` | Must match the mode used by the training checkpoint. |
| `--gpu_id` | `0` | GPU used for inference. |
| `--num_classes` | `5` | Number of classes. |
| `--num_bands` | `12` | Number of input bands. |
| `--seed` | `0` | Random seed for NumPy and PyTorch. |
| `--batch_size` | `128` | Inference batch size. |
| `--patches` | `5` | Spatial-neighborhood width. |
| `--band_patches` | `5` | Related-band window size. |

The `test_freq`, `epoches`, `learning_rate`, `gamma`, and `weight_decay` arguments remain in the `val.py` command-line parser but are not used by the current validation workflow.

### 7.2 Custom Validation Example

```bash
python val.py \
  --val_data_path /path/to/Global_PV_cls_dataset/val \
  --ckpt_path ./checkpoint/pv_best.pt \
  --vis_path ./results \
  --mode CAF \
  --gpu_id 0 \
  --num_classes 5 \
  --num_bands 12 \
  --batch_size 128 \
  --patches 5 \
  --band_patches 5 \
  --seed 0
```

The validation workflow is:

1. Construct the ViT/CAF model from the command-line arguments and load the checkpoint.
2. Read each image in `val/images` and its paired label mask.
3. Construct spatial–spectral samples for all valid labeled pixels and perform classification.
4. Report OA, AA, Kappa, and per-class accuracy for each image.
5. Add 1 to each predicted class and write the result back to the original pixel coordinates; locations excluded from classification remain 0.
6. Save the classification map as `<sample_name>_result.png`.
7. Aggregate all validation images and calculate the overall metrics.

## 8. Metric Definitions

- **Overall accuracy (OA):** the proportion of correctly predicted pixels among all valid pixels.
- **Average accuracy (AA):** the arithmetic mean of the per-class accuracies.
- **Kappa:** Cohen's Kappa coefficient calculated from the confusion matrix.
- **Per-class accuracy:** the proportion of correctly predicted pixels within each reference class.
