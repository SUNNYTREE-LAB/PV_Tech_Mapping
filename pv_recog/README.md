# TransUNet for PV Segmentation

This repository provides a binary semantic segmentation implementation for identifying photovoltaic (PV) facilities. The default pipeline takes multispectral remote sensing imagery as input and uses the [TransUNet](https://arxiv.org/pdf/2102.04306) architecture, which combines a hybrid ResNet50–Vision Transformer (R50-ViT-B/16) encoder with a convolutional decoder to generate pixel-wise predictions. Each pixel is classified as either background (0) or PV area (1).

## 1. Key Features

- Reads multispectral TIFF imagery and normalizes pixel values using a scaling factor of `10000`.
- Maps all label values greater than 0 to the PV class (1).
- Applies random cropping, 90° rotation and flipping, or small-angle rotation during training.
- Optimizes the model using an equally weighted combination of cross-entropy loss and Dice loss.
- Performs sliding-window inference on large test images using 256 × 256 pixel patches.
- Exports palette-based PNG masks and reports PA, mPA, mIoU, FWIoU, precision, recall, F1 score, Kappa, producer's accuracy, and user's accuracy.

## 2. Project Structure

```text
pv_recog/
├── README.md
├── requirements.txt
├── train.py
├── trainer.py
├── test.py
├── metric.py
├── utils.py
├── datasets/
│   └── dataset_pv.py
└── networks/
    ├── vit_seg_configs.py
    ├── vit_seg_modeling.py
    ├── vit_seg_modeling_resnet_skip.py
    ├── config.py
    ├── vision_transformer.py
    └── swin_transformer_unet_skip_expand_decoder_sys.py
```

### 2.1 Training and Inference Entry Points

| File | Role | Significance |
| --- | --- | --- |
| `train.py` | Parses training arguments, configures CuDNN, constructs the ViT configuration, loads ImageNet-pretrained NPZ weights, and starts training. | Serves as the command-line entry point for training and determines experiment-directory names and default hyperparameters. |
| `trainer.py` | Constructs the DataLoader, loss functions, SGD optimizer, and StepLR scheduler, then performs training, periodic evaluation, and checkpoint saving. | Centralizes the optimization workflow so that losses, learning rates, and checkpointing strategies remain traceable. |
| `test.py` | Loads a model checkpoint, performs tiled inference on test images, saves PNG masks, and summarizes evaluation metrics. | Converts model outputs into inspectable and quantitatively assessable test results. |

### 2.2 Data, Losses, and Evaluation

| File | Role | Significance |
| --- | --- | --- |
| `datasets/dataset_pv.py` | Reads images and labels and implements normalization, random augmentation, test-image resizing, and inference-grid generation. | Defines the model's input data contract and ensures that images and labels undergo spatially aligned transformations. |
| `metric.py` | Implements semantic segmentation metrics based on pixel counts and confusion matrices. | Evaluates pixel-classification quality from multiple perspectives rather than relying on a single accuracy measure. |
| `utils.py` | Implements multiclass Dice loss, case-level Dice and HD95 metrics, and helper functions for NIfTI export. | Provides shared components for the training loss and optional volumetric evaluation. By default, `train.py` and `test.py` directly use only the Dice-loss component. |

### 2.3 Network Architecture

| File | Role | Significance |
| --- | --- | --- |
| `networks/vit_seg_configs.py` | Defines configurations for ViT-B/16, ViT-B/32, ViT-L/16, R50-ViT-B/16, and related variants. | Centralizes patch size, hidden dimensions, Transformer depth, skip connections, and pretrained-weight paths. |
| `networks/vit_seg_modeling.py` | Implements patch embedding, the Transformer encoder, convolutional decoder, segmentation head, and pretrained-weight loading. | Defines the segmentation network used by the default training and testing entry points. |
| `networks/vit_seg_modeling_resnet_skip.py` | Implements weight-standardized convolutions and a pre-activation ResNetV2 that produces multiscale features. | Provides local feature extraction and decoder skip connections for the hybrid R50-ViT model. |
| `networks/config.py` | Defines the YACS/YAML-based configuration for the Swin Transformer. | Provides an independent configuration system for the optional Swin U-Net implementation. The default ViT entry points do not read this file. |
| `networks/vision_transformer.py` | Wraps `SwinTransformerSys` and implements pretrained-weight mapping. | Provides a high-level interface to Swin U-Net. The default `train.py` and `test.py` scripts do not currently use this interface. |
| `networks/swin_transformer_unet_skip_expand_decoder_sys.py` | Implements window attention, Swin Transformer encoder and decoder layers, patch merging and expansion, and the segmentation output layer. | Provides an alternative hierarchical window-attention architecture for segmentation. |

## 3. Data Organization and File Naming

The dataset root specified by `--root_path` must contain `train` and `test` splits. Each split requires at least an `image` directory and a `label` directory:

```text
data/Global_PV_seg_dataset/
├── train/
│   ├── image/
│   │   ├── sample_0001_full.tif
│   │   └── sample_0002_full.tif
│   └── label/
│       ├── sample_0001_mask.png
│       └── sample_0002_mask.png
└── test/
    ├── image/
    │   └── sample_1001_full.tif
    └── label/
        └── sample_1001_mask.png
```

Files are paired according to the following rules:

- Image file: `<sample_name>_full.tif`
- Label file: `<sample_name>_mask.png`
- The sample name is obtained by removing the final underscore-delimited field from the image filename.
- All label pixels with values greater than 0 are converted to class 1; the current implementation therefore performs binary segmentation.
- The training crop size is controlled by `--img_size` and defaults to 256 × 256 pixels. The height and width of each source image must be at least this large.
- The model input channels must match both the final dimension of the TIFF array and the network configuration. The root convolution of the current hybrid ResNetV2 backbone expects 12 input channels, so the default data should contain 12 spectral bands.
- The code retains an `rgb` path field, but the current data-loading, training, and testing workflows do not read RGB files.

## 4. Environment and Dependencies

A dedicated Conda or Python virtual environment is recommended. The current scripts call `.cuda()` directly, so training and testing require a CUDA-enabled PyTorch environment by default.

```bash
cd pv_recog
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Pretrained Weights

The default `R50-ViT-B_16` training configuration requires the following file:

```text
model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

#### Download Google-Pretrained ViT Models

- [Download the models from this link](https://console.cloud.google.com/storage/vit_models/): R50-ViT-B_16, ViT-B_16, ViT-L_16, and others.

```bash
wget https://storage.googleapis.com/vit_models/imagenet21k/{MODEL_NAME}.npz &&
mkdir ../model/vit_checkpoint/imagenet21k &&
mv {MODEL_NAME}.npz ../model/vit_checkpoint/imagenet21k/{MODEL_NAME}.npz
```

[Update 2026/02] The official ViT weight links appear to have expired. A copy remains available from the [project folder](https://drive.google.com/drive/folders/1ACJEoTp-uqfFJ73qS3eUObQh52nGuzCd?usp=sharing), which also contains the preprocessed BTCV data. After extraction, the required file should be located at:

`../model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz`

The pretrained weights originate from the [official TransUNet repository](https://github.com/Beckschen/TransUNet).

## 5. Training

Run all commands from this directory (`pv_recog/pv_recog`) because the source code uses local module imports and relative paths.

### 5.1 Training with Default Arguments

```bash
python train.py
```

The default settings are:

| Argument | Default | Description |
| --- | ---: | --- |
| `--root_path` | `./data/Global_PV_seg_dataset` | Dataset root directory. |
| `--dataset` | `PV` | Trainer lookup name; valid values are `PV` and `World`. |
| `--num_classes` | `2` | Number of output classes. |
| `--max_epochs` | `300` | Number of training epochs. |
| `--batch_size` | `24` | Batch size per GPU. |
| `--n_gpu` | `1` | Number of GPUs; `DataParallel` is used when this value is greater than 1. |
| `--base_lr` | `0.01` | Initial learning rate for SGD. |
| `--img_size` | `256` | Random-crop and model-input size. |
| `--seed` | `1234` | Random seed for PyTorch and data-loading workers. |
| `--n_skip` | `3` | Number of decoder skip connections. |
| `--vit_name` | `R50-ViT-B_16` | Model-configuration name. |
| `--vit_patches_size` | `16` | ViT patch size. |
| `--deterministic` | `1` | Whether to use deterministic CuDNN settings. |

### 5.2 Custom Training Example

```bash
python train.py \
  --root_path /path/to/Global_PV_seg_dataset \
  --dataset PV \
  --num_classes 2 \
  --max_epochs 300 \
  --batch_size 8 \
  --n_gpu 1 \
  --base_lr 0.01 \
  --img_size 256 \
  --vit_name R50-ViT-B_16 \
  --n_skip 3 \
  --vit_patches_size 16 \
  --seed 1234
```

Training uses the following fixed strategy:

- Total loss: `0.5 × CrossEntropyLoss + 0.5 × DiceLoss`
- Optimizer: SGD with `momentum=0.9` and `weight_decay=0.0001`
- Learning-rate schedule: StepLR with `step_size=30` and `gamma=0.5`
- Metrics are calculated on the training DataLoader every 10 epochs.
- A checkpoint is saved every 50 epochs.

Checkpoints are written to `./model/<experiment_name>/.../epoch_<index>.pth`. Epoch indices start at 0, so the checkpoints saved after epochs 50 and 100 are named `epoch_49.pth` and `epoch_99.pth`, respectively.

## 6. Testing and Result Export

The weights of our model trained on the Global_PV_seg_dataset is available at: [model_weight](https://drive.google.com/file/d/1vkY4j7bxsasMuH-gNaq6Yu_n5OhL3IzR)
### Basic Test Command

```bash
python test.py \
  --root_path /path/to/Global_PV_seg_dataset \
  --ckpt_path /path/to/epoch_299.pth \
  --result_path ./results/pv_test \
  --num_classes 2 \
  --img_size 256 \
  --vit_name R50-ViT-B_16 \
  --n_skip 3 \
  --vit_patches_size 16
```

Testing proceeds as follows:

1. Read images and labels from `<root_path>/test`.
2. Proportionally upscale spatial dimensions smaller than 256 pixels until they meet the patch-size requirement.
3. Generate a set of 256 × 256 windows that covers the complete image.
4. Predict each window and write its class labels into the full-size output array.
5. Resize the prediction to the original label dimensions using nearest-neighbor interpolation.
6. Save each prediction as `<result_path>/<sample_name>.png`.
7. Aggregate and report PA, mPA, mIoU, FWIoU, precision, recall, F1 score, Kappa, producer's accuracy, and user's accuracy.
