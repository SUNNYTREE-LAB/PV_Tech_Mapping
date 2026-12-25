"""Dataset loading and spatial augmentation for photovoltaic segmentation."""

import os
import random
import skimage
from PIL import Image
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset


def random_rot_flip(image, label):
    """Apply the same random right-angle rotation and flip to image and label."""
    k = np.random.randint(0, 4)
    image = np.rot90(image, k, axes=(1, 2))
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis + 1).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    """Rotate an image-label pair by the same randomly sampled angle."""
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=1, reshape=False, axes=(1, 2))
    label = ndimage.rotate(label, angle, order=1, reshape=False)
    return image, label


def random_crop(image, label, crop_height, crop_width):
    """Extract an aligned crop and convert the image from HWC to CHW layout."""
    height, width = label.shape
    assert height >= crop_height and width >= crop_width
    start_height_index = np.random.randint(0, height - crop_height + 1)
    start_width_index = np.random.randint(0, width - crop_width + 1)
    croped_image = image[start_height_index: start_height_index + crop_height,
                         start_width_index: start_width_index + crop_width, :]
    croped_label = label[start_height_index: start_height_index + crop_height,
                         start_width_index: start_width_index + crop_width]
    croped_image = np.transpose(croped_image, (2, 0, 1))

    return croped_image, croped_label


def resize_test_img(image, min_width=256, min_height=256):
    """Upscale an image only when it is smaller than the inference window."""
    img_height, img_width = image.shape[:-1]
    width_ratio = min_width / img_width
    height_ratio = min_height / img_height
    if width_ratio <= 1 and height_ratio <= 1:
        image_scaled = image
    else:
        scale_ratio = max(width_ratio, height_ratio)
        image_scaled = zoom(image, zoom=(
            scale_ratio, scale_ratio, 1), order=1, mode='nearest')
    image_scaled = np.transpose(image_scaled, (2, 0, 1))

    return image_scaled


def grid_test_img(img_height, img_width, grid_size=256):
    """Build fixed-size windows that cover the complete test image."""
    assert img_height >= grid_size and img_width >= grid_size
    grid_list = []
    height_patches = img_height // grid_size
    height_remains = img_height % grid_size
    width_patches = img_width // grid_size
    width_remains = img_width % grid_size
    for height_idx in range(height_patches):
        for width_idx in range(width_patches):
            min_x = height_idx * grid_size
            min_y = width_idx * grid_size
            max_x = min_x + grid_size
            max_y = min_y + grid_size
            grid_list.append([min_x, min_y, max_x, max_y])
    if height_remains:
        min_x = img_height - grid_size
        max_x = img_height
        for width_idx in range(width_patches):
            min_y = width_idx * grid_size
            max_y = min_y + grid_size
            grid_list.append([min_x, min_y, max_x, max_y])
    if width_remains:
        min_y = img_width - grid_size
        max_y = img_width
        for height_idx in range(height_patches):
            min_x = height_idx * grid_size
            max_x = min_x + grid_size
            grid_list.append([min_x, min_y, max_x, max_y])
    if height_remains and width_remains:
        min_x = img_height - grid_size
        max_x = img_height
        min_y = img_width - grid_size
        max_y = img_width
        grid_list.append([min_x, min_y, max_x, max_y])

    return grid_list


class RandomGenerator(object):
    """Convert a cropped and randomly augmented sample to tensors."""

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image, label = random_crop(
            image, label, self.output_size[0], self.output_size[1])
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        image = torch.from_numpy(image.astype(np.float32))
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class PV_dataset(Dataset):
    """Load photovoltaic image-label pairs for training or tiled inference."""

    def __init__(self, base_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.data_dir = os.path.join(base_dir, split)
        self.img_dir = os.path.join(self.data_dir, 'image')
        self.label_dir = os.path.join(self.data_dir, 'label')
        self.rgb_dir = os.path.join(self.data_dir, 'rgb')
        file_names = os.listdir(self.img_dir)
        self.sample_list = ['_'.join(file_name.split('_')[:-1])
                            for file_name in file_names]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        """Load and preprocess the sample at ``idx`` for the active split."""
        if self.split == "train":
            sample_name = self.sample_list[idx]
            img_path = os.path.join(self.img_dir, f"{sample_name}_full.tif")
            label_path = os.path.join(self.label_dir, f"{sample_name}_mask.png")
            rgb_path = os.path.join(self.rgb_dir, f"{sample_name}_rgb.jpg")
            image = np.array(skimage.io.imread(img_path)) / 10000
            label = np.array(Image.open(label_path))
            label[label > 0] = 1
            sample = {'image': image, 'label': label}
            if self.transform:
                sample = self.transform(sample)
        else:
            sample_name = self.sample_list[idx]
            img_path = os.path.join(self.img_dir, f"{sample_name}_full.tif")
            label_path = os.path.join(self.label_dir, f"{sample_name}_mask.png")
            rgb_path = os.path.join(self.rgb_dir, f"{sample_name}_rgb.jpg")
            image = np.array(skimage.io.imread(img_path)) / 10000
            label = np.array(Image.open(label_path))
            label[label > 0] = 1
            image_scaled = resize_test_img(image, min_width=256, min_height=256)
            scaled_height, scaled_width = image_scaled.shape[1:]
            grid_list = grid_test_img(scaled_height, scaled_width, grid_size=256)
            image_scaled = torch.from_numpy(image_scaled.astype(np.float32))
            label = torch.from_numpy(label.astype(np.float32))
            sample = {'image': image_scaled,
                      'label': label.long(), 'grid_list': grid_list}

        sample['image_name'] = self.sample_list[idx].strip('\n')
        return sample
