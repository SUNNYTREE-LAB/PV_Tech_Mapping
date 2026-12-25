"""Visualization and command-line reporting utilities for PV classification."""

import numpy as np
import cv2
from PIL import Image

color_palette = np.array([[110, 177, 69],
                          [224, 219, 84],
                          [103, 185, 197],
                          [157, 87, 150],
                          [100, 56, 34]])


def get_palette():
    """Build a 256-class PIL palette with background and five PV classes."""
    color_palette = np.array([[0, 0, 0],
                              [110, 177, 69],
                              [224, 219, 84],
                              [103, 185, 197],
                              [157, 87, 150],
                              [100, 56, 34]])
    palette = [0] * 768
    for idx, color in enumerate(color_palette):
        palette[idx * 3] = color[0]  # R
        palette[idx * 3 + 1] = color[1]  # G
        palette[idx * 3 + 2] = color[2]  # B

    return palette


def put_palette_for_label_map(label_map, save_path, colorbar=color_palette):
    """Render a one-based class map as a BGR image and save it with OpenCV."""
    vis_map = np.zeros((label_map.shape[0], label_map.shape[1], 3))
    for i in range(colorbar.shape[0]):
        vis_map[label_map == (i + 1)] = np.uint8(colorbar[i][:: -1])

    cv2.imwrite(save_path, vis_map.astype(np.uint8))


def put_palette_for_label_map_v2(label_map, save_path, colorbar=color_palette):
    """Save a label map as a palette-indexed image using PIL."""
    palette = get_palette()
    label_mask = Image.fromarray(label_map)
    label_mask = label_mask.convert('P')
    label_mask.putpalette(palette)
    label_mask.save(save_path)


def print_args(args):
    """Print command-line arguments in their insertion order."""
    for k, v in zip(args.keys(), args.values()):
        print("{0}: {1}".format(k, v))
