"""Evaluate a trained PV technology classifier and export classification maps."""

import torch
import argparse
import torch.utils.data as Data
import torch.backends.cudnn as cudnn
from sklearn.metrics import confusion_matrix
from loguru import logger
from tqdm import tqdm
from PIL import Image
import skimage
import numpy as np
import time
import os

from vit_pytorch import ViT
from utils import print_args, put_palette_for_label_map


def parse_args():
    """Parse command-line options for checkpoint evaluation and map export."""
    parser = argparse.ArgumentParser("Multi-Spectral Image Classification for PV")
    parser.add_argument('--val_data_path',
                        default='./data/Global_PV_cls_dataset/val', help='val dataset to use')
    parser.add_argument('--ckpt_path', default='./checkpoint/pv.pt',
                        help='validate dataset to use')
    parser.add_argument('--vis_path', default='./results', help='path to vis test result')
    parser.add_argument('--mode', choices=['ViT', 'CAF'], default='CAF', help='mode choice')
    parser.add_argument('--gpu_id', default='0', help='gpu id')
    parser.add_argument('--num_classes', type=int, default=5, help='number of classes')
    parser.add_argument('--num_bands', type=int, default=12, help='number of bands')
    parser.add_argument('--seed', type=int, default=0, help='number of seed')
    parser.add_argument('--batch_size', type=int, default=128, help='number of batch size')
    parser.add_argument('--test_freq', type=int, default=5, help='number of evaluation')
    parser.add_argument('--patches', type=int, default=5, help='number of patches')
    parser.add_argument('--band_patches', type=int, default=5, help='number of related band')
    parser.add_argument('--epoches', type=int, default=200, help='epoch number')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='gamma')
    parser.add_argument('--weight_decay', type=float, default=5e-3, help='weight_decay')

    args = parser.parse_args()

    return args


def accuracy(output, target, topk=(1,)):
    """Calculate top-k accuracy and return aligned labels and predictions."""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res, target, pred.squeeze()


def output_metric(tar, pre):
    """Compute aggregate classification metrics from targets and predictions."""
    matrix = confusion_matrix(tar, pre)
    OA, AA_mean, Kappa, AA = cal_results(matrix)
    return OA, AA_mean, Kappa, AA


def cal_results(matrix):
    """Derive overall accuracy, average accuracy, Kappa, and class accuracies."""
    shape = np.shape(matrix)
    correct_count = 0
    agreement_sum = 0
    AA = np.zeros([shape[0]], dtype=np.float64)
    for i in range(shape[0]):
        correct_count += matrix[i, i]
        AA[i] = matrix[i, i] / np.sum(matrix[i, :])
        agreement_sum += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    OA = correct_count / np.sum(matrix)
    AA_mean = np.mean(AA)
    pe = agreement_sum / (np.sum(matrix) ** 2)
    Kappa = (OA - pe) / (1 - pe)
    return OA, AA_mean, Kappa, AA


class AvgrageMeter:
    """Track a sample-weighted running average while preserving the public API."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


class MSIPV_Data:
    """Extract labelled spatial-spectral samples from one validation image."""

    def __init__(self):
        pass

    def get_train_data_and_labels_from_img_path(self, img_path, pixel_patches, band_patches):
        """Resolve the paired label path and prepare samples for one image."""
        self.img_path = img_path
        self.pixel_patches = pixel_patches
        self.band_patches = band_patches
        label_path = img_path.replace('images', 'labels').replace('_full.tif', '_mask.png')
        x_data, y_data, total_pos_true, height, width = self.get_x_and_y_by_img_path(
            img_path, label_path)

        return x_data, y_data, total_pos_true, height, width

    def get_x_and_y_by_img_path(self, img_path, label_path):
        """Read one image-label pair and extract its labelled pixel samples."""
        img_name_prefix = img_path.split('/')[-1].split('.')[0]
        input_data = skimage.io.imread(img_path)
        input_data = np.array(input_data) / 10000
        height, width, band = input_data.shape
        logger.info(f"{img_name_prefix}: height={height},width={width},band={band}")
        label_mask = np.array(Image.open(label_path))
        pos_true, total_pos_true = self.choose_useful_point(label_mask)
        mirror_image = self.mirror_hsi(input_data, patch=self.pixel_patches)
        x = self.get_x(mirror_image, band, total_pos_true,
                       patch=self.pixel_patches, band_patch=self.band_patches)
        y = self.get_y(label_mask, total_pos_true)

        return x, y, total_pos_true, height, width

    def get_x(self, mirror_image, band, train_point, patch=5, band_patch=3):
        """Build spatial patches and expand them across neighboring bands."""
        x_train = np.zeros((train_point.shape[0], patch, patch, band), dtype=float)
        for i in range(train_point.shape[0]):
            x_train[i, :, :, :] = self.gain_neighborhood_pixel(mirror_image, train_point, i, patch)

        logger.info("x shape = {}, type = {}".format(x_train.shape, x_train.dtype))
        logger.info("**************************************************")

        x_train_band = self.gain_neighborhood_band(x_train, band, band_patch, patch)
        logger.info("x_band shape = {}, type = {}".format(x_train_band.shape, x_train_band.dtype))
        logger.info("**************************************************")
        return x_train_band

    def get_y(self, label_mask, total_pos_true):
        """Convert one-based mask values at sampled positions to zero-based labels."""
        y = []
        total_label_nums = total_pos_true.shape[0]
        for i in range(total_label_nums):
            pos_x = total_pos_true[i, 0]
            pos_y = total_pos_true[i, 1]
            pos_label = label_mask[pos_x, pos_y] - 1
            y.append(pos_label)
        y = np.array(y)
        logger.info("y shape = {} ,type = {}".format(y.shape, y.dtype))
        logger.info("**************************************************")
        return y

    def choose_useful_point(self, label_mask):
        """Collect the coordinates of every labelled pixel by class."""
        num_classes = np.max(label_mask)
        pos_train = {}
        for i in range(num_classes):
            each_class = np.argwhere(label_mask == (i + 1))
            pos_train[i] = each_class

        total_pos_train = pos_train[0]
        for i in range(1, num_classes):
            total_pos_train = np.r_[total_pos_train, pos_train[i]]
        total_pos_train = total_pos_train.astype(int)

        return pos_train, total_pos_train

    def mirror_hsi(self, input_normalize, patch=5):
        """Mirror-pad spatial borders so every labelled pixel has a full patch."""
        height, width, band = input_normalize.shape
        padding = patch // 2
        mirror_hsi = np.zeros((height + 2 * padding, width + 2 * padding, band), dtype=float)
        # Central spectral block
        mirror_hsi[padding:(padding + height), padding:(padding + width), :] = input_normalize
        # Cyclic extension toward lower-index bands
        for i in range(padding):
            mirror_hsi[padding:(height + padding), i, :] = input_normalize[:, padding - i - 1, :]
        # Cyclic extension toward higher-index bands
        for i in range(padding):
            mirror_hsi[padding:(height + padding), width + padding + i,
                       :] = input_normalize[:, width - 1 - i, :]
        # Mirror the upper spatial border
        for i in range(padding):
            mirror_hsi[i, :, :] = mirror_hsi[padding * 2 - i - 1, :, :]
        # Mirror the lower spatial border
        for i in range(padding):
            mirror_hsi[height + padding + i, :, :] = mirror_hsi[height + padding - 1 - i, :, :]

        logger.info("**************************************************")
        logger.info("patch is : {}".format(patch))
        logger.info(
            "mirror_image shape : [{0},{1},{2}]".format(mirror_hsi.shape[0], mirror_hsi.shape[1],
                                                        mirror_hsi.shape[2]))
        logger.info("**************************************************")
        return mirror_hsi

    # Extract the spatial patch centered on one labelled pixel.
    def gain_neighborhood_pixel(self, mirror_image, point, i, patch=5):
        """Extract one spatial neighborhood from the mirror-padded image."""
        x = point[i, 0]
        y = point[i, 1]
        temp_image = mirror_image[x:(x + patch), y:(y + patch), :]

        return temp_image

    def gain_neighborhood_band(self, x_train, band, band_patch, patch=5):
        """Construct a cyclic neighboring-band representation for each patch."""
        nn = band_patch // 2
        pp = (patch * patch) // 2
        x_train_reshape = x_train.reshape(x_train.shape[0], patch * patch, band)
        x_train_band = np.zeros((x_train.shape[0], patch * patch * band_patch, band), dtype=float)
        # Central spectral block
        x_train_band[:, nn * patch * patch:(nn + 1) * patch * patch, :] = x_train_reshape
        # Cyclic extension toward lower-index bands
        for i in range(nn):
            if pp > 0:
                x_train_band[:, i * patch * patch:(i + 1) * patch * patch, :i + 1] = x_train_reshape[:, :,
                                                                                                     band - i - 1:]
                x_train_band[:, i * patch * patch:(i + 1) * patch * patch, i + 1:] = x_train_reshape[:, :,
                                                                                                     :band - i - 1]
            else:
                x_train_band[:, i:(i + 1), :(nn - i)] = x_train_reshape[:, 0:1, (band - nn + i):]
                x_train_band[:, i:(i + 1), (nn - i):] = x_train_reshape[:, 0:1, :(band - nn + i)]
        # Cyclic extension toward higher-index bands
        for i in range(nn):
            if pp > 0:
                x_train_band[:, (nn + i + 1) * patch * patch:(nn + i + 2) * patch * patch,
                             :band - i - 1] = x_train_reshape[:, :, i + 1:]
                x_train_band[:, (nn + i + 1) * patch * patch:(nn + i + 2) * patch * patch,
                             band - i - 1:] = x_train_reshape[:, :, :i + 1]
            else:
                x_train_band[:, (nn + 1 + i):(nn + 2 + i), (band - i - 1)
                             :] = x_train_reshape[:, 0:1, :(i + 1)]
                x_train_band[:, (nn + 1 + i):(nn + 2 + i), :(band - i - 1)
                             ] = x_train_reshape[:, 0:1, (i + 1):]
        return x_train_band


def valid_epoch(model, valid_loader):
    """Predict all samples from one validation-image DataLoader."""
    objs = AvgrageMeter()
    top1 = AvgrageMeter()
    tar = np.array([])
    pre = np.array([])
    for batch_idx, (batch_data, batch_target) in enumerate(valid_loader):
        batch_data = batch_data.cuda()
        batch_target = batch_target.cuda()

        batch_pred = model(batch_data)

        prec1, t, p = accuracy(batch_pred, batch_target, topk=(1,))
        n = batch_data.shape[0]
        top1.update(prec1[0].data, n)
        tar = np.append(tar, t.data.cpu().numpy())
        pre = np.append(pre, p.data.cpu().numpy())

    return tar, pre


def main(args):
    """Load a checkpoint, evaluate each image, and export classification maps."""
    # Pytorch and GPU Environments Setting
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    model = ViT(
        image_size=args.patches,
        near_band=args.band_patches,
        num_patches=args.num_bands,
        num_classes=args.num_classes,
        dim=64,
        depth=5,
        heads=4,
        mlp_dim=8,
        dropout=0.1,
        emb_dropout=0.1,
        mode=args.mode
    )
    model = model.cuda()
    model.load_state_dict(torch.load(args.ckpt_path))
    model.eval()

    # Prepare Testing Data from Path
    val_data_path = args.val_data_path
    pixel_patches = args.patches
    band_patches = args.band_patches
    data_collector = MSIPV_Data()

    val_data_path = os.path.join(val_data_path, 'images')
    test_img_names = os.listdir(val_data_path)
    all_x_true = []
    all_y_true = []
    all_tar = np.array([])
    all_pre = np.array([])
    for img_name in tqdm(test_img_names, total=len(test_img_names)):
        img_path = os.path.join(val_data_path, img_name)

        x_true, y_true, total_pos_true, height, width = data_collector.get_train_data_and_labels_from_img_path(
            img_path=img_path, pixel_patches=pixel_patches, band_patches=band_patches)
        all_x_true.append(x_true)
        all_y_true.append(y_true)
        x_true = torch.from_numpy(x_true.transpose(0, 2, 1)).type(
            torch.FloatTensor)
        y_true = torch.from_numpy(y_true).type(torch.LongTensor)
        label_true = Data.TensorDataset(x_true, y_true)

        label_true_loader = Data.DataLoader(label_true, batch_size=args.batch_size, shuffle=False)

        # output classification maps
        tar_v, pre_v = valid_epoch(model, label_true_loader)
        all_tar = np.append(all_tar, tar_v)
        all_pre = np.append(all_pre, pre_v)

        OA2, AA_mean2, Kappa2, AA2 = output_metric(tar_v, pre_v)
        logger.info("**************************************************")
        logger.info("Validate Result: OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(
            OA2, AA_mean2, Kappa2))
        logger.info(AA2)
        logger.info("**************************************************")

        prediction_matrix = np.zeros((height, width), dtype=float)
        for i in range(total_pos_true.shape[0]):
            prediction_matrix[total_pos_true[i, 0], total_pos_true[i, 1]] = pre_v[i] + 1
        img_name_suffix = '_'.join(img_name.split('_')[:-1])
        save_path = os.path.join(args.vis_path, f"{img_name_suffix}_result.png")
        put_palette_for_label_map(label_map=prediction_matrix, save_path=save_path)

    OA2, AA_mean2, Kappa2, AA2 = output_metric(all_tar, all_pre)
    logger.info("**************************************************")
    logger.info("Validate Result: OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(
        OA2, AA_mean2, Kappa2))
    logger.info(AA2)
    logger.info("**************************************************")


if __name__ == '__main__':
    start_time = time.time()
    args = parse_args()
    os.makedirs(args.vis_path, exist_ok=True)
    print_args(vars(args))
    main(args)
    end_time = time.time()
    logger.info(f"Total time: {end_time - start_time}")
