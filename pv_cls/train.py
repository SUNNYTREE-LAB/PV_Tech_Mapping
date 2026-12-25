"""Train a multispectral Transformer for PV module technology classification."""

import torch
import argparse
import torch.nn as nn
import torch.utils.data as Data
import torch.backends.cudnn as cudnn
from sklearn.metrics import confusion_matrix
from collections import defaultdict
from loguru import logger
from tqdm import tqdm
import numpy as np
import time
import skimage
import random
import os
from PIL import Image
from vit_pytorch import ViT
from utils import print_args


def parse_args():
    """Parse command-line options for model training and validation."""
    parser = argparse.ArgumentParser("Multi-Spectral Image Classification for PV")
    parser.add_argument('--train_data_path',
                        default='./data/Global_PV_cls_dataset/train', help='train dataset to use')
    parser.add_argument('--val_data_path', default='./data/Global_PV_cls_dataset/val',
                        help='validate dataset to use')
    parser.add_argument('--ckpt_save_path', default='./checkpoint/', help='path to save ckpt')
    parser.add_argument('--mode', choices=['ViT', 'CAF'], default='CAF', help='mode choice')
    parser.add_argument('--gpu_id', default='0', help='gpu id')
    parser.add_argument('--seed', type=int, default=5, help='number of seed')
    parser.add_argument('--batch_size', type=int, default=128, help='number of batch size')
    parser.add_argument('--test_freq', type=int, default=5, help='number of evaluation')
    parser.add_argument('--patches', type=int, default=5, help='number of patches')
    parser.add_argument('--band_patches', type=int, default=5, help='number of related band')
    parser.add_argument('--epoches', type=int, default=100, help='epoch number')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='gamma')
    parser.add_argument('--weight_decay', type=float, default=5e-3, help='weight_decay')

    args = parser.parse_args()

    return args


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


def train_epoch(model, train_loader, criterion, optimizer):
    """Run one optimization epoch and collect sample-level predictions."""
    objs = AvgrageMeter()
    top1 = AvgrageMeter()
    tar = np.array([])
    pre = np.array([])
    for batch_idx, (batch_data, batch_target) in enumerate(train_loader):
        batch_data = batch_data.cuda()
        batch_target = batch_target.cuda()

        optimizer.zero_grad()
        batch_pred = model(batch_data)
        loss = criterion(batch_pred, batch_target)
        loss.backward()
        optimizer.step()

        prec1, t, p = accuracy(batch_pred, batch_target, topk=(1,))
        n = batch_data.shape[0]
        objs.update(loss.data, n)
        top1.update(prec1[0].data, n)
        tar = np.append(tar, t.data.cpu().numpy())
        pre = np.append(pre, p.data.cpu().numpy())
    return top1.avg, objs.avg, tar, pre


def valid_epoch(model, valid_loader, criterion, optimizer):
    """Evaluate one validation epoch without modifying model parameters."""
    objs = AvgrageMeter()
    top1 = AvgrageMeter()
    tar = np.array([])
    pre = np.array([])
    for batch_idx, (batch_data, batch_target) in enumerate(valid_loader):
        batch_data = batch_data.cuda()
        batch_target = batch_target.cuda()

        batch_pred = model(batch_data)

        loss = criterion(batch_pred, batch_target)

        prec1, t, p = accuracy(batch_pred, batch_target, topk=(1,))
        n = batch_data.shape[0]
        objs.update(loss.data, n)
        top1.update(prec1[0].data, n)
        tar = np.append(tar, t.data.cpu().numpy())
        pre = np.append(pre, p.data.cpu().numpy())

    return tar, pre


class MSIPV_Data:
    """Extract spatial-spectral pixel samples from multispectral PV imagery."""

    def __init__(self, data_type='train'):
        self.data_type = data_type

    def get_train_data_and_labels_from_data_path(self, data_path, pixel_patches, band_patches):
        """Load and concatenate samples from every TIFF image in a split."""
        self.data_path = data_path
        self.pixel_patches = pixel_patches
        self.band_patches = band_patches
        self.class_sample_nums = defaultdict(int)

        all_x_data = []
        all_y_data = []
        img_data_dir = os.path.join(self.data_path, 'images')
        label_data_dir = os.path.join(self.data_path, 'labels')
        train_img_names = [img_name for img_name in os.listdir(
            img_data_dir) if img_name.endswith('.tif')]
        # logger.info(f"find {len(train_img_names)} training images")
        for img_name in train_img_names:
            img_name_prefix = '_'.join(img_name.split('_')[:-1])
            img_path = os.path.join(img_data_dir, img_name)
            label_path = os.path.join(label_data_dir, f"{img_name_prefix}_mask.png")
            if not os.path.exists(label_path):
                logger.error(f"label_path {label_path} does not exist")
                raise FileNotFoundError(label_path)

            x_data, y_data, indices = self.get_x_and_y_by_img_path(img_path, label_path)
            all_x_data.append(x_data)
            all_y_data.append(y_data)
        self.all_x_data = np.concatenate(all_x_data, axis=0)
        self.all_y_data = np.concatenate(all_y_data, axis=0)
        logger.info(f"count all samples of each class: {dict(self.class_sample_nums)}")
        class_count = list(dict(self.class_sample_nums).values())
        num_classes = len(class_count)

        return self.all_x_data, self.all_y_data, class_count, num_classes

    def get_x_and_y_by_img_path(self, img_path, label_path):
        """Read one image-label pair and extract its labelled pixel samples."""
        img_name_prefix = img_path.split('/')[-1].split('.')[0]
        input_data = skimage.io.imread(img_path)
        input_data = np.array(input_data) / 10000
        img_height, img_width, band = input_data.shape
        # logger.info(f"{img_name_prefix}: height={img_height},width={img_width},band={band}")
        label_mask = np.array(Image.open(label_path))
        label_height, label_width = label_mask.shape
        assert label_height == img_height and label_width == img_width
        pos_train, total_pos_train = self.choose_useful_point(label_mask)
        mirror_image = self.mirror_hsi(input_data, patch=self.pixel_patches)
        x = self.get_x(mirror_image, band, total_pos_train,
                       patch=self.pixel_patches, band_patch=self.band_patches)
        y = self.get_y(label_mask, total_pos_train)

        return x, y, pos_train

    def get_x(self, mirror_image, band, train_point, patch=5, band_patch=3):
        """Build spatial patches and expand them across neighboring bands."""
        x_train = np.zeros((train_point.shape[0], patch, patch, band), dtype=float)
        for i in range(train_point.shape[0]):
            x_train[i, :, :, :] = self.gain_neighborhood_pixel(mirror_image, train_point, i, patch)

        # logger.info("x shape = {}, type = {}".format(x_train.shape, x_train.dtype))
        # logger.info("**************************************************")

        x_train_band = self.gain_neighborhood_band(x_train, band, band_patch, patch)
        # logger.info("x_band shape = {}, type = {}".format(x_train_band.shape, x_train_band.dtype))
        # logger.info("**************************************************")
        return x_train_band

    def get_y(self, label_mask, total_pos_train):
        """Convert one-based mask values at sampled positions to zero-based labels."""
        y = []
        total_label_nums = total_pos_train.shape[0]
        for i in range(total_label_nums):
            pos_x = total_pos_train[i, 0]
            pos_y = total_pos_train[i, 1]
            pos_label = label_mask[pos_x, pos_y] - 1
            y.append(pos_label)
        y = np.array(y)
        # logger.info("y shape = {} ,type = {}".format(y.shape, y.dtype))
        # logger.info("**************************************************")
        return y

    def choose_useful_point(self, label_mask):
        """Collect labelled pixels, limiting training samples to 2,000 per class."""
        num_classes = np.max(label_mask)
        pos_train = {}
        for i in range(num_classes):
            each_class = np.argwhere(label_mask == (i + 1))
            if self.data_type == 'train' and len(each_class) > 2000:
                each_class = each_class.tolist()
                each_class = random.sample(each_class, 2000)
                each_class = np.array(each_class)
            pos_train[i] = each_class
            self.class_sample_nums[i] += each_class.shape[0]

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

        # logger.info("**************************************************")
        # logger.info("patch is : {}".format(patch))
        # logger.info(
        #     "mirror_image shape : [{0},{1},{2}]".format(mirror_hsi.shape[0], mirror_hsi.shape[1],
        #                                                 mirror_hsi.shape[2]))
        # logger.info("**************************************************")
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


def main(args):
    """Prepare data, train the selected model, and persist checkpoints."""
    # Pytorch and GPU Environments Setting
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    # Prepare Training and Validation Data from Path
    train_data_path = args.train_data_path
    val_data_path = args.val_data_path
    pixel_patches = args.patches
    band_patches = args.band_patches

    train_data_collector = MSIPV_Data(data_type='train')
    x_train, y_train, class_count, num_classes = train_data_collector.get_train_data_and_labels_from_data_path(
        data_path=train_data_path, pixel_patches=pixel_patches, band_patches=band_patches)
    band = x_train.shape[2]
    x_train = torch.from_numpy(x_train.transpose(0, 2, 1)).type(
        torch.FloatTensor)
    y_train = torch.from_numpy(y_train).type(torch.LongTensor)
    label_train = Data.TensorDataset(x_train, y_train)

    val_data_collector = MSIPV_Data(data_type='val')
    x_val, y_val, _, _ = val_data_collector.get_train_data_and_labels_from_data_path(
        data_path=val_data_path, pixel_patches=pixel_patches, band_patches=band_patches)
    x_val = torch.from_numpy(x_val.transpose(0, 2, 1)).type(torch.FloatTensor)
    y_val = torch.from_numpy(y_val).type(torch.LongTensor)
    label_val = Data.TensorDataset(x_val, y_val)

    label_train_loader = Data.DataLoader(label_train, batch_size=args.batch_size, shuffle=True)
    label_val_loader = Data.DataLoader(label_val, batch_size=args.batch_size, shuffle=True)

    # -------------------------------------------------------------------------------
    # create model
    model = ViT(
        image_size=pixel_patches,
        near_band=band_patches,
        num_patches=band,
        num_classes=num_classes,
        dim=64,
        depth=5,
        heads=4,
        mlp_dim=8,
        dropout=0.1,
        emb_dropout=0.1,
        mode=args.mode
    )

    model = model.cuda()
    # criterion
    total_train_sample_num = sum(class_count)
    weights = total_train_sample_num / np.array(class_count, dtype=np.float32)
    # Normalize inverse-frequency class weights.
    weights = torch.tensor(weights / weights.sum()).float()
    logger.info(f"weight for each class: {weights}")
    criterion = nn.CrossEntropyLoss(weight=weights).cuda()

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.epoches // 10, gamma=args.gamma)

    best_acc = 0.0
    logger.info("start training")
    tic = time.time()
    for epoch in tqdm(range(args.epoches), total=args.epoches):
        scheduler.step()

        # train model
        model.train()
        train_acc, train_obj, tar_t, pre_t = train_epoch(
            model, label_train_loader, criterion, optimizer)
        # OA1, AA_mean1, Kappa1, AA1 = output_metric(tar_t, pre_t)

        logger.info(f"Epoch: [{epoch + 1:03d}], train_loss: {train_obj:.4f},  train_acc: {train_acc:.4f}, "
                    f"lr: {scheduler.get_last_lr()[0]:.8f}")

        if (epoch % args.test_freq == 0) | (epoch == args.epoches - 1):
            model.eval()
            tar_v, pre_v = valid_epoch(model, label_val_loader, criterion, optimizer)
            OA2, AA_mean2, Kappa2, AA2 = output_metric(tar_v, pre_v)
            logger.info("**************************************************")
            logger.info("Validate Result: OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(
                OA2, AA_mean2, Kappa2))
            logger.info(AA2)
            torch.save(model.state_dict(), os.path.join(args.ckpt_save_path, f'pv_{epoch}.pt'))
            logger.info("**************************************************")
            if AA_mean2 > best_acc:
                best_acc = AA_mean2
                torch.save(model.state_dict(), os.path.join(args.ckpt_save_path, 'pv_best.pt'))
                print("Save best checkpoint!")

    toc = time.time()
    logger.info("Running Time: {:.2f}".format(toc - tic))
    logger.info("**************************************************")
    torch.save(model.state_dict(), os.path.join(args.ckpt_save_path, 'pv_final.pt'))
    logger.info("Save final checkpoint!")

    logger.info("Final result:")
    logger.info("OA: {:.4f} | AA: {:.4f} | Kappa: {:.4f}".format(OA2, AA_mean2, Kappa2))
    logger.info(AA2)
    logger.info("**************************************************")


if __name__ == '__main__':
    args = parse_args()
    os.makedirs(args.ckpt_save_path, exist_ok=True)
    print_args(vars(args))
    main(args)
