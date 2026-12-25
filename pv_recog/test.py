"""Run tiled photovoltaic segmentation inference and report test metrics."""

import argparse
import os
import random
import numpy as np
import torch
import cv2
from PIL import Image
from loguru import logger
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dataset_pv import PV_dataset
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from metric import Evaluator

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='./data/Global_PV_seg_dataset', help='root dir for data')
parser.add_argument('--ckpt_path', type=str,
                    default='../TransUNet_pv/model/PV_with_false/pretrain_R50-ViT-B_16_skip3_epo300_bs24_256/epoch_199.pth', help='load path for pth')
parser.add_argument('--result_path', type=str,
                    default='./results/PV', help='path to save test results')
parser.add_argument('--dataset', type=str,
                    default='PV', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=2, help='output channel of network')
parser.add_argument('--max_iterations', type=int, default=20000,
                    help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=200,
                    help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=256,
                    help='input patch size of network input')
parser.add_argument('--n_skip', type=int, default=3,
                    help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16',
                    help='select one vit model')

parser.add_argument('--test_save_dir', type=str,
                    default='../predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--vit_patches_size', type=int, default=16,
                    help='vit_patches_size, default is 16')
args = parser.parse_args()


def get_palette():
    """Create the indexed colour palette used for binary mask exports."""
    palette = [0] * 768
    idx = 100
    palette[idx * 3] = 255  # R
    palette[idx * 3 + 1] = 255  # G
    palette[idx * 3 + 2] = 255  # B

    return palette


def vis_mask_result(mask, palette, save_path):
    """Save a predicted class mask as a palette-based PNG image."""
    label_mask = Image.fromarray(mask * 100)
    label_mask = label_mask.convert('P')
    label_mask.putpalette(palette)
    label_mask.save(save_path)


def inference(args, model, test_save_dir=None):
    """Run tiled inference, save masks, and report aggregate test metrics."""
    db_test = PV_dataset(base_dir=args.root_path, split="test")
    test_loader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=0)
    evaluator = Evaluator(num_class=args.num_classes)
    palette = get_palette()
    evaluator.reset()
    model.eval()
    for i_batch, sampled_batch in tqdm(enumerate(test_loader), total=len(test_loader)):
        image_name = sampled_batch['image_name'][0]
        grid_list = sampled_batch['grid_list']
        image, label = sampled_batch['image'], sampled_batch['label']
        image, label = image.cuda(), label.cuda()
        result = np.zeros(image.shape[2:])
        for grid in grid_list:
            min_x, min_y, max_x, max_y = grid
            image_grid = image[:, :, min_x:max_x, min_y:max_y]
            result_grid = model(image_grid)
            result_grid = result_grid.argmax(dim=1)
            result_grid = result_grid.cpu().squeeze().numpy()
            result[min_x:max_x, min_y:max_y] = result_grid
        result_resized = cv2.resize(
            result, (label.shape[2], label.shape[1]), interpolation=cv2.INTER_NEAREST)
        save_path = os.path.join(test_save_dir, f"{image_name}.png")
        vis_mask_result(result_resized, palette, save_path)
        result_resized = torch.from_numpy(result_resized).unsqueeze(0).long()
        result_resized = result_resized.cuda()
        evaluator.add_batch(label, result_resized)

    Acc = evaluator.Pixel_Accuracy()
    Acc_list, Acc_class = evaluator.Pixel_Accuracy_Class()
    IoU_list, MIoU = evaluator.Mean_Intersection_over_Union()
    FWIoU = evaluator.Frequency_Weighted_Intersection_over_Union()
    precision, recall, f1 = evaluator.Mean_Precision_F1_and_Recall()
    kappa = evaluator.Kappa()
    prod_acc = evaluator.Producer_Accuracy()
    user_acc = evaluator.User_Accuracy()
    logger.info(
        "Test Accuracy: PA:{}, mPA:{}, mIoU:{}, fwIoU: {}, precision:{}, recall:{}, f1 score:{}, kappa:{}, prod_acc:{}, user_acc:{}".format(
            Acc, Acc_class, MIoU, FWIoU, precision, recall, f1, kappa, prod_acc, user_acc))


if __name__ == "__main__":

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (
            int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    net = ViT_seg(config_vit, img_size=args.img_size,
                  num_classes=config_vit.n_classes).cuda()

    snapshot = args.ckpt_path
    if not os.path.exists(snapshot):
        snapshot = snapshot.replace('best_model', 'epoch_' + str(args.max_epochs - 1))
    net.load_state_dict(torch.load(snapshot))

    os.makedirs(args.result_path, exist_ok=True)

    inference(args, net, args.result_path)
