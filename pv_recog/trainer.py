"""Training and in-sample evaluation routines for photovoltaic segmentation."""

import logging
import os
import random
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from utils import DiceLoss
from torchvision import transforms
from loguru import logger

from metric import Evaluator


def train(epoch_num, args, model, train_loader, ce_loss, dice_loss, optimizer, scheduler):
    """Run one optimization epoch and log its component losses."""
    model.train()
    running_loss = 0.0
    running_ce_loss = 0.0
    running_dice_loss = 0.0
    for i_batch, sampled_batch in enumerate(train_loader):
        image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
        # print(torch.min(image_batch).item(), torch.max(image_batch).item())
        # print(torch.min(label_batch).item(), torch.max(label_batch).item())
        outputs = model(image_batch)
        loss_ce = ce_loss(outputs, label_batch[:].long())
        loss_dice = dice_loss(outputs, label_batch, softmax=True)
        loss = 0.5 * loss_ce + 0.5 * loss_dice
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        running_ce_loss += loss_ce.item()
        running_dice_loss += loss_dice.item()

    scheduler.step()
    lr = optimizer.param_groups[-1]["lr"]
    mean_loss = running_loss / (i_batch + 1)
    mean_ce_loss = running_ce_loss / (i_batch + 1)
    mean_dice_loss = running_dice_loss / (i_batch + 1)

    logger.info(f"Epoch [{epoch_num:03d}]: Training Loss: {mean_loss:.4f}, CE Loss : {mean_ce_loss:.4f}, "
                f"Dice Loss : {mean_dice_loss:.4f}, lr: {lr:.8f}")


def evaluate(args, model, trainloader, evaluator):
    """Evaluate the model on a loader using accumulated pixel metrics."""
    evaluator.reset()
    model.eval()
    for i_batch, sampled_batch in enumerate(trainloader):
        image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
        outputs = model(image_batch)
        result = outputs.argmax(dim=1)
        result = result.cuda()
        evaluator.add_batch(label_batch, result)

    Acc = evaluator.Pixel_Accuracy()
    Acc_list, Acc_class = evaluator.Pixel_Accuracy_Class()
    IoU_list, MIoU = evaluator.Mean_Intersection_over_Union()
    FWIoU = evaluator.Frequency_Weighted_Intersection_over_Union()
    precision, recall, f1 = evaluator.Mean_Precision_F1_and_Recall()
    kappa = evaluator.Kappa()
    prod_acc = evaluator.Producer_Accuracy()
    user_acc = evaluator.User_Accuracy()
    logger.info(
        "Training Accuracy: PA:{}, mPA:{}, mIoU:{}, fwIoU: {}, precision:{}, recall:{}, f1 score:{}, kappa:{}, prod_acc:{}, user_acc:{}".format(
            Acc, Acc_class, MIoU, FWIoU, precision, recall, f1, kappa, prod_acc, user_acc))

    return Acc


def trainer_pv(args, model, snapshot_path):
    """Configure and execute the photovoltaic segmentation training loop."""
    from datasets.dataset_pv import PV_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    db_train = PV_dataset(base_dir=args.root_path, split="train", transform=transforms.Compose(
        [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        """Derive a reproducible Python seed for each data-loading worker."""
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr,
                          momentum=0.9, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    max_epoch = args.max_epochs
    # max_epoch = max_iterations // len(trainloader) + 1
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(
        len(trainloader), max_iterations))
    evaluate_interval = 10
    save_interval = 50
    evaluator = Evaluator(num_class=num_classes)
    for epoch_num in range(max_epoch):
        train(epoch_num, args, model, trainloader,
              ce_loss, dice_loss, optimizer, scheduler)
        if (epoch_num + 1) % evaluate_interval == 0:
            acc = evaluate(args, model, trainloader, evaluator)
            if (epoch_num + 1) % save_interval == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logger.info("save model to {}".format(save_mode_path))

    return "Training Finished!"
