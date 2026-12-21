from utils import read_split_data, Config, CacheDataSet, GetLogging
import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
from torch.optim import lr_scheduler
import math
import pandas as pd
import numpy as np
from models import ViT
import os
from glob import glob
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, recall_score, f1_score, precision_score, classification_report
from tqdm import tqdm
import sys

if __name__ == '__main__':
    font = cv2.FONT_HERSHEY_SIMPLEX
    org = (0, 30)
    fontScale = 1
    color = (255, 0, 0)
    thickness = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_path = './test'
    weight_path = './weights/shuru_ViT_best_model.pth'
    dataset_name = r".\database_ch0_no0.mat"

    train_data, test_data, train_label, test_label = read_split_data(dataset_name, 0.1)

    val_transform = transforms.Compose([transforms.ToTensor()])

    val_dataset = CacheDataSet(images_path=test_data,
                               images_class=test_label,
                               transform=val_transform)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=32,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=0)

    model = ViT(image_size=(1, 1024), patch_size=(1, 32), num_classes=5, dim=1024, depth=12, heads=8,
                mlp_dim=2048, dropout=0.1, emb_dropout=0.1, channels=1).to(device)
    checkpoint = torch.load(weight_path)
    msg = model.load_state_dict(checkpoint, strict=False)

    accu_num = torch.zeros(1).to(device)  # 累计预测正确的样本数
    label_list, pred_list = [], []
    atten_lst, pos_lst = [], []
    sample_num = 0

    model.eval()
    data_loader = tqdm(val_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]

        pred, atten_metrix, pos = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        label_list.extend(labels.cpu().detach().numpy().tolist())
        pred_list.extend(pred_classes.cpu().detach().numpy().tolist())

        data_loader.desc = "acc: {:.3f}".format(accu_num.item() / sample_num)

        att = atten_lst.append(atten_metrix)
        pos = pos_lst.append(pos)

    print(classification_report(label_list, pred_list))
    print(pos)



