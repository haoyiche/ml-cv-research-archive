from utils.shice_train_test_split import read_split_data
from utils import  CacheDataSet, GetLogging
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
from sklearn.metrics import multilabel_confusion_matrix
from tqdm import tqdm
import sys
import itertools

# 显示混淆矩阵
def plot_confuse(truelabel, predictions):
    # 获得预测结果
    #  predictions = predict(model,x_val)
    #  #获得真实标签
    #  truelabel = y_val.argmax(axis=-1)   # 将one-hot转化为label
    mm = multilabel_confusion_matrix(y_true=truelabel, y_pred=predictions)
    print(mm)
    for m in range(mm.shape[0]):
        cm = mm[m]
        plt.figure()
        # 指定分类类别
        classes = range(np.max(truelabel)+1)
        title='Confusion matrix'
        #混淆矩阵颜色风格
        cmap=plt.cm.Blues
        cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.tick_params(labelsize=9)

        thresh = cm.max() / 2.
        # 按照行和列填写百分比数据
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, '{:.2f}'.format(cm[i, j]), horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
        # plt.xticks(['COVID-19', 'Pneumonia', 'Normal'])
        plt.tight_layout()
        plt.gcf().subplots_adjust(left=0.001, top=0.93, bottom=0.23)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        # plt.savefig('./image/{}_cm.png'.format(modelName))
        plt.show()

if __name__ == '__main__':
    font = cv2.FONT_HERSHEY_SIMPLEX
    org = (0, 30)
    fontScale = 1
    color = (255, 0, 0)
    thickness = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_path = './test'
    weight_path = './weights/shuru_ViT_best_model.pth'
    dataset_name = r"database_ch0_no0.mat"

    train_data, test_data, train_label, test_label = read_split_data(dataset_name, 1)

    val_transform = transforms.Compose([transforms.ToTensor()])

    val_dataset = CacheDataSet(images_path=test_data,
                               images_class=test_label,
                               transform=val_transform)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=32,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=0)

    model = ViT(image_size=(1, 1024), patch_size=(1, 32), num_classes=5, dim=64, depth=6, heads=4,
                mlp_dim=128, dropout=0.1, emb_dropout=0.1, channels=1).to(device)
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

    print(classification_report(label_list, pred_list,digits=4))
    print(pos)
    plot_confuse(label_list, pred_list)
# 计算混淆矩阵
    cm = confusion_matrix(label_list, pred_list)
    # 将混淆矩阵转换为DataFrame
    confusion_df = pd.DataFrame(cm, index=['act_A', 'act_B', 'act_C', 'act_D', 'act_E'],
                                columns=['pred_A', 'pred_B', 'pred_C', 'pred_D', 'pred_E'])
    # 将DataFrame写入Excel文件
    confusion_df.to_excel("confusion_matrix.xlsx", sheet_name='Confusion Matrix')
"""将list变量写入Excel表格中
import pandas as pd
# 转换为Dataframe格式
df = pd.DataFrame(pred_list, columns=['pred'])
# 写入Excel文件
df.to_excel('pred_list.xlsx', index=False)
"""