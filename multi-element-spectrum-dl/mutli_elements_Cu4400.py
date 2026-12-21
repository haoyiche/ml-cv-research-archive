# 开发人员: Z
# 开发时间: 2024/3/22 11:04
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.io
import torch
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, precision_recall_fscore_support, \
    confusion_matrix, multilabel_confusion_matrix

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
'''
# 加载数据集
data = scipy.io.loadmat('dataset_Cu.mat')
X = torch.Tensor(data['spectrum_noramlized'])  # 输入数据
Y = torch.Tensor(data['label']).long().to(device)  # 输出标签
X = torch.transpose(X, 0, 1)
'''
# 加载数据集
data = scipy.io.loadmat('matlab.mat')
X = data['shuruCopy']*1e8  # 输入数据
X = torch.Tensor(X.astype(np.float32))
Y = torch.Tensor(data['duofenlei']).long()  # 输出标签
# X = torch.transpose(X, 0, 1)

# Y = torch.transpose(Y, 0, 1)

# df = pd.DataFrame(X)
#
# # 将 DataFrame 写入 Excel 文件
# df.to_excel('input_transform_original.xlsx', index=False)

print(X.shape)
print(Y.shape)
X = torch.Tensor(X)
# X = torch.reshape(X, [1800, 1, 1024])
print(X.shape)

# 划分训练集和测试集
test_size = 0.2  # 测试集比例
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size)

scaler = StandardScaler()
X_train = torch.Tensor(scaler.fit_transform(X_train))
X_train = torch.reshape(X_train, [int(X_train.size(0)), 1, 1024])
X_test = torch.Tensor(scaler.fit_transform(X_test))
X_test = torch.reshape(X_test, [int(X_test.size(0)), 1, 1024])
X_train, X_test, y_train, y_test=X_train.to(device), X_test.to(device), y_train.to(device), y_test.to(device)
# 创建数据加载器
batch_size = 256
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)


class GammaSpectrumCNN(nn.Module):
    def __init__(self, num_classes):
        super(GammaSpectrumCNN, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=3, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=7, stride=3, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=1)
        # self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=7, stride=3, padding=1)
        # self.pool3 = nn.MaxPool1d(kernel_size=5, stride=1)

        self.fc1 = nn.Linear(64 * 107, 32)
        # self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = torch.tanh(self.conv1(x))
        # print(x.size())
        x = self.pool1(x)
        # print(x.size())
        x = torch.tanh(self.conv2(x))
        # print(x.size())
        x = self.pool2(x)
        # print(x.size())
        # x = torch.tanh(self.conv3(x))
        # print(x.size())
        # x = self.pool3(x)
        # print(x.size())

        x = x.view(x.size(0), 64 * 107)
        # x = x.view(-1, 128 * (x.size(-1) // 27))
        # print(x.size())
        x = torch.tanh(self.fc1(x))
        # print(x.size())
        # x = self.dropout(x)
        # print(x.size())
        x = self.fc2(x)
        # print(x.size())

        return x


EPOCH = 100
LR = 0.001
# 定义输入伽马能谱的长度和元素类别数
input_size = 1024
num_classes = 5

# 创建模型实例
gamma_spectrum_model = GammaSpectrumCNN(num_classes)
gamma_spectrum_model = gamma_spectrum_model.to(device)
# 打印模型结构
print(gamma_spectrum_model)

total_episodes = EPOCH * len(train_loader)
# 定义损失函数和优化器
criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(gamma_spectrum_model.parameters(), lr=LR, weight_decay=1E-3)


# lf = lambda x: ((1 + math.cos(x * math.pi / EPOCH)) / 2) * (1 - LR) + LR  # cosine
# scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

# optimizer = torch.optim.Adam(gamma_spectrum_model.parameters(), lr=LR, weight_decay=1e-5)
# optimizer_scheduler = StepLR(optimizer, step_size=int(total_episodes / 5), gamma=0.5)
# optimizer = optim.Adam(gamma_spectrum_model.parameters(), lr=0.01)
# count = 0

train_results=[]
train_label=[]
# test_results=[]
# test_label=[]

for epoch in range(EPOCH):
    accu_num = torch.zeros(1).to(device)
    accu_loss = torch.zeros(1).to(device)
    for step, (b_x, b_y) in enumerate(train_loader):  # gives batch data, normalize x when iterate train_loader
        # optimizer_scheduler.step(count)
        # count += 1

        output = gamma_spectrum_model(b_x)  # cnn output

        # print("Output shape:", output.shape)
        # print("Target shape:", b_y.shape)

        # output = output.reshape(-1, 1)
        # output=output.detach().numpy()
        # saveData_frame = pd.DataFrame(output)
        # saveData_frame.to_csv('./{}_{}.csv'.format('Cu', 'CNN'))
        # b_y = torch.squeeze(b_y)
        b_y = b_y.float()
        # pred_classes = torch.max(output, dim=1)[1]

        pred_classes = []
        for p in output:
            cla = []
            for i in range(len(p)):
                if p[i] >= 0.5:
                    cla.append(1)
                else:
                    cla.append(0)
            pred_classes.append(cla)

        train_results.extend(pred_classes)
        train_label.extend(b_y.tolist())

        loss = criterion(output, b_y)  # cross entropy loss
        optimizer.zero_grad()  # clear gradients for this training step
        loss.backward()  # backpropagation, compute gradients
        optimizer.step()  # apply gradients
        # accu_num += sum(output == b_y)
        accu_loss += loss.detach()

    # scheduler.step()
    # accuracy_tr = float(accu_num) / float(X_train.size(0))
    train_loss = float(accu_loss) / float(step+1)
    print('Epoch:', epoch, '|Step:', step,'|train loss:%.4f' % train_loss)


accu_num = 0  # 累计预测正确的样本数
label_list, pred_list = [], []
atten_lst, pos_lst = [], []
sample_num = 0
pred_test=0
accu_loss_test=0.0
gamma_spectrum_model.eval()
step=0
for step, data in enumerate(test_loader):
    images, labels = data
    sample_num += images.shape[0]
    # labels = torch.squeeze(labels)
    labels = labels.float()
    pred = gamma_spectrum_model(images.to(device))
    # pred_test = torch.max(pred, dim=1)[1]
    pred_classes = []
    for p in pred:
        cla = []
        for i in range(len(p)):
            if p[i] >= 0.5:
                cla.append(1)
            else:
                cla.append(0)
        pred_classes.append(cla)
    label_list.extend(labels.cpu().detach().numpy().tolist())
    pred_list.extend(pred_classes)
    loss_test = criterion(pred, labels)
    accu_loss_test += loss_test.detach()
    # accu_num += sum(pred == labels)

    # label_list.extend(labels.cpu().detach().numpy().tolist())
    # pred_list.extend(pred_test.cpu().detach().numpy().tolist())

    # test_loader.desc = "acc: {:.3f}".format(accu_num/ sample_num)

    # att = atten_lst.append(atten_metrix)
    # pos = pos_lst.append(pos)
# accuracy_test = float(accu_num) / float(sample_num)
print('|test loss:%.4f' % float(accu_loss_test / float((step + 1))))

# df = pd.DataFrame({'label_list': label_list, 'pred_list': pred_list})
# # 将数据框写入 Excel 文件
# df.to_excel('output.xlsx', index=False)
'''''''''''''''''
# 计算准确率
accuracy = accuracy_score(label_list, pred_list)

# 计算召回率
recall = recall_score(label_list, pred_list, average='macro')

# 计算 F1 分数
f1 = f1_score(label_list, pred_list, average='macro')

# 计算精确度
precision = precision_score(label_list, pred_list, average='macro')

# 输出结果
print(f"Accuracy: {accuracy:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"Precision: {precision:.4f}")
'''''''''''''''''

print('--------------Training result---------------------')
# 模拟预测结果和真实标签
# preds 是模型预测的结果，labels 是真实标签
preds = train_results
labels = train_label

# 遍历每个标签类别
for i in range(len(preds[0])):
    # 将所有预测值和真实标签值提取出来
    pred_labels = [1 if pred[i] >= 0.5 else 0 for pred in preds]
    true_labels = [label[i] for label in labels]

    # 计算精确率
    precision = precision_score(true_labels, pred_labels)
    print(f"Precision for label {i}: {precision:.4f}")

    # 计算召回率
    recall = recall_score(true_labels, pred_labels)
    print(f"Recall for label {i}: {recall:.4f}")

    # 计算 F1 值
    f1 = f1_score(true_labels, pred_labels)
    print(f"F1 Score for label {i}: {f1:.4f}")

    # 计算 accuracy 值
    accuracy = accuracy_score(true_labels, pred_labels)
    print(f"Accuracy for label {i}: {accuracy:.4f}")

    print()  # 输出空行分隔不同标签的评价指标


print('--------------Testing result---------------------')
# 模拟预测结果和真实标签
# preds 是模型预测的结果，labels 是真实标签
preds = pred_list
labels = label_list

# 遍历每个标签类别
for i in range(len(preds[0])):
    # 将所有预测值和真实标签值提取出来
    pred_labels = [1 if pred[i] >= 0.5 else 0 for pred in preds]
    true_labels = [label[i] for label in labels]

    # 计算精确率
    precision = precision_score(true_labels, pred_labels)
    print(f"Precision for label {i}: {precision:.4f}")

    # 计算召回率
    recall = recall_score(true_labels, pred_labels)
    print(f"Recall for label {i}: {recall:.4f}")

    # 计算 F1 值
    f1 = f1_score(true_labels, pred_labels)
    print(f"F1 Score for label {i}: {f1:.4f}")

    # 计算 accuracy 值
    accuracy = accuracy_score(true_labels, pred_labels)
    print(f"Accuracy for label {i}: {accuracy:.4f}")

    print()  # 输出空行分隔不同标签的评价指标



# 计算准确率
accuracy = accuracy_score(label_list, pred_list)
# 输出结果
print(f"Accuracy: {accuracy:.4f}")

# 计算多标签混淆矩阵
mcm = multilabel_confusion_matrix(labels, preds)

# 提取每个标签的混淆矩阵
confusion_matrices = {}
for i in range(len(mcm)):
    label_name = f"Label_{i+1}"  # 给每个标签命名
    confusion_matrices[label_name] = pd.DataFrame(mcm[i], index=['Act_Neg', 'Act_Pos'], columns=['Pred_Neg', 'Pred_Pos'])

# 将每个标签的混淆矩阵写入Excel文件
with pd.ExcelWriter("multi_label_confusion_matrices.xlsx") as writer:
    for label_name, confusion_matrix_df in confusion_matrices.items():
        confusion_matrix_df.to_excel(writer, sheet_name=label_name)




