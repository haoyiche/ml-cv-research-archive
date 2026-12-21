# 开发人员: Z
# 开发时间: 2024/3/20 14:47
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, precision_recall_fscore_support, \
    confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
# 加载数据集
data = scipy.io.loadmat('.\matlab.mat')
X = data['shuruCopy']*1e8  # 输入数据
X = X.astype(np.float32)
# X = X.T
Y = data['fenlei4']  # 输出标签
Y = Y.ravel()
X = torch.Tensor(X)
Y = torch.Tensor(Y)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")




# 划分训练集和测试集
test_size = 0.2  # 测试集比例
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size)

scaler = StandardScaler()
X_train = torch.Tensor(scaler.fit_transform(X_train))
# X_train = torch.reshape(X_train, [int(X_train.size(0)), 1, 1024])
X_test = torch.Tensor(scaler.fit_transform(X_test))
# X_test = torch.reshape(X_test, [int(X_test.size(0)), 1, 1024])
X_train, X_test, y_train, y_test=X_train.to(device), X_test.to(device), y_train.to(device), y_test.to(device)
# 创建数据加载器
# seq_len, n_features = 1, 1024
batch_size = 64
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
#
# # 生成示例数据
# X_train = np.random.rand(4400, 1024)
# y_train = np.random.randint(0, 5, size=4400)
#
# # 将数据转换为torch.Tensor类型
# X_train_tensor = torch.tensor(X_train, dtype=torch.float32).clone().detach()
# y_train_tensor = torch.tensor(y_train, dtype=torch.long).clone().detach()
#
# # 创建数据加载器
# train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
# train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# 定义LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


# 初始化模型
input_size = 1024
hidden_size = 32
num_layers = 2
num_classes = 5
model = LSTMModel(input_size, hidden_size, num_layers, num_classes)
model=model.to(device)
# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
train_results=[]
train_label=[]
test_results=[]
test_label=[]
# train_losses = []
# val_losses = []
test_losses = []
# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
    for i, (inputs, labels) in enumerate(train_loader):
        labels=labels.long()
        # 向前传播
        inputs = inputs.reshape((inputs.size(0), 1, 1024))
        outputs = model(inputs)

        train_results.extend(torch.argmax(outputs, dim=1).tolist())
        train_label.extend(labels.tolist())

        # _, outputs = torch.max(outputs, 1)
        # outputs=outputs.reshape(-1,1)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')

print('Finished Training')

model = model.eval()
with torch.no_grad():

    # # validation steps
    # for i, seq_true in enumerate(validation_loader):
    #     seq_true = seq_true.to(device)
    #     seq_pred = model(seq_true)
    #     loss = criterion(seq_pred, seq_true)
    #     val_losses.append(loss.item())

    # normal_test steps
    for i, (b_x, b_y) in enumerate(test_loader):

        b_y = b_y.long()
        b_x = b_x.reshape((b_x.size(0), 1, 1024))
        seq_pred = model(b_x)

        test_results.extend(torch.argmax(seq_pred, dim=1).tolist())
        test_label.extend(b_y.tolist())

        loss = criterion(seq_pred, b_y)
        test_losses.append(loss.item())

    # anomaly_test steps
    # for i, seq_true in enumerate(anomaly_loader):
    #     seq_true = seq_true.to(device)
    #     seq_pred = model(seq_true)
    #     loss = criterion(seq_pred, seq_true)
    #     anomaly_losses.append(loss.item())

# train_loss = np.mean(train_losses)
# val_loss = np.mean(val_losses)
test_loss = np.mean(test_losses)
# anomaly_loss = np.mean(anomaly_losses)
# history['train'].append(train_loss)
print(f'Epoch {epoch}:  {" "*6} test loss {test_loss}')

# model.load_state_dict(best_model_wts)


# 计算准确率
Train_accuracy = accuracy_score(train_label, train_results)

# 计算召回率
Train_recall = recall_score(train_label, train_results, average='macro')
'''''''''''''''''''''''
# 计算 F1 分数
Train_f1 = f1_score(train_label, train_results, average='macro')

# 计算精确度
Train_precision = precision_score(train_label, train_results, average='macro')

# 输出结果
print(f"Train_Accuracy: {Train_accuracy:.4f}")
print(f"Train_Recall: {Train_recall:.4f}")
print(f"Train_F1 Score: {Train_f1:.4f}")
print(f"Train_Precision: {Train_precision:.4f}")

# 计算准确率
Test_accuracy = accuracy_score(test_label, test_results)

# 计算召回率
Test_recall = recall_score(test_label, test_results, average='macro')

# 计算 F1 分数
Test_f1 = f1_score(test_label, test_results, average='macro')

# 计算精确度
Test_precision = precision_score(test_label, test_results, average='macro')

# 输出结果
print(f"Test_Accuracy: {Test_accuracy:.4f}")
print(f"Test_Recall: {Test_recall:.4f}")
print(f"Test_F1 Score: {Test_f1:.4f}")
print(f"Test_Precision: {Test_precision:.4f}")
'''''''''''''''''''''''''''''''''''''''''''''
print('--------------Training result---------------------')
# 计算准确率、精确率、召回率和F1值
accuracy = accuracy_score(train_label, train_results)
# 获取每个类别的唯一值
unique_classes = set(train_label)

# 初始化一个字典来存储每个类别的正确预测数和总预测数
class_correct = {class_label: 0 for class_label in unique_classes}
class_total = {class_label: 0 for class_label in unique_classes}

# 遍历预测结果和标签，统计每个类别的正确预测数和总预测数
for pred, true in zip(train_results, train_label):
    if pred == true:
        class_correct[true] += 1
    class_total[true] += 1

# 输出每个类别的识别准确率
print("Class-wise Accuracy:")
for class_label in unique_classes:
    class_acc = class_correct[class_label] / class_total[class_label]
    print(f"Class {class_label}: {class_acc:.4f}")

# 输出总体准确率
print("\nOverall Accuracy:", accuracy)

precision, recall, f1, _ = precision_recall_fscore_support(train_label, train_results, average=None)

# 计算各类别评价指标的平均值
average_precision = precision.mean()
average_recall = recall.mean()
average_f1 = f1.mean()

# 输出各个类别的评价指标
print("Class-wise Metrics:")
for i in range(len(precision)):
    print(f"Class {i}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}")

# 输出综合评价指标
print("\nOverall Metrics:")
print(f"Accuracy: \r{accuracy:.4f}")
print(f"Average Precision: \r{average_precision:.4f}")
print(f"Average Recall: \r{average_recall:.4f}")
print(f"Average F1 Score: \r{average_f1:.4f}")
print('--------------Testing result---------------------')
# 计算准确率、精确率、召回率和F1值
accuracy = accuracy_score(test_label, test_results)

# 获取每个类别的唯一值
unique_classes = set(test_label)

# 初始化一个字典来存储每个类别的正确预测数和总预测数
class_correct = {class_label: 0 for class_label in unique_classes}
class_total = {class_label: 0 for class_label in unique_classes}

# 遍历预测结果和标签，统计每个类别的正确预测数和总预测数
for pred, true in zip(test_results, test_label):
    if pred == true:
        class_correct[true] += 1
    class_total[true] += 1

# 输出每个类别的识别准确率
print("Class-wise Accuracy:")
for class_label in unique_classes:
    class_acc = class_correct[class_label] / class_total[class_label]
    print(f"Class {class_label}: {class_acc:.4f}")

# 输出总体准确率
print("\nOverall Accuracy:", accuracy)

precision, recall, f1, _ = precision_recall_fscore_support(test_label, test_results, average=None)

# 计算各类别评价指标的平均值
average_precision = precision.mean()
average_recall = recall.mean()
average_f1 = f1.mean()

# 输出各个类别的评价指标
print("Class-wise Metrics:")
for i in range(len(precision)):
    print(f"Class {i}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}")

# 输出综合评价指标
print("\nOverall Metrics:")
print(f"Accuracy: \r{accuracy:.4f}")
print(f"Average Precision: \r{average_precision:.4f}")
print(f"Average Recall: \r{average_recall:.4f}")
print(f"Average F1 Score: \r{average_f1:.4f}")

# 计算混淆矩阵
cm = confusion_matrix(test_label, test_results)
# 将混淆矩阵转换为DataFrame
confusion_df = pd.DataFrame(cm, index=['act_A', 'act_B', 'act_C', 'act_D', 'act_E'], columns=['pred_A', 'pred_B', 'pred_C', 'pred_D', 'pred_E'])


# 将DataFrame写入Excel文件
confusion_df.to_excel("confusion_matrix.xlsx", sheet_name='Confusion Matrix')


