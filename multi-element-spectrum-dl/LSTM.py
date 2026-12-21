# 开发人员: Z
# 开发时间: 2024/3/20 9:43
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, precision_recall_fscore_support, \
    multilabel_confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
# 加载数据集
data = scipy.io.loadmat('.\matlab.mat')
X = data['shuruCopy']*1e8  # 输入数据
X = X.astype(np.float32)
# X = X.T
Y = data['duofenlei']  # 输出标签
# Y = Y.ravel()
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
hidden_size = 256
num_layers = 1
num_classes = 5
model = LSTMModel(input_size, hidden_size, num_layers, num_classes)
model=model.to(device)
# 定义损失函数和优化器
criterion = nn.BCEWithLogitsLoss()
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
        # labels=labels.long()
        # 向前传播
        inputs = inputs.reshape((inputs.size(0), 1, 1024))
        outputs = model(inputs)

        train_results.extend(outputs.tolist())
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

        # b_y = b_y.long()
        b_x = b_x.reshape((b_x.size(0), 1, 1024))
        seq_pred = model(b_x)
        pred_classes = []
        for p in seq_pred:
            cla = []
            for i in range(len(p)):
                if p[i] >= 0.5:
                    cla.append(1)
                else:
                    cla.append(0)
            pred_classes.append(cla)
        test_results.extend(pred_classes)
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
preds = test_results
labels = test_label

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

