# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# from sklearn.preprocessing import StandardScaler
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset
# from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
#
# # 读取 Excel 文件，假设文件名为 'data.xlsx'
# file_path = 'origin_data.xlsx'
# df = pd.read_excel(file_path, header=None)  # 假设没有表头
#
# # 分割输入和输出数据
# X = df.iloc[:, :-5]  # 前1024列为输入数据
# y = df.iloc[:, -5:]  # 最后五列为输出数据
# # 划分训练集和测试集，假设测试集占比为20%
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
# # 使用 StandardScaler 进行数据归一化
# scaler_X = StandardScaler()
# scaler_y = StandardScaler()
#
# X_train_tensor = torch.tensor(scaler_X.fit_transform(X_train.values), dtype=torch.float32)
# y_train_tensor = torch.tensor(scaler_y.fit_transform(y_train.values), dtype=torch.float32)
# X_test_tensor = torch.tensor(scaler_X.transform(X_test.values), dtype=torch.float32)
# y_test_tensor = torch.tensor(scaler_y.transform(y_test.values), dtype=torch.float32)
#
# # 创建 TensorDataset 和 DataLoader
# train_dataset = TensorDataset(X_train_tensor.unsqueeze(1), y_train_tensor)
# test_dataset = TensorDataset(X_test_tensor.unsqueeze(1), y_test_tensor)
#
# batch_size = 32
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
#
# # class Conv1DRegressionModel(nn.Module):
# #     def __init__(self, input_dim, output_dim):
# #         super(Conv1DRegressionModel, self).__init__()
# #         self.conv1d = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3)
# #         self.relu = nn.ReLU()
# #         self.fc = nn.Linear(64 * (input_dim - 2), output_dim)
# #
# #     def forward(self, x):
# #         x = self.conv1d(x)
# #         x = self.relu(x)
# #         x = x.view(x.size(0), -1)
# #         x = self.fc(x)
# #         return x
# class Conv1DRegressionModel(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super(Conv1DRegressionModel, self).__init__()
#         self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3)
#         self.conv1d_2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
#         self.relu = nn.ReLU()
#         self.fc = nn.Linear(64 * (input_dim - 4), output_dim)
#
#     def forward(self, x):
#         x = self.conv1d_1(x)
#         x = self.relu(x)
#         x = self.conv1d_2(x)
#         x = self.relu(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x
#
# # 创建模型实例、定义损失函数和优化器
# model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=5)
# criterion = nn.MSELoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
#
# # 训练模型
# num_epochs = 1000
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
#
# for epoch in range(num_epochs):
#     model.train()
#     total_loss = 0.0
#     for inputs, targets in train_loader:
#         inputs, targets = inputs.to(device), targets.to(device)
#
#         optimizer.zero_grad()
#         outputs = model(inputs)
#         loss = criterion(outputs, targets)
#         loss.backward()
#         optimizer.step()
#
#         total_loss += loss.item()
#
#     average_loss = total_loss / len(train_loader)
#     print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {average_loss:.4f}")
#
# # 在测试集上进行预测
# model.eval()
# with torch.no_grad():
#     y_pred = model(X_test_tensor.unsqueeze(1).to(device))
#
# # 将预测结果逆归一化
# y_pred = scaler_y.inverse_transform(y_pred.numpy())
# y_true = y_test.values
#
# # 计算均方根误差（RMSE）
# rmse = mean_squared_error(y_true, y_pred, squared=False)
# print(f'Root Mean Squared Error (RMSE): {rmse}')
#
# # 计算 R2 score、MSE、MAE 和 MRE（按列）
# element_labels = ['Th(ppm)', 'U(ppm)', 'UGSL-2', 'K(%)']
#
# for i, element in enumerate(element_labels):
#     # 获取每一列的实际值和预测值
#     y_true_col = y_true[:, i]
#     y_pred_col = y_pred[:, i]
#
#     # 计算 R2 score
#     r2_col = r2_score(y_true_col, y_pred_col)
#     print(f'R2 评分 ({element}): {r2_col}')
#
#     # 计算均方误差（MSE）
#     mse_col = mean_squared_error(y_true_col, y_pred_col)
#     print(f'均方误差（MSE） ({element}): {mse_col}')
#
#     rmse = mean_squared_error(y_true_col, y_pred_col, squared=False)
#     print(f'Root Mean Squared Error (RMSE): {rmse}')
#
#     # 计算平均绝对误差（MAE）
#     mae_col = mean_absolute_error(y_true_col, y_pred_col)
#     print(f'平均绝对误差（MAE） ({element}): {mae_col}')
#
#     # 计算平均相对误差（MRE）
#     mre_col = np.mean(np.abs((y_true_col - y_pred_col) / np.maximum(np.abs(y_true_col), 1e-8))) * 100
#     print(f'平均相对误差（MRE） ({element}): {mre_col:.2f}%')
#
#     # 绘制每列的预测值与实际值的线性拟合结果
#     plt.figure(figsize=(8, 6))
#     plt.scatter(y_true_col, y_pred_col, alpha=0.5)
#     plt.plot([y_true_col.min(), y_true_col.max()], [y_true_col.min(), y_true_col.max()], 'k--', lw=2)
#     plt.title(f'{element} - 实际 vs 预测')
#     plt.xlabel('实际值')
#     plt.ylabel('预测值')
#     plt.show()
# rmse = mean_squared_error(y_true, y_pred, squared=False)
# print(f'Root Mean Squared Error (RMSE): {rmse}')
# mae_col = mean_absolute_error(y_true, y_pred)
# print(f'平均绝对误差（MAE） : {mae_col}')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import boxcox
import scipy.io
import h5py

# 打开文件

# 打开文件
with h5py.File('orifea.mat', 'r') as file:
    print("Keys in the file:")
    for key in file.keys():
        print(key)

    # 如果你想查看更详细的结构，可以继续深入
    print("\nStructure and content preview:")
    for key in file.keys():
        print(f"Key: {key}")
        # 打印每个键的部分数据进行预览，注意这里使用 [:] 可能会消耗大量内存如果数据量大
        # 如果数据集很大，你可能想要使用更小的切片或者仅查看数据的属性
        try:
            data = file[key]
            print("Data type:", type(data))
            print("Data shape:", data.shape)

            # 如果数据较大，可以只打印部分数据以预览
            print("Data snippet:", data[:1])
        except Exception as e:
            print("Error reading key '{}': {}".format(key, e))
with h5py.File('orifea.mat', 'r') as file:
    # 提取Xtest_0数据
    Xtest_0 = np.array(file['Xtest_0'][:])
    print("Xtest_0 data:", Xtest_0)
    print("Shape of Xtest_0:", Xtest_0.shape)

    # 提取Xtrain_0数据
    Xtrain_0 = np.array(file['Xtrain_0'][:])
    print("Xtrain_0 data:", Xtrain_0)
    print("Shape of Xtrain_0:", Xtrain_0.shape)

    # 提取Ytest数据
    Ytest = np.array(file['Ytest'][:])
    print("Ytest data:", Ytest)
    print("Shape of Ytest:", Ytest.shape)

    # 提取Ytrain数据
    Ytrain = np.array(file['Ytrain'][:])
    print("Ytrain data:", Ytrain)
    print("Shape of Ytrain:", Ytrain.shape)
# file_path = 'add_data.xlsx'
# df = pd.read_excel(file_path, header=None)  # 假设没有表头
X_train=Xtrain_0.T
X_test=Xtest_0.T
y_test=Ytest.T
y_train=Ytrain.T
# 分割输入和输出数据

# 划分训练集和测试集，假设测试集占比为20%


# 使用 StandardScaler 进行数据归一化
scaler_X =MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_tensor = torch.tensor(scaler_X.fit_transform(X_train), dtype=torch.float32)
y_train_tensor = torch.tensor(scaler_y.fit_transform(y_train), dtype=torch.float32)
X_test_tensor = torch.tensor(scaler_X.transform(X_test), dtype=torch.float32)
y_test_tensor = torch.tensor(scaler_y.transform(y_test), dtype=torch.float32)

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor.unsqueeze(1), y_train_tensor)
test_dataset = TensorDataset(X_test_tensor.unsqueeze(1), y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


class Conv1DRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3)
        self.conv1d_2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(64 * (input_dim - 4), output_dim)

    def forward(self, x, return_features=False):
        x = self.conv1d_1(x)
        x = self.relu(x)
        features_1 = x

        x = self.conv1d_2(x)
        x = self.relu(x)
        features_2 = x

        x = x.view(x.size(0), -1)

        if return_features:
            return features_1, features_2, self.fc(x)
        return self.fc(x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=1)
model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    average_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {average_loss:.4f}")

# 提取特征
model.eval()
with torch.no_grad():
    for inputs, _ in test_loader:
        inputs = inputs.to(device)
        features_1, features_2, final_output = model(inputs, return_features=True)
        print("Features from first convolutional layer:", features_1.shape)
        print("Features from second convolutional layer:", features_2.shape)
        print("Output from fully connected layer:", final_output.shape)
        break  # 只显示第一个批次的特征

# 在测试集上进行预测并计算准确率
model.eval()
total_correct = 0
total_samples = 0
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        predicted = (outputs > 0).float()  # 使用0作为分类阈值
        total_correct += (predicted == targets).sum().item()
        total_samples += targets.size(0)

accuracy = total_correct / total_samples
print(f"Accuracy: {accuracy:.4f}")