#sigmod 神经元64
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from scipy.stats import boxcox
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import StandardScaler
# 读取 Excel 文件，假设文件名为 'your_data.xlsx'
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
# 划分训练集和测试集，假设测试集占比为20%
print(X.shape)
# def boxcox_transform(dataframe):
#     transformed_data = pd.DataFrame()
#     for column in dataframe.columns:
#         if dataframe[column].nunique() > 1 and all(dataframe[column] > 0):
#             transformed_column, _ = boxcox(dataframe[column])
#             transformed_data[column] = transformed_column
#         else:
#             transformed_data[column] = dataframe[column]  # 如果不适合则保持未变换
#     return transformed_data
# X = boxcox_transform(X)
# # 划分训练集和测试集，假设测试集占比为20%
# def decreasing_subtraction(dataframe):
#     # 从第二列开始，依次进行递减相减操作
#     for col in range(2, len(dataframe.columns)):
#         # 计算当前列和下一列的差值，并更新当前列
#         dataframe.iloc[:, col-1] = dataframe.iloc[:, col-1] - dataframe.iloc[:, col]
#
#     # 删除最后一列
#     dataframe = dataframe.iloc[:, :-1]
#
#     return dataframe
# X = decreasing_subtraction(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 可以在这里进行进一步的数据处理或建模操作
print(X_train.shape)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# 将数据转换为 PyTorch Tensor

# 使用 StandardScaler 进行数据归一化
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_tensor = torch.tensor(scaler_X.fit_transform(X_train.values), dtype=torch.float32)
y_train_tensor = torch.tensor(scaler_y.fit_transform(y_train.values), dtype=torch.float32)

X_test_tensor = torch.tensor(scaler_X.transform(X_test.values), dtype=torch.float32)
y_test_tensor = torch.tensor(scaler_y.transform(y_test.values), dtype=torch.float32)

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义 Transformer 模型
# 定义卷积神经网络模型
# 定义全连接神经网络模型
class MLPRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPRegressionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 创建模型实例、定义损失函数和优化器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLPRegressionModel(input_dim=X.shape[1], hidden_dim=256, output_dim=5)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.002307398358550576)

# 训练模型
num_epochs = 1500
model.to(device)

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





# 在测试集上进行预测
model.eval()
with torch.no_grad():
    # 将测试数据也转移到GPU
    X_test_tensor = X_test_tensor.to(device)
    y_pred = model(X_test_tensor)

# 将预测结果逆归一化
# 将预测结果转回CPU（如果需要）进行后续处理
y_pred = y_pred.to('cpu')
y_pred = scaler_y.inverse_transform(y_pred.numpy())
y_true = y_test.values

# 计算均方根误差（RMSE）
rmse = mean_squared_error(y_true, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')

import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 计算 R2 score、MSE、MAE 和 MRE（按列）
element_labels = ['Ca', 'Mg', 'Si', 'O', 'C']

# 创建图和子图：三行两列，但只用五个
fig, axes = plt.subplots(3, 2, figsize=(20, 15))  # figsize根据需要调整

# 用于存储图表位置的列表
positions = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]

for i, element in enumerate(element_labels):
    # 从positions列表获取子图的行和列
    row, col = positions[i]
    ax = axes[row, col]  # 指定子图位置

    # 获取每一列的实际值和预测值
    y_true_col = y_true[:, i]
    y_pred_col = y_pred[:, i]

    # 计算 R2 score
    r2_col = r2_score(y_true_col, y_pred_col)
    print(f'R2 评分 ({element}): {r2_col}')

    # 计算均方误差（MSE）
    mse_col = mean_squared_error(y_true_col, y_pred_col)
    print(f'均方误差（MSE） ({element}): {mse_col}')

    # 计算平均绝对误差（MAE）
    mae_col = mean_absolute_error(y_true_col, y_pred_col)
    print(f'平均绝对误差（MAE） ({element}): {mae_col}')

    # 计算平均相对误差（MRE）
    mre_col = np.mean(np.abs((y_true_col - y_pred_col) / np.maximum(np.abs(y_true_col), 1e-8))) * 100
    print(f'平均相对误差（MRE） ({element}): {mre_col:.2f}%')

    # 绘制散点图和线性拟合线
    ax.scatter(y_true_col, y_pred_col, alpha=0.5, label=f'{element} Actual vs. Predicted')
    ax.plot([y_true_col.min(), y_true_col.max()], [y_true_col.min(), y_true_col.max()], 'k--', lw=2)
    ax.set_title(f'{element} - 实际 vs 预测')
    ax.set_xlabel('实际值')
    ax.set_ylabel('预测值')
    ax.legend()

# 隐藏第三行第二列的子图（不使用的位置）
axes[2, 1].axis('off')

plt.tight_layout()  # 调整子图间距
plt.show()
# result = np.hstack((y_true,y_pred))
# data_out = pd.DataFrame(result)
# data_out.to_excel('out_data.xlsx')