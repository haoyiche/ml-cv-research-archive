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
# 读取 Excel 文件，假设文件名为 'data.xlsx'
file_path = 'origin_data.xlsx'
# file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
# 划分训练集和测试集，假设测试集占比为20%
print(X.shape)
def boxcox_transform(dataframe):
    transformed_data = pd.DataFrame()
    for column in dataframe.columns:
        if dataframe[column].nunique() > 1 and all(dataframe[column] > 0):
            transformed_column, _ = boxcox(dataframe[column])
            transformed_data[column] = transformed_column
        else:
            transformed_data[column] = dataframe[column]  # 如果不适合则保持未变换
    return transformed_data
X = boxcox_transform(X)
# 划分训练集和测试集，假设测试集占比为20%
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

# 使用 StandardScaler 进行数据归一化
scaler_X =MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_tensor = torch.tensor(scaler_X.fit_transform(X_train.values), dtype=torch.float32)
y_train_tensor = torch.tensor(scaler_y.fit_transform(y_train.values), dtype=torch.float32)
X_test_tensor = torch.tensor(scaler_X.transform(X_test.values), dtype=torch.float32)
y_test_tensor = torch.tensor(scaler_y.transform(y_test.values), dtype=torch.float32)

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor.unsqueeze(1), y_train_tensor)
test_dataset = TensorDataset(X_test_tensor.unsqueeze(1), y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# class Conv1DRegressionModel(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super(Conv1DRegressionModel, self).__init__()
#         self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
#         self.bn1 = nn.BatchNorm1d(32)
#         self.relu1 = nn.ReLU()
#         self.conv1d_2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
#         self.bn2 = nn.BatchNorm1d(64)
#         self.relu2 = nn.ReLU()
#         self.pool = nn.MaxPool1d(2)
#         self.dropout = nn.Dropout(0.5)
#         self.fc = nn.Linear(32768, output_dim)  # 确保这个维度与池化后的输出匹配
#         self.last_conv_output = None
#
#     def forward(self, x):
#         x = self.conv1d_1(x)
#         x = self.bn1(x)
#         x = self.relu1(x)
#         x = self.conv1d_2(x)
#         x = self.bn2(x)
#         x = self.relu2(x)
#         self.last_conv_output = x.clone()  # 在池化前存储卷积输出
#         x = self.pool(x)
#         x = self.dropout(x)
#         x = x.view(x.size(0), -1)
#         output = self.fc(x)
#         return output
# 优化后
class Conv1DRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_filters, dropout_rate):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.relu1 = nn.ReLU()
        self.conv1d_2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters*2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters*2)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_filters*2 * (input_dim // 2), output_dim)

    def forward(self, x):
        x = self.conv1d_1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1d_2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
# 创建模型实例、定义损失函数和优化器
# 超参数
batch_size = int(39.05873014857237)
dropout_rate = 0.2295291467855147
learning_rate = np.exp(-7.358793497080347)
num_filters = int(49.60062082480883)

# 初始化模型
model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=5, num_filters=num_filters, dropout_rate=dropout_rate)


# 数据加载器
# model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=5)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 将模型和数据移动到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
X_train_tensor, y_train_tensor = X_train_tensor.to(device), y_train_tensor.to(device)
X_test_tensor, y_test_tensor = X_test_tensor.to(device), y_test_tensor.to(device)

# 训练模型
num_epochs = 1000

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
    y_pred = model(X_test_tensor.unsqueeze(1))

# 将预测结果逆归一化
y_pred = scaler_y.inverse_transform(y_pred.cpu().numpy())
y_true = y_test.values

# 计算均方根误差（RMSE）
rmse = mean_squared_error(y_true, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')

# 计算 R2 score、MSE、MAE 和 MRE（按列）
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

# 计算整体的 RMSE 和 MAE
rmse = mean_squared_error(y_true, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')

mae_col = mean_absolute_error(y_true, y_pred)
print(f'平均绝对误差（MAE） : {mae_col}')
# # 定义模型