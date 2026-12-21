import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from skopt import BayesSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import boxcox
from bayes_opt import BayesianOptimization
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


# 定义模型
# 定义模型架构
class Conv1DRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_filters, dropout_rate):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.relu1 = nn.ReLU()
        self.conv1d_2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters * 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters * 2)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout_rate)
        # 计算输入尺寸
        total_dim = num_filters * 2 * (input_dim // 2)
        self.fc = nn.Linear(total_dim, output_dim)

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



# 设备设置
# model = model.to(device)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train_tensor = X_train_tensor.to(device)
y_train_tensor = y_train_tensor.to(device)
X_test_tensor = X_test_tensor.to(device)
y_test_tensor = y_test_tensor.to(device)

# 定义目标函数和超参数优化
def train_evaluate(num_filters, dropout_rate, log_learning_rate, batch_size):
    # 超参数
    num_filters = int(num_filters)
    dropout_rate = float(dropout_rate)
    learning_rate = np.exp(float(log_learning_rate))
    batch_size = int(batch_size)

    model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=5, num_filters=num_filters,
                                  dropout_rate=dropout_rate)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(50):  # 训练周期
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor.unsqueeze(1)).cpu().numpy()
        y_true = y_test.values

    rmse = mean_squared_error(y_true, y_pred, squared=False)
    return -rmse

# 设置超参数的界限
pbounds = {
    'num_filters': (16, 64),
    'dropout_rate': (0.1, 0.5),
    'log_learning_rate': (np.log(1e-5), np.log(1e-2)),
    'batch_size': (16, 64)
}

optimizer = BayesianOptimization(
    f=train_evaluate,
    pbounds=pbounds,
    random_state=1,
)

optimizer.maximize(
    init_points=5,
    n_iter=25,
)

print("最优超参数：")
print(optimizer.max)

# 可视化超参数优化过程
plt.figure(figsize=(12, 10))
plt.subplot(2, 2, 1)
plt.scatter(optimizer.space.params[:, 0], optimizer.space.target, label='num_filters')
plt.title("Number of Filters Optimization")
plt.legend()

plt.subplot(2, 2, 2)
plt.scatter(optimizer.space.params[:, 1], optimizer.space.target, label='dropout_rate')
plt.title("Dropout Rate Optimization")
plt.legend()

plt.subplot(2, 2, 3)
plt.scatter(optimizer.space.params[:, 2], optimizer.space.target, label='learning_rate')
plt.title("Learning Rate Optimization")
plt.legend()

plt.subplot(2, 2, 4)
plt.scatter(optimizer.space.params[:, 3], optimizer.space.target, label='batch_size')
plt.title("Batch Size Optimization")
plt.legend()

plt.tight_layout()
plt.show()