#sigmod 神经元64
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from hyperopt import hp, fmin, tpe, STATUS_OK, Trials, space_eval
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
def decreasing_subtraction(dataframe):
    # 从第二列开始，依次进行递减相减操作
    for col in range(2, len(dataframe.columns)):
        # 计算当前列和下一列的差值，并更新当前列
        dataframe.iloc[:, col-1] = dataframe.iloc[:, col-1] - dataframe.iloc[:, col]

    # 删除最后一列
    dataframe = dataframe.iloc[:, :-1]

    return dataframe
X = decreasing_subtraction(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 可以在这里进行进一步的数据处理或建模操作
print(X_train.shape)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from hyperopt import hp, fmin, tpe, STATUS_OK, Trials
import matplotlib.pyplot as plt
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
# 定义 MLP 模型
class MLPRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, activation_fn, dropout_rate):
        super(MLPRegressionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = activation_fn
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class MLPRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, activation_fn, dropout_rate):
        super(MLPRegressionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = activation_fn
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 目标函数
def objective(params):
    activation_fn = {'relu': nn.ReLU(), 'tanh': nn.Tanh(), 'sigmoid': nn.Sigmoid()}[params['activation']]
    model = MLPRegressionModel(input_dim=X_train.shape[1], hidden_dim=int(params['hidden_dim']), output_dim=5, activation_fn=activation_fn, dropout_rate=params['dropout_rate'])
    optimizer = {'adam': torch.optim.Adam, 'sgd': torch.optim.SGD}[params['optimizer']](model.parameters(), lr=params['lr'])
    criterion = nn.MSELoss()
    total_loss = 0
    for epoch in range(50):  # 为加速优化过程，减少迭代次数
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return {'loss': total_loss / len(train_loader), 'status': STATUS_OK, 'params': params}

# 定义搜索空间
space = {
    'lr': hp.loguniform('lr', np.log(1e-5), np.log(1e-1)),
    'hidden_dim': hp.choice('hidden_dim', [64, 128, 256, 512]),
    'activation': hp.choice('activation', ['relu', 'tanh', 'sigmoid']),
    'dropout_rate': hp.uniform('dropout_rate', 0.0, 0.5),
    'optimizer': hp.choice('optimizer', ['adam', 'sgd']),
    'batch_size': hp.choice('batch_size', [16, 32, 64, 128])
}

# 执行优化并收集数据
trials = Trials()
best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=100, trials=trials)

# 提取每次试验的参数和损失
results = [{'loss': trial['result']['loss'], **trial['result']['params']} for trial in trials.trials]
results_df = pd.DataFrame(results)

# 可视化
def plot_param_vs_loss(param_name, results_df, log_scale=False):
    plt.figure(figsize=(10, 5))
    plt.scatter(results_df[param_name], results_df['loss'], alpha=0.5)
    if log_scale:
        plt.xscale('log')
    plt.xlabel(param_name)
    plt.ylabel('Loss')
    plt.title(f'{param_name} vs Loss')
    plt.show()

plot_param_vs_loss('lr', results_df, log_scale=True)
plot_param_vs_loss('dropout_rate', results_df)

def plot_categorical_param_vs_loss(param_name, results_df):
    categories = results_df[param_name].unique()
    plt.figure(figsize=(10, 5))
    for category in categories:
        subset = results_df[results_df[param_name] == category]
        plt.plot(subset['loss'], label=f'{param_name}: {category}')
    plt.xlabel('Trial')
    plt.ylabel('Loss')
    plt.title(f'{param_name} vs Loss')
    plt.legend()
    plt.show()

plot_categorical_param_vs_loss('activation', results_df)
plot_categorical_param_vs_loss('optimizer', results_df)
plot_categorical_param_vs_loss('hidden_dim', results_df)
# 可视化批量大小的优化过程与损失的关系
plot_categorical_param_vs_loss('batch_size', results_df)
print("Best parameters:", best)