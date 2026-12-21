import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
# 划分训练集和测试集，假设测试集占比为20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 假设 X_train 和 y_train 是你的训练数据
# X_train 是形状为 (1836, 1024) 的输入数据
# y_train 是形状为 (1836, 5) 的目标数据

X_train_tensor = torch.from_numpy(X_train.values).float()
y_train_tensor = torch.from_numpy(y_train.values).float()

# 使用 StandardScaler 进行数据归一化
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_tensor = torch.tensor(scaler_X.fit_transform(X_train.values), dtype=torch.float32)
y_train_tensor = torch.tensor(scaler_y.fit_transform(y_train.values), dtype=torch.float32)

# 创建 TensorDataset
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

# 定义 MLP 模型
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, activation_function):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.activation = activation_function()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x

# 创建 MLP 包装类
class PyTorchMLP(BaseEstimator, RegressorMixin):
    def __init__(self, input_size, output_size, hidden_size=128, activation_function=nn.ReLU, lr=0.001, epochs=100):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.activation_function = activation_function
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        self.model = MLP(self.input_size, self.hidden_size, self.output_size, self.activation_function)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0
            for inputs, labels in train_loader:
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            average_loss = total_loss / len(train_loader)

            print(f'Epoch [{epoch+1}/{self.epochs}], Loss: {average_loss}')

        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(X)
        return y_pred

# 创建参数搜索范围
param_grid = {
    'hidden_size': [64, 128, 256],
    'activation_function': [nn.ReLU, nn.Tanh, nn.Sigmoid],
    'lr': [0.001, 0.01, 0.1],
    'epochs': [50, 100, 200]
}

# 使用 GridSearchCV 进行参数搜索
model = PyTorchMLP(input_size=X_train.shape[1], output_size=y_train.shape[1])
grid_search = GridSearchCV(model, param_grid, scoring='neg_mean_squared_error', cv=3, verbose=2)
grid_search.fit(X_train_tensor, y_train_tensor)

# 输出最优参数
best_params = grid_search.best_params_
print(f'Best Parameters: {best_params}')

# 输出最优模型
best_model = grid_search.best_estimator_
print('Best Model:', best_model)