import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 读取 Excel 文件，假设文件名为 'origin_data.xlsx'
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)
df = df.loc[:, (df != 0).any(axis=0)]
# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
print(X.shape)
def decreasing_subtraction(dataframe):
    # 从第二列开始，依次进行递减相减操作
    for col in range(2, len(dataframe.columns)):
        # 计算当前列和下一列的差值，并更新当前列
        dataframe.iloc[:, col-1] = dataframe.iloc[:, col-1] - dataframe.iloc[:, col]

    # 删除最后一列
    dataframe = dataframe.iloc[:, :-1]

    return dataframe
X = decreasing_subtraction(X)
print(X)
print(X.shape)
X = np.expand_dims(X, axis=-1)
print(X.shape)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 将 X_train 从三维转换为二维
X_train_2d = X_train.reshape(X_train.shape[0], -1)

# 使用 StandardScaler 进行标准化
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train_2d)

# 将标准化后的数据重新转换为三维
X_train_tensor = torch.tensor(X_train_scaled.reshape(X_train.shape), dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_test_tensor = torch.tensor(scaler_X.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape), dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32)

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        h0 = torch.randn(1, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.rnn(x, h0)
        out = self.relu(out)
        out = self.fc(out[:, -1, :])
        return out

# 创建模型实例、定义损失函数和优化器
input_size = 1# 使用 X_train 的最后一个维度作为输入大小
hidden_size = 64
output_size = 5

model = SimpleRNN(input_size, hidden_size, output_size)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 将模型和数据移动到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
X_train_tensor, y_train_tensor = X_train_tensor.to(device), y_train_tensor.to(device)
X_test_tensor, y_test_tensor = X_test_tensor.to(device), y_test_tensor.to(device)

# 训练模型
num_epochs = 20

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
    y_pred = model(X_test_tensor)

# 将预测结果逆归一化
y_pred = y_pred.cpu().numpy()
print(y_pred)
y_true = y_test.values

# 计算均方根误差（RMSE）
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
rmse = mean_squared_error(y_true, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')

# 计算 R2 score、MSE、MAE 和 MRE（按列）
element_labels = ['Ca', 'Mg', 'Si', 'O', 'C']

for i, element in enumerate(element_labels):
    y_true_col = y_true[:, i]
    y_pred_col = y_pred[:, i]

    r2_col = r2_score(y_true_col, y_pred_col)
    print(f'R2 评分 ({element}): {r2_col}')

    mse_col = mean_squared_error(y_true_col, y_pred_col)
    print(f'均方误差（MSE） ({element}): {mse_col}')

    rmse = mean_squared_error(y_true_col, y_pred_col, squared=False)
    print(f'Root Mean Squared Error (RMSE): {rmse}')

    mae_col = mean_absolute_error(y_true_col, y_pred_col)
    print(f'平均绝对误差（MAE） ({element}): {mae_col}')

    mre_col = np.mean(np.abs((y_true_col - y_pred_col) / np.maximum(np.abs(y_true_col), 1e-8))) * 100
    print(f'平均相对误差（MRE） ({element}): {mre_col:.2f}%')

    plt.figure(figsize=(8, 6))
    plt.scatter(y_true_col, y_pred_col, alpha=0.5)
    plt.plot([y_true_col.min(), y_true_col.max()], [y_true_col.min(), y_true_col.max()], 'k--', lw=2)
    plt.title(f'{element} - 实际 vs 预测')
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.show()
