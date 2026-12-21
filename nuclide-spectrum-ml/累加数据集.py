import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 读取 Excel 文件，假设文件名为 'your_data.xlsx'
file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
# 划分训练集和测试集，假设测试集占比为20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 可以在这里进行进一步的数据处理或建模操作
print(X_train.shape)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# 将数据转换为 PyTorch Tensor
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32)

# 使用 StandardScaler 进行数据归一化
scaler_X = StandardScaler()
scaler_y = StandardScaler()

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

# 定义 MLP 模型
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.Sigmoid()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 初始化模型、损失函数和优化器
input_size = X_train.shape[1]
hidden_size = 64
output_size = y_train.shape[1]

model = MLP(input_size, hidden_size, output_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
num_epochs = 1000
for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {average_loss}')

# 在测试集上进行预测
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor)

# 将预测结果逆归一化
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

for i, element in enumerate(element_labels):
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

    # 绘制每列的预测值与实际值的线性拟合结果
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true_col, y_pred_col, alpha=0.5)
    plt.plot([y_true_col.min(), y_true_col.max()], [y_true_col.min(), y_true_col.max()], 'k--', lw=2)
    plt.title(f'{element} - 实际 vs 预测')
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.show()

result = np.hstack((y_true,y_pred))
data_out = pd.DataFrame(result)
data_out.to_excel('out_data.xlsx')