import pandas as pd
import scipy.io

# 从.mat文件中加载数据
mat_data = scipy.io.loadmat('dataset_CaCO3.mat')
# print(mat_data)

# 获取MAT文件中的所有变量名
variable_names = [var for var in mat_data.keys() if not var.startswith('__')]
# print(type(mat_data['spectrum_data']))
# print(mat_data['spectrum_data'].T.shape)
in_put_data = mat_data['spectrum_data'].T
label_data = mat_data['content_Ca']
# 输出所有变量名
print("所有变量名：", variable_names)
df = pd.DataFrame()
for i in range(0,len(variable_names)):
    print(variable_names[i],":")
    print(mat_data[variable_names[i]].shape)
    print('\n')

# 遍历MAT文件中的所有变量名
# for var_name in mat_data.keys():
#     if not var_name.startswith('__'):
#         将变量名作为列名，将变量值作为列值
        # df[var_name] = mat_data[var_name].ravel()


# 保存为CSV文件
# df.to_csv('data.csv', index=False)

# print(f"数据已保存到 CSV 文件：path/to/your/output/file.csv")
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
# 生成虚拟数据
scaler = MinMaxScaler()

# 对输入数据进行 Min-Max 归一化

X = in_put_data
y = label_data
X = scaler.fit_transform(X)
# 将数据集分割成训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

# 假设 X_train 和 y_train 是你的训练数据
# X_train 是形状为 (1836, 1024) 的输入数据
# y_train 是形状为 (1836, 1) 的目标数据

# 数据划分为训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

# 转换为 PyTorch 的 Tensor
X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float()
X_val_tensor = torch.from_numpy(X_val).float()
y_val_tensor = torch.from_numpy(y_val).float()

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

# 定义 MLP 模型
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.tansig = nn.Tanh()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.output_activation = nn.Identity()

    def forward(self, x):
        x = self.fc1(x)
        x = self.tansig(x)
        x = self.fc2(x)
        x = self.output_activation(x)
        return x

# 定义函数，用于训练模型并返回在验证集上的损失
def train_and_evaluate(hidden_size):
    model = MLP(input_size=X_train.shape[1], hidden_size=hidden_size, output_size=1)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    num_epochs = 1000
    mse_list = []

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
        mse_list.append(average_loss)

    # 在验证集上计算损失
    model.eval()
    with torch.no_grad():
        val_inputs, val_labels = next(iter(val_loader))
        val_outputs = model(val_inputs)
        val_loss = criterion(val_outputs, val_labels)

    return mse_list, val_loss.item()

# 寻找最优的隐藏层神经元数量
hidden_sizes = [10, 20, 30, 40, 50]
val_losses = []

for hidden_size in hidden_sizes:
    mse_list, val_loss = train_and_evaluate(hidden_size)
    val_losses.append(val_loss)

# 可视化结果
plt.plot(hidden_sizes, val_losses, marker='o')
plt.xlabel('Hidden Size')
plt.ylabel('Validation Loss')
plt.title('Validation Loss vs Hidden Size')
plt.show()
