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

# 假设 X_train 和 y_train 是你的训练数据
# X_train 是形状为 (1836, 1024) 的输入数据
# y_train 是形状为 (1836, 1) 的目标数据

# 转换为 PyTorch 的 Tensor
X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float()

# 创建 TensorDataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 定义 MLP 模型
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.tansig = nn.Tanh()  # tansig 函数作为隐藏层激活函数
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.output_activation = nn.Identity()  # 恒等函数作为输出层激活函数

    def forward(self, x):
        x = self.fc1(x)
        x = self.tansig(x)
        x = self.fc2(x)
        x = self.output_activation(x)
        return x

# 初始化模型、损失函数和优化器
input_size = X_train.shape[1]
hidden_size = 50
output_size = 1
model = MLP(input_size, hidden_size, output_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 使用 Adam 优化算法

# 训练模型并记录 MSE
num_epochs = 2000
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
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {average_loss}')

# 在测试集上进行预测
# 假设 X_test 是测试数据
X_test_tensor = torch.from_numpy(X_test).float()
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor).numpy()

# 绘制 MSE 变化图
plt.plot(range(1, num_epochs+1), mse_list)
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('MSE During Training')
plt.show()
# rf_model = RandomForestRegressor()
#
# from sklearn.model_selection import GridSearchCV
# from sklearn.ensemble import RandomForestRegressor
# # 定义要搜索的参数网格
# param_grid = {
#     'n_estimators': [50, 100, 200],
#     'max_depth': [None, 10, 20],
#     'min_samples_split': [2, 5, 10],
#     'min_samples_leaf': [1, 2, 4],
#     'max_features': ['auto', 'sqrt', 'log2', None]
# }
#
# # 使用网格搜索进行参数优化
# grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error')
# grid_search.fit(X_train, y_train.ravel())
#
# # 输出最佳参数
# best_params = grid_search.best_params_
# print("Best Parameters:", best_params)
#
# # 使用最佳参数的模型进行预测
# best_rf_model = grid_search.best_estimator_
# y_pred = best_rf_model.predict(X_test)
# 绘制预测值和实际值的散点图
from sklearn.metrics import r2_score

plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='red')  # 对角线
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs Predicted Values')
plt.show()

# 计算 R-squared（决定系数）
r_squared = r2_score(y_test, y_pred)
print(f'R-squared: {r_squared}')
print(y_test)
print(y_pred)