import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from scipy.stats import boxcox
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 设定字体和解决负号显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据加载
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)

# 分割输入和输出数据
X = df.iloc[:, :-5]
y = df.iloc[:, -5:]
print("Input shape:", X.shape)

# Box-Cox变换
def boxcox_transform(dataframe):
    transformed_data = pd.DataFrame()
    for column in dataframe.columns:
        if dataframe[column].nunique() > 1 and all(dataframe[column] > 0):
            transformed_column, _ = boxcox(dataframe[column])
            transformed_data[column] = transformed_column
        else:
            transformed_data[column] = dataframe[column]
    return transformed_data

X = boxcox_transform(X)

# 递减相减变换

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training set shape:", X_train.shape)
y_true = y_test.values
# 数据归一化
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

# 转换为PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# DataLoader
batch_size = 32  # 根据最优参数调整
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义模型
class MLPRegressionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPRegressionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()  # 使用ReLU激活函数
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 模型初始化
hidden_dim = 256  # 根据最优参数调整
output_dim = 5
model = MLPRegressionModel(input_dim=X_train.shape[1], hidden_dim=hidden_dim, output_dim=output_dim)
optimizer = optim.Adam(model.parameters(), lr=0.0023)  # 使用Adam优化器和最优学习率
criterion = nn.MSELoss()

# 模型训练
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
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
    if epoch % 100 == 0:  # 每100个周期输出一次训练损失
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")

# 测试集预测
model.eval()
with torch.no_grad():
    X_test_tensor = X_test_tensor.to(device)
    y_pred = model(X_test_tensor).to('cpu')
    y_pred = scaler_y.inverse_transform(y_pred.numpy())

# 性能评估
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
# plt.show()

# 计算整体的 RMSE 和 MAE
rmse = mean_squared_error(y_true, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')

mae_col = mean_absolute_error(y_true, y_pred)
print(f'平均绝对误差（MAE） : {mae_col}')
# # 定义模型
from sklearn.base import BaseEstimator, RegressorMixin

class PyTorchSklearnWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, model, optimizer, criterion, device, epochs=10, batch_size=32):
        self.model = model
        self.model.to(device)  # 确保模型在正确的设备上
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device  # 保存设备信息
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        self.model.train()
        dataset = TensorDataset(torch.FloatTensor(X).to(self.device),
                                torch.FloatTensor(y).to(self.device))  # 确保数据也在相同的设备上
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            for inputs, targets in loader:
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            inputs = torch.FloatTensor(X).to(self.device)  # 确保预测时数据在正确的设备上
            outputs = self.model(inputs)
            return outputs.cpu().numpy()  # 将结果移回CPU（如果需要）

# 实例化并训练包装器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_wrapper = PyTorchSklearnWrapper(
    model=model,
    optimizer=optimizer,
    criterion=criterion,
    device=device,  # 这里传入设备
    epochs=100,
    batch_size=32
)
model_wrapper.fit(X_train, y_train)
from sklearn.inspection import permutation_importance

result_importance = permutation_importance(model_wrapper, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)

importances = result_importance.importances_mean
std = result_importance.importances_std
# features = ['Feature %d' % i for i in range(X.shape[1])]

# fig, ax = plt.subplots()
# ax.barh(features, importances, xerr=std)
# ax.set_xlabel('Mean accuracy decrease')
# ax.set_title('Permutation Feature Importance')
# plt.show()
# importance_df = pd.DataFrame({
#     'Feature': features,
#     'Importance': importances,
#     'STD': std
# })
# importance_df.sort_values(by='Importance', ascending=False, inplace=True)
# importance_df.to_excel('MLP_feature_importance.xlsx', index=False)
# import matplotlib.pyplot as plt
import numpy as np

# 假设'importances'和'std'是您从排列特征重要性计算中得到的数组
# 'features'应该是一个列表，包含所有特征的名称
# features = ['Feature {}'.format(i + 1) for i in range(len(importances))]  # 根据实际特征数量调整
# importance_df = pd.DataFrame({
#     'Feature': features,
#     'Importance': importances,
#     'STD': std
# })
# importance_df.to_excel('MLP_feature_importance.xlsx', index=False)
# fig, ax = plt.subplots(figsize=(15, 10))  # 根据特征数量可能需要调整尺寸以更好地适应所有标签
#
#
# # 创建横向条形图
# ax.barh(importances,features,  xerr=std, align='center', color='blue',height=0.01)
# ax.set_xlabel('Mean Decrease in Accuracy')
# ax.set_title('Permutation Feature Importance')
# plt.tight_layout()
# plt.show()
# 假设 `importances` 和 `std` 是从某个排列特征重要性计算中得到的数组
# 特征数量
n_features = len(importances)
features = ['Feature {}'.format(i + 1) for i in range(n_features)]

# 将特征重要性数据保存到 DataFrame
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances,
    'STD': std
})
# 输出到 Excel
importance_df.to_excel('MLP_feature_importance.xlsx', index=False)

# 创建图形和轴
plt.figure(figsize=(15, 5))  # 根据特征数量可能需要调整尺寸以更好地适应所有标签
# 创建柱形图
plt.bar(range(len(features)), importances, color='blue',width=0.5)
# plt.xticks(rotation=90)  # 特征名称旋转90度以便阅读
plt.xlabel('Features')
plt.ylabel('Mean Decrease in Accuracy')
plt.title('Permutation Feature Importance')
plt.grid(True)  # 添加网格线
# plt.tight_layout()  # 调整布局以适应窗口
plt.tight_layout()
plt.show()