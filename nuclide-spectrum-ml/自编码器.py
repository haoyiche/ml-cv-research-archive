import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 读取 Excel 文件
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 输入数据
y = df.iloc[:, -5:]  # 输出数据

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 数据标准化
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)
X = scaler_X.fit_transform(X)
# 转换为 PyTorch 张量
X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

X = torch.tensor(X,dtype=torch.float32).to(device)
# # 定义稀疏自编码器网络
# 定义稀疏自编码器网络
class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim):
        super(SparseAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, encoding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

#
# # 准备数据和超参数
# input_dim = X_train.shape[1]
# encoding_dim = 50
# num_epochs = 5000
# learning_rate = 0.001
# sparsity_target = 0.05  # 目标稀疏度
# sparsity_weight = 0.1  # 稀疏权重
#
# # 创建稀疏自编码器实例，并移动到GPU上
# autoencoder = SparseAutoencoder(input_dim, encoding_dim).to(device)
# criterion = nn.MSELoss()
# optimizer = optim.Adam(autoencoder.parameters(), lr=learning_rate)
#
# best_loss = float('inf')
# early_stop_patience =500
# early_stop_counter = 0
#
# # 训练模型
# for epoch in range(num_epochs):
#     optimizer.zero_grad()
#     encoded, decoded = autoencoder(X_train)
#     reconstruction_loss = criterion(decoded, X_train)
#     sparsity_loss = torch.mean(torch.abs(encoded - sparsity_target))
#     loss = reconstruction_loss + sparsity_weight * sparsity_loss
#     loss.backward()
#     optimizer.step()
#
#     # Early stopping
#     if reconstruction_loss < best_loss:
#         best_loss = reconstruction_loss
#         early_stop_counter = 0
#     else:
#         early_stop_counter += 1
#
#     if early_stop_counter >= early_stop_patience:
#         print("提前停止在第", epoch, "个epoch")
#         break
#
#     if (epoch + 1) % 10 == 0:
#         print(f'Epoch [{epoch + 1}/{num_epochs}], 重构损失: {reconstruction_loss.item():.4f}, 稀疏损失: {sparsity_loss.item():.4f}')
#
# def output_variance(x, decoded_x):
#     return torch.mean(torch.var(x - decoded_x, dim=0))
# # 使用自编码器进行重构
# with torch.no_grad():
#     _, decoded_data = autoencoder(X_test)
#     reconstruction_error = criterion(decoded_data, X_test)
#     output_var_test = output_variance(X_test, decoded_data)
#     print("Reconstruction error on test data:", reconstruction_error.item())
#     print("Output variance on test data:", output_var_test.item())# 计算重构数据与原始数据之间的均方误差
#     mse = torch.mean((decoded_data - X_test)**2)
#
#     # 计算原始数据的方差
#     variance = torch.var(X_test)
#
#     # 计算相似程度百分比
#     similarity_percentage = 100 * (1 - mse / variance)
#
#     print("Similarity percentage with original data:", similarity_percentage.item())
#
#
#
#
#
# # 保存模型
# torch.save({
#     'model_state_dict': autoencoder.state_dict(),
#     'input_dim': input_dim,
#     'encoding_dim': encoding_dim,
#     'optimizer_state_dict': optimizer.state_dict(),
#     'num_epochs': num_epochs,
#     'learning_rate': learning_rate,
#     'sparsity_target': sparsity_target,
#     'sparsity_weight': sparsity_weight
# }, 'sparse_autoencoder.pth')
#
# print("模型保存成功！")

# 加载模型
checkpoint = torch.load('sparse_autoencoder.pth')
loaded_autoencoder = SparseAutoencoder(checkpoint['input_dim'], checkpoint['encoding_dim'])
loaded_autoencoder.load_state_dict(checkpoint['model_state_dict'])
loaded_autoencoder.eval()
loaded_optimizer = optim.Adam(loaded_autoencoder.parameters(), lr=checkpoint['learning_rate'])
loaded_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
with torch.no_grad():
    encoded_new, decoded_new = loaded_autoencoder(X)

print(encoded_new.shape)


print("模型加载成功！")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor

file_path = 'origin_data.xlsx'
# file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = encoded_new
X = pd.DataFrame(X)
y = df.iloc[:, -5:]  # 最后五列为输出数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 划分训练集和测试集，假设测试集占比为20%
scaler_X = StandardScaler()
scaler_y = StandardScaler()



X_train = scaler_X.fit_transform(X_train.values)
y_train = scaler_y.fit_transform(y_train.values)

X_test = scaler_X.transform(X_test.values)
y_test = scaler_y.transform(y_test.values)


# # 创建多输出 GBDT 模型
gbdt_model = GradientBoostingRegressor(learning_rate = 0.07857908543264952,max_depth=3,min_samples_leaf=5,min_samples_split=10,n_estimators=132)

# 使用 MultiOutputRegressor 包装 GBDT 模型
# multioutput_model = MultiOutputRegressor(gbdt_model)
# 定义 XGBoost 回归模型
xgb_model = XGBRegressor(colsample_bytree=0.5,learning_rate=0.0462,max_depth=6,min_child_weight=10,n_estimators = 200,subsample = 0.684)

# 使用 MultiOutputRegressor 包装 XGBoost 模型
multioutput_model = MultiOutputRegressor(xgb_model)
# 训练模型
multioutput_model.fit(X_train, y_train)

# 在测试集上进行预测
y_pred = multioutput_model.predict(X_test)

# 评估模型性能
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error (MSE): {mse}')
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
y_pred = scaler_y.inverse_transform(y_pred)
y_true = scaler_y.inverse_transform(y_test)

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
import os
output_folder = "shap_plots"
os.makedirs(output_folder, exist_ok=True)

