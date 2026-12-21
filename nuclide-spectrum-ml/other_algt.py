import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from autosklearn.regression import AutoSklearnRegressor
from sklearn.preprocessing import StandardScaler

# 假设 X 和 y 是你的输入和输出数据
# X 的形状为 (1836, 1024)，y 的形状为 (1836, 5)
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
# 划分训练集和测试集，假设测试集占比为20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 划分训练集和测试集
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 使用 StandardScaler 进行数据归一化
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
y_train_scaled = scaler_y.fit_transform(y_train)

# 初始化 Auto-sklearn 回归器
automl_regressor = AutoSklearnRegressor(
    time_left_for_this_task=3600,  # 限制总训练时间（秒）
    per_run_time_limit=300,  # 限制每个模型的训练时间（秒）
    ensemble_size=1,  # 设为1以禁用模型集成
    n_jobs=-1  # 使用所有可用的 CPU 核心
)

# 拟合 Auto-sklearn 回归器
automl_regressor.fit(X_train_scaled, y_train_scaled)

# 在测试集上进行预测
y_pred_scaled = automl_regressor.predict(X_test)

# 将预测结果逆归一化
y_pred = scaler_y.inverse_transform(y_pred_scaled)

# 计算均方根误差（RMSE）
rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f'Root Mean Squared Error (RMSE): {rmse}')