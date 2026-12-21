
import os
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import boxcox

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from skopt import gp_minimize
from skopt.space import Real, Categorical, Integer
from skopt.utils import use_named_args
from skopt.plots import plot_convergence, plot_objective
import matplotlib.pyplot as plt
os.environ['OMP_NUM_THREADS'] = '12'  # 限制为2个线程
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import StandardScaler
# 读取 Excel 文件，假设文件名为 'your_data.xlsx'
file_path = 'origin_data.xlsx'
# file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 使用 StandardScaler 进行数据归一化
scaler_X =MinMaxScaler()
scaler_y = MinMaxScaler()

X_train = scaler_X.fit_transform(X_train.values)
y_train = scaler_y.fit_transform(y_train.values)

X_test = scaler_X.transform(X_test.values)
y_test = scaler_y.transform(y_test.values)
import time
from skopt.plots import plot_evaluations
# 定义贝叶斯优化的空间
# 定义贝叶斯优化的空间
# 定义贝叶斯优化的空间
space = [
    Real(1e-3, 100, "log-uniform", name='C'),
    Real(1e-4, 1e-1, "log-uniform", name='gamma'),
    Real(1e-6, 1, "log-uniform", name='epsilon'),
    Categorical(['linear', 'poly', 'rbf', 'sigmoid'], name='kernel'),
    Integer(1, 5, name='degree')
]

@use_named_args(space)
def objective(**params):
    if params['kernel'] != 'poly':
        params.pop('degree')
    svr_model = SVR(**params)
    multioutput_model = MultiOutputRegressor(svr_model)
    start_time = time.time()
    multioutput_model.fit(X_train, y_train)
    y_pred = multioutput_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    end_time = time.time()
    print(f"Params: {params}, MSE: {mse:.4f}, Time taken: {end_time - start_time:.2f} seconds")
    return mse

# 进行贝叶斯优化
res_gp = gp_minimize(objective, space, n_calls=50, random_state=0, verbose=True)

print("Best parameters:", res_gp.x)
print("Best Mean Squared Error: {:.4f}".format(res_gp.fun))

_ = plot_objective(res_gp, dimensions=['C', 'gamma', 'epsilon', 'kernel', 'degree'])
plt.show()