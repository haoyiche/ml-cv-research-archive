import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import StandardScaler
from skopt import BayesSearchCV
from sklearn.svm import SVC
# 读取 Excel 文件，假设文件名为 'your_data.xlsx'
# file_path = 'origin_data.xlsx'
file_path = 'add_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 划分训练集和测试集，假设测试集占比为20%
scaler_X = StandardScaler()
scaler_y = StandardScaler()



X_train = scaler_X.fit_transform(X_train.values)
y_train = scaler_y.fit_transform(y_train.values)

X_test = scaler_X.transform(X_test.values)
y_test = scaler_y.transform(y_test.values)






svr_model = SVR()

# 使用 MultiOutputRegressor 包装 SVR 模型
multioutput_model = MultiOutputRegressor(svr_model)

param_space = {
    'estimator__C': (1e-6, 1e+6, 'log-uniform'),  # 正则化参数
    'estimator__gamma': (1e-6, 1e+1, 'log-uniform'),  # RBF 核参数
    'estimator__kernel': ['linear', 'rbf', 'poly'],  # 核函数选择
    'estimator__degree': (1, 5),  # 多项式核的次数
    'estimator__epsilon': (0.01, 0.1, 'uniform'),  # epsilon 参数
}

# 使用贝叶斯搜索进行超参数优化
opt = BayesSearchCV(multioutput_model, param_space, n_iter=20, cv=3, n_jobs=-1)  # 减少搜索迭代次数和交叉验证折数

# 记录每次迭代的结果
results = []

# 进行贝叶斯搜索
for i in range(50):  # 减少迭代次数
    opt.fit(X_train[:500], y_train[:500])  # 使用数据的子集进行训练
    best_params = opt.best_params_
    best_score = opt.best_score_
    results.append((i + 1, best_params, best_score))
    print(f"Iteration {i + 1}/50 - Best Params: {best_params} - Best Score: {best_score}")

# 输出整个优化过程中的最优超参数
best_params_overall = results[np.argmax([score for _, _, score in results])][1]
print("整个优化过程中的最优参数:", best_params_overall)

# 在测试集上评估最终模型性能
final_score = opt.score(X_test, y_test)
print("测试集得分:", final_score)

# 提取结果信息
iterations, _, scores = zip(*results)

# 绘制优化过程曲线
plt.figure(figsize=(10, 6))
plt.plot(iterations, scores, marker='o', linestyle='-', color='b')
plt.title('Bayesian Optimization Process')
plt.xlabel('Iteration')
plt.ylabel('Score')
plt.grid(True)
plt.show()