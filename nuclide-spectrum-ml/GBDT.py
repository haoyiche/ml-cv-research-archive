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
import shap
from scipy.stats import boxcox
from sklearn.preprocessing import MinMaxScaler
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

# # 创建多输出 GBDT 模型
# gbdt_model = GradientBoostingRegressor(learning_rate = 0.07857908543264952,max_depth=3,min_samples_leaf=5,min_samples_split=10,n_estimators=132)

# 使用 MultiOutputRegressor 包装 GBDT 模型
# multioutput_model = MultiOutputRegressor(gbdt_model)
# 定义 XGBoost 回归模型
xgb_model = XGBRegressor(colsample_bytree=0.6286774091837466,learning_rate=0.14173016436496302,max_depth= 3,objective='reg:squarederror',n_estimators = 500,subsample = 0.917750741673352)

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
plt.show()

from sklearn.inspection import permutation_importance
# 计算排列特征重要性
perm_importance = permutation_importance(multioutput_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

# 获取特征重要性数据
importances = perm_importance.importances_mean
std_devs = perm_importance.importances_std
features = ['Feature {}'.format(i + 1) for i in range(X.shape[1])]
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances,
    'STD': std_devs
})
importance_df.to_excel('XGBoost_Feature_Importance.xlsx', index=False)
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