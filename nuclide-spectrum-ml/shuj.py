# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.stats import boxcox
# # 读取 Excel 文件
# excel_file = "origin_data.xlsx"
# df = pd.read_excel(excel_file, header=2, nrows=1)
# X = df.iloc[:, :-5]  # 前1024列为输入数据
# y = df.iloc[:, -5:]  # 最后五列为输出数据
# def boxcox_transform(dataframe):
#     transformed_data = pd.DataFrame()
#     for column in dataframe.columns:
#         if dataframe[column].nunique() > 1 and all(dataframe[column] > 0):
#             transformed_column, _ = boxcox(dataframe[column])
#             transformed_data[column] = transformed_column
#         else:
#             transformed_data[column] = dataframe[column]  # 如果不适合则保持未变换
#     return transformed_data
# X = boxcox_transform(X)
# # 绘制图像
# plt.figure(figsize=(12, 6))  # 设置图像大小
# plt.plot(X.values.flatten())  # 将数据展平并绘制折线图
# plt.xlabel("Column Index")  # x 轴标签
# plt.ylabel("Value")  # y 轴标签
# plt.title("Line Plot of First Row Data")  # 图像标题
# plt.grid(True)  # 添加网格线
# plt.show()  # 显示图像

# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.stats import boxcox
#
# # 读取 Excel 文件
# excel_file = "origin_data.xlsx"
# df = pd.read_excel(excel_file, header=2, nrows=1)
# X_original = df.iloc[:, :-5]  # 前1024列为输入数据
# y = df.iloc[:, -5:]  # 最后五列为输出数据
#
# # 定义 Box-Cox 变换的函数
# def boxcox_transform(dataframe):
#     transformed_data = pd.DataFrame()
#     for column in dataframe.columns:
#         if dataframe[column].nunique() > 1 and all(dataframe[column] > 0):
#             transformed_column, _ = boxcox(dataframe[column])
#             transformed_data[column] = transformed_column
#         else:
#             transformed_data[column] = dataframe[column]  # 如果不适合则保持未变换
#     return transformed_data
#
# # 进行 Box-Cox 变换
# X_transformed = boxcox_transform(X_original)
#
# # 设置图像大小
# plt.figure(figsize=(12, 12))
#
# # 绘制变换前的数据
# plt.subplot(2, 1, 1)  # 第一个子图
# plt.plot(X_original.values.flatten(), label='Original Data')  # 绘制原始数据的折线图
# plt.xlabel("Column Index")
# plt.ylabel("Value")
# plt.title("Line Plot of First Row Data Before Box-Cox Transformation")
# plt.legend()
# plt.grid(True)
#
# # 绘制变换后的数据
# plt.subplot(2, 1, 2)  # 第二个子图
# plt.plot(X_transformed.values.flatten(), label='Transformed Data', color='orange')  # 绘制变换后的数据折线图
# plt.xlabel("Column Index")
# plt.ylabel("Transformed Value")
# plt.title("Line Plot of First Row Data After Box-Cox Transformation")
# plt.legend()
# plt.grid(True)
#
# # 显示图像
# plt.tight_layout()  # 调整子图间距
# plt.show()
# import pandas as pd
# from scipy.stats import boxcox
# from scipy.special import inv_boxcox
#
# # 加载数据
#
# # 定义特征和标签的名称
# feature_names = ['特征' + str(i) for i in range(1024)]
# label_names = ['Ca', 'Mg', 'Si', 'O', 'C']
#
# # 加载数据，假设没有表头，因此设置 header=None，并指定列名
# data = pd.read_excel('origin_data.xlsx', header=None, names=feature_names + label_names)
# # print(data)
# # data.to_excel("have_header.xlsx")
# # 分离特征和标签
# features = data[feature_names]
# labels = data[label_names]
#
# # 应用Box-Cox变换
# transformed_features = pd.DataFrame()
# lambdas = {}  # 存储每个特征的lambda参数
#
# for column in features.columns:
#     # Box-Cox变换要求数据必须为正数
#     # 如果数据可能包含零或负值，需要先进行处理
#     # 例如：features[column] + 1 - features[column].min()
#     transformed, fitted_lambda = boxcox(features[column] + 1 - features[column].min())
#     transformed_features[column] = transformed
#     lambdas[column] = fitted_lambda
#
# # 组合变换后的特征和原始标签
# transformed_data = pd.concat([transformed_features, labels], axis=1)
#
# # 输出到CSV
# # transformed_data.to_csv('transformed_data.csv', index=False)
# transformed_data.to_excel("data_change.xlsx")
# # 查看Box-Cox变换后的数据
# print(transformed_data.head())
#
#
# # 比较变换前后的数据
# # comparison = pd.concat([features.head(), original_features.head()], keys=['Original', 'Transformed'])
# # print(comparison)

# import pandas as pd
# from scipy.stats import boxcox
# from scipy.special import inv_boxcox
# from sklearn.preprocessing import MinMaxScaler
#
# # 加载数据
# feature_names = ['特征' + str(i) for i in range(1024)]
# label_names = ['Ca', 'Mg', 'Si', 'O', 'C']
#
# # 加载数据，假设没有表头，因此设置 header=None，并指定列名
# data = pd.read_excel('origin_data.xlsx', header=None, names=feature_names + label_names)
#
# # 分离特征和标签
# features = data[feature_names]
# labels = data[label_names]
#
# # 应用Box-Cox变换
# transformed_features = pd.DataFrame()
# lambdas = {}  # 存储每个特征的lambda参数
#
# for column in features.columns:
#     # 确保没有全是相同值的列（方差不为零）
#     if features[column].var() != 0:
#         # Box-Cox变换要求数据必须为正数
#         # 如果数据可能包含零或负值，需要先进行处理
#         # 例如：features[column] + 1 - features[column].min()
#         adjusted_feature = features[column] + 1 - features[column].min()
#         transformed, fitted_lambda = boxcox(adjusted_feature)
#         transformed_features[column] = transformed
#         lambdas[column] = fitted_lambda
#     else:
#         # 对于方差为零的列，直接复制
#         transformed_features[column] = features[column]
# scaler_X = MinMaxScaler()
# transformed_features =scaler_X.fit_transform(transformed_features)
#
# # 组合变换后的特征和原始标签
# transformed_data = pd.concat([transformed_features, labels], axis=1)
#
# # 输出到Excel
# transformed_data.to_excel("data_change_2.xlsx", index=False)
#
# # 查看Box-Cox变换后的数据
# print(transformed_data.head())
import pandas as pd
from scipy.stats import boxcox
from scipy.special import inv_boxcox
from sklearn.preprocessing import MinMaxScaler

# 加载数据
feature_names = ['特征' + str(i) for i in range(1024)]
label_names = ['Ca', 'Mg', 'Si', 'O', 'C']

# 加载数据，假设没有表头，因此设置 header=None，并指定列名
data = pd.read_excel('origin_data.xlsx', header=None, names=feature_names + label_names)

# 分离特征和标签
features = data[feature_names]
labels = data[label_names]

# 应用Box-Cox变换
transformed_features = pd.DataFrame()
lambdas = {}  # 存储每个特征的lambda参数

for column in features.columns:
    # 确保没有全是相同值的列（方差不为零）
    if features[column].var() != 0:
        # Box-Cox变换要求数据必须为正数
        # 如果数据可能包含零或负值，需要先进行处理
        # 例如：features[column] + 1 - features[column].min()
        adjusted_feature = features[column] + 1 - features[column].min()
        transformed, fitted_lambda = boxcox(adjusted_feature)
        transformed_features[column] = transformed
        lambdas[column] = fitted_lambda
    else:
        # 对于方差为零的列，直接复制
        transformed_features[column] = features[column]

# 应用MinMaxScaler
scaler_X = MinMaxScaler()
transformed_features = pd.DataFrame(scaler_X.fit_transform(transformed_features), columns=transformed_features.columns)

# 组合变换后的特征和原始标签
transformed_data = pd.concat([transformed_features, labels], axis=1)

# 输出到Excel
# transformed_data.to_excel("data_change_2.xlsx", index=False)

# 查看Box-Cox变换后的数据
# print(transformed_data.head())