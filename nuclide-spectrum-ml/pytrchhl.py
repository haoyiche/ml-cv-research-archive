# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# import seaborn as sns
# # 读取 Excel 文件，假设文件名为 'data.xlsx'
# file_path = 'origin_data.xlsx'
# df = pd.read_excel(file_path, header=None)  # 假设没有表头
# # 分割输入和输出数据
# X = df.iloc[:, :-5]  # 前1024列为输入数据
# y = df.iloc[:, -5:]  # 最后五列为输出数据
#
# # 数据集概览
# print(f'数据集维度: {X.shape}')
# print(f'数据集前五行预览:\n{X.head()}')
# print(f'数据集后五行预览:\n{X.tail()}')
# print(f'数据集各列数据类型:\n{X.dtypes}')
#
# # 缺失值检查
# print(f'缺失值统计:\n{X.isnull().sum()}')
# from scipy import stats
#
# # 函数用于识别并可视化异常值
# # 函数用于识别并可视化每个特征的异常值
# # 单变量分析：描述性统计和可视化
# # 函数用于分析数据分布，检查是否适合Z-score标准化
# # 函数用于汇总分析数据集的正态性
# # def summarize_normality(dataframe):
# #     # 创建一个空的DataFrame来保存每列的正态性测试结果
# #     normality_summary = pd.DataFrame(columns=['Column', 'Shapiro_Statistic', 'P_Value', 'Is_Normal'])
# #
# #     for column in dataframe.columns:
# #         # 进行Shapiro-Wilk检验来测试正态性
# #         shapiro_test = stats.shapiro(dataframe[column])
# #         # 判断是否正态分布
# #         is_normal = 'Yes' if shapiro_test.pvalue > 0.05 else 'No'
# #         # 将结果添加到汇总DataFrame
# #         normality_summary = normality_summary.append({
# #             'Column': column,
# #             'Shapiro_Statistic': shapiro_test.statistic,
# #             'P_Value': shapiro_test.pvalue,
# #             'Is_Normal': is_normal
# #         }, ignore_index=True)
# #
# #     return normality_summary
# #
# # # 获取正态性汇总数据
# # normality_data = summarize_normality(X)
# # print(normality_data)
# #
# # # 可视化汇总结果
# # plt.figure(figsize=(10, 6))
# # sns.barplot(x='P_Value', y='Column', hue='Is_Normal', data=normality_data)
# # plt.title('P-Values of Shapiro-Wilk Test by Column')
# # plt.xlabel('P-Value')
# # plt.ylabel('Columns')
# # plt.axvline(x=0.05, color='red', linestyle='--')  # 添加p=0.05的参考线
# # plt.show()
# from scipy.stats import boxcox
# data = X
# # unique_value_counts = data.nunique()
# #
# #
# # # 打印唯一值数量小于等于1的列名
# # constant_columns = unique_value_counts[unique_value_counts <= 1].index.tolist()
# # print("常数列:", constant_columns)
# # 检查每列数据的唯一值数量
# # 检查每列数据的唯一值数量
# unique_value_counts = data.nunique()
#
# # 获取常数列的列名
# constant_columns = unique_value_counts[unique_value_counts <= 1].index.tolist()
#
# # 删除常数列
# data_without_constants = data.drop(columns=constant_columns)
#
# # 打印删除常数列后的数据概况
# print(f"删除常数列后的数据维度: {data_without_constants.shape}")
# print(f"删除常数列后的数据集前五行预览:\n{data_without_constants.head()}")
# # 检查数据中是否存在重复的列
# duplicated_columns = data_without_constants[data_without_constants.duplicated()]
# # 打印数据的统计摘要
# print(data_without_constants.describe())
# if duplicated_columns.empty:
#     print("数据中不存在重复的列。")
# else:
#     print("数据中存在重复的列。")
#     print("重复的列：")
#     print(duplicated_columns)
# # 绘制第一个特征列的直方图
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
# transformed_data = boxcox_transform(data_without_constants)
# data = transformed_data
# print(transformed_data.head())
#
#
#
# # 打印转换后的数据
# print(transformed_data)
# def is_zscore_normalizable(dataframe):
#     # 获取数据列数
#     num_columns = dataframe.shape[1]
#
#     # 创建一个空列表，用于存储每列是否适合Z-score标准化的结果
#     zscore_normalizability = []
#
#     # 对每一列数据进行检查
#     for column in dataframe.columns:
#         # 获取列数据
#         column_data = dataframe[column]
#
#         # 进行Shapiro-Wilk检验来测试数据的正态性
#         shapiro_test = stats.shapiro(column_data)
#
#         # 计算列数据的偏度和峰度
#         skewness = column_data.skew()
#         kurtosis = column_data.kurtosis()
#
#         # 判断数据是否适合使用Z-score标准化
#         if shapiro_test.pvalue > 0.05 and abs(skewness) < 1 and abs(kurtosis) < 1.5:
#             zscore_normalizability.append(True)
#         else:
#             zscore_normalizability.append(False)
#
#     # 返回每列数据是否适合Z-score标准化的结果
#     return zscore_normalizability
#
#
#
# # 检查数据是否适合使用Z-score标准化
# zscore_normalizability = is_zscore_normalizable(data)
# if all(zscore_normalizability):
#     print("数据适合使用Z-score标准化")
# else:
#     print("数据不适合使用Z-score标准化")
#
#
# def is_minmax_normalizable(dataframe):
#     # 获取数据列数
#     num_columns = dataframe.shape[1]
#
#     # 创建一个空列表，用于存储每列是否适合Min-Max标准化的结果
#     minmax_normalizability = []
#
#     # 对每一列数据进行检查
#     for column in dataframe.columns:
#         # 获取列数据
#         column_data = dataframe[column]
#
#         # 计算列数据的最小值和最大值
#         min_value = column_data.min()
#         max_value = column_data.max()
#
#         # 判断数据范围是否适合使用Min-Max标准化
#         if max_value != min_value:
#             minmax_normalizability.append(True)
#         else:
#             minmax_normalizability.append(False)
#
#     # 返回每列数据是否适合Min-Max标准化的结果
#     return minmax_normalizability
#
#
#
#
# # 检查数据是否适合使用Min-Max标准化
# minmax_normalizability = is_minmax_normalizable(data)
# if all(minmax_normalizability):
#     print("数据适合使用Min-Max标准化")
# else:
#     print("数据不适合使用Min-Max标准化")
#
# import numpy as np
# import pandas as pd
#
#
# def is_robust_normalizable(dataframe):
#     # 获取数据列数
#     num_columns = dataframe.shape[1]
#
#     # 创建一个空列表，用于存储每列是否适合Robust标准化的结果
#     robust_normalizability = []
#
#     # 对每一列数据进行检查
#     for column in dataframe.columns:
#         # 获取列数据
#         column_data = dataframe[column]
#
#         # 计算列数据的四分位距
#         Q1 = column_data.quantile(0.25)
#         Q3 = column_data.quantile(0.75)
#         IQR = Q3 - Q1
#
#         # 计算离群值的数量
#         outlier_count = ((column_data < (Q1 - 1.5 * IQR)) | (column_data > (Q3 + 1.5 * IQR))).sum()
#
#         # 判断数据是否适合使用Robust标准化
#         if outlier_count < len(column_data) * 0.05:  # 如果离群值数量小于总样本数量的5%，则认为适合使用Robust标准化
#             robust_normalizability.append(True)
#         else:
#             robust_normalizability.append(False)
#
#     # 返回每列数据是否适合Robust标准化的结果
#     return robust_normalizability
#
#
#
# # 检查数据是否适合使用Robust标准化
# robust_normalizability = is_robust_normalizable(data)
# if all(robust_normalizability):
#     print("数据适合使用Robust标准化")
# else:
#     print("数据不适合使用Robust标准化")


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import boxcox, shapiro
from scipy import stats

# 假设 data 是你的原始数据集 DataFrame
data = pd.read_excel('origin_data.xlsx', header=None)

# 对数据进行预处理，确保没有零或负值（适用于Box-Cox）
data += 0.01  # 确保所有值都大于零

# 应用 Box-Cox 变换
data_transformed = pd.DataFrame()
for column in data.columns:
    if data[column].nunique() > 1 and all(data[column] > 0):  # 只变换非常数且正的列
        data_transformed[column], _ = boxcox(data[column])
    else:
        data_transformed[column] = data[column]

# 定义检查标准化适用性的函数
def check_normalization_suitability(data, title):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title)

    # Shapiro-Wilk Test for Normality
    p_values = data.apply(lambda x: shapiro(x).pvalue)
    axes[0].hist(p_values, bins=10, color='skyblue')
    axes[0].set_title('Shapiro-Wilk Test P-values')
    axes[0].set_xlabel('P-value')
    axes[0].set_ylabel('Frequency')

    # Skewness
    skewness = data.skew()
    axes[1].hist(skewness, bins=10, color='lightgreen')
    axes[1].set_title('Skewness')
    axes[1].set_xlabel('Skewness Value')
    axes[1].set_ylabel('Frequency')

    # Kurtosis
    kurtosis = data.kurtosis()
    axes[2].hist(kurtosis, bins=10, color='salmon')
    axes[2].set_title('Kurtosis')
    axes[2].set_xlabel('Kurtosis Value')
    axes[2].set_ylabel('Frequency')

    plt.show()

# 绘制原始数据的分布情况
check_normalization_suitability(data, 'Original Data Normalization Suitability')

# 绘制变换后数据的分布情况
check_normalization_suitability(data_transformed, 'Transformed Data Normalization Suitability')
