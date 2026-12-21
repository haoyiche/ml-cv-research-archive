# import torch
# import torch.nn as nn
# from torchviz import make_dot
# import numpy as np
# import pandas as pd
# from scipy.stats import boxcox
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import MinMaxScaler
#
# # 读取数据
# file_path = 'origin_data.xlsx'
# df = pd.read_excel(file_path, header=None)  # 假设没有表头
#
# # 数据处理部分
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
# def decreasing_subtraction(dataframe):
#     for col in range(2, len(dataframe.columns)):
#         dataframe.iloc[:, col-1] = dataframe.iloc[:, col-1] - dataframe.iloc[:, col]
#     dataframe = dataframe.iloc[:, :-1]
#     return dataframe
#
# # 应用转换
# X = df.iloc[:, :-5]  # 假设前1024列为输入数据
# X = boxcox_transform(X)
# X = decreasing_subtraction(X)
#
# # 确定输入维度
# input_dim = X.shape[1]
# class MLPRegressionModel(nn.Module):
#     def __init__(self, input_dim, hidden_dim, output_dim):
#         super(MLPRegressionModel, self).__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(hidden_dim, output_dim)
#
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.relu(x)
#         x = self.fc2(x)
#         return x
#
# # 初始化模型
# model = MLPRegressionModel(input_dim=input_dim, hidden_dim=64, output_dim=5)
#
# # 创建一个假的输入张量以通过模型传递，以便可视化
# x = torch.randn(1, input_dim)
# out = model(x)
#
# # 使用torchviz生成图
# dot = make_dot(out, params=dict(model.named_parameters()))
#
# # 渲染图像并保存为PNG
# dot.render('network_structure', format='png', view=True)

import torch
from torchviz import make_dot
from torch import nn
class Conv1DRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU()
        self.conv1d_2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(32768, output_dim)  # 确保这个维度与池化后的输出匹配
        self.last_conv_output = None

    def forward(self, x):
        x = self.conv1d_1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1d_2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        self.last_conv_output = x.clone()  # 在池化前存储卷积输出
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        output = self.fc(x)
        return output
# 假设输入数据维度为1000，输出维度为10
input_dim = 1024
output_dim = 5
model = Conv1DRegressionModel(input_dim=input_dim, output_dim=output_dim)

# 创建假的输入张量以通过模型传递，以便可视化
x = torch.randn(1, 1, input_dim)  # Batch size, Channels, Length
out = model(x)

# 使用torchviz生成图
dot = make_dot(out, params=dict(model.named_parameters()))

# 渲染图像并保存为PNG
dot.render('network_structure_1D', format='png', view=True)