import torch
import hiddenlayer as hl

# 定义模型
class Conv1DRegressionModel(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = torch.nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = torch.nn.BatchNorm1d(32)
        self.relu1 = torch.nn.ReLU()
        self.conv1d_2 = torch.nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = torch.nn.BatchNorm1d(64)
        self.relu2 = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool1d(2)
        self.dropout = torch.nn.Dropout(0.5)
        self.fc = torch.nn.Linear(32768, output_dim)  # 确保这个维度与池化后的输出匹配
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
        return self.fc(x)

# 实例化模型
model = Conv1DRegressionModel(input_dim=1, output_dim=1)

# 创建一个隐藏层图表
graph = hl.build_graph(model, torch.zeros([1, 1, 10]))  # 假设输入数据的形状是 [batch_size, channels, length]
graph.theme = hl.graph.THEMES['blue'].copy()  # 选择一个主题
graph.save('model_architecture', format='png')  # 保存图表为 PNG 图像
