import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文显示
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import boxcox
# 读取 Excel 文件
file_path = 'origin_data.xlsx'
df = pd.read_excel(file_path, header=None)  # 假设没有表头

# 分割输入和输出数据
X = df.iloc[:, :-5]  # 前1024列为输入数据
y = df.iloc[:, -5:]  # 最后五列为输出数据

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
# 划分训练集和测试集，假设测试集占比为20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 使用 StandardScaler 进行数据归一化
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# 创建 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
class Conv1DRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim, num_filters, dropout_rate):
        super(Conv1DRegressionModel, self).__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=1, out_channels=num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.relu1 = nn.ReLU()
        self.conv1d_2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters*2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters*2)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_filters*2 * (input_dim // 2), output_dim)
        self.last_conv_output = None  # Initialize the attribute to store last conv layer output

    def forward(self, x):
        x = self.conv1d_1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1d_2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        self.last_conv_output = x  # Save output after the last convolution layer
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


    def save_last_conv_output(self, grad):
        self.last_conv_grads = grad

    def get_activations_gradient(self):
        return self.last_conv_grads

    def hook_last_conv(self):
        def hook_function(module, grad_in, grad_out):
            self.last_conv_grads = grad_out[0]
        self.conv1d_2.register_backward_hook(hook_function)

# 初始化模型、损失函数和优化器
batch_size = int(39.05873014857237)
dropout_rate = 0.2295291467855147
learning_rate = np.exp(-7.358793497080347)
num_filters = int(49.60062082480883)

# 初始化模型
model = Conv1DRegressionModel(input_dim=X_train.shape[1], output_dim=5, num_filters=num_filters, dropout_rate=dropout_rate)
model.hook_last_conv()

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)

# 训练模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

num_epochs = 1000
for epoch in range(num_epochs):
    model.train()  # Set the model to training mode
    total_loss = 0
    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")
    scheduler.step()

# Grad-CAM Function
# Grad-CAM Function
# Grad-CAM Function
# Grad-CAM Function
def grad_cam(model, inputs, target_index):
    model.eval()
    inputs = inputs.to(device)
    outputs = model(inputs)

    loss = outputs[:, target_index].sum()
    model.zero_grad()
    loss.backward()

    if model.last_conv_output is None:
        raise ValueError("No last convolutional output available for Grad-CAM.")

    activations = model.last_conv_output.detach()

    gradients = model.get_activations_gradient()
    print("Gradients shape:", gradients.shape)  # 调试输出
    pooled_gradients = torch.mean(gradients, dim=[0, 2], keepdim=True)
    pooled_gradients = pooled_gradients.repeat(1, 1, activations.shape[2])

    for i in range(gradients.size(1)):
        activations[:, i, :] *= pooled_gradients[:, i, :]

    heatmap = torch.mean(activations, dim=1).squeeze()
    print("Heatmap values before normalization:", heatmap)  # 调试输出
    heatmap = np.maximum(heatmap.cpu().numpy(), 0)
    heatmap /= np.max(heatmap) if np.max(heatmap) > 0 else 1
    print("Heatmap values after normalization:", heatmap)  # 调试输出

    return heatmap

# Example usage remains the sam
# Visualize Grad-CAM
sample_input = X_test_tensor[:1]  # Take a sample input
heatmap = grad_cam(model, sample_input, 0)  # Assuming we care about the first output dimension
bar_width = 0.5
# Save the heatmap results to Excel
df_heatmap = pd.DataFrame(heatmap, columns=["Importance"])
df_heatmap['Feature Index'] = range(len(heatmap))
df_heatmap = df_heatmap[['Feature Index', 'Importance']]  # Reordering columns for better readability
excel_path = 'grad_cam_results.xlsx'
df_heatmap.to_excel(excel_path, index=False)
# 创建柱状图
plt.figure(figsize=(15, 5))  # 增加图像尺寸以更好地展示柱状图
plt.bar(range(len(heatmap)), heatmap, width=bar_width, color='b')  # 创建蓝色的柱状图
plt.xlabel('Feature Index')
plt.ylabel('Importance')
plt.title('Grad-CAM as Bar Chart')
plt.grid(True)  # 添加网格线
plt.tight_layout()  # 调整布局以适应窗口
plt.show()