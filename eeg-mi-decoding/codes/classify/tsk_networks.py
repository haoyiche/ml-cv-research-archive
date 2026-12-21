"""
独立的TSK模糊神经网络架构
包含Type-1和Type-2 TSK模糊层，以及三种网络架构：
- TSK_CNN: TSK + CNN
- TSK_FBMSNet: TSK + FBMSNet  
- TSK_Transformer: TSK + Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class Type1TSKLayer(nn.Module):
    """Type-1 TSK模糊层"""
    def __init__(self, input_dim, num_rules, output_dim):
        super(Type1TSKLayer, self).__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.output_dim = output_dim
        
        # 模糊规则中心
        self.centers = nn.Parameter(torch.randn(num_rules, input_dim))
        # 模糊规则宽度
        self.widths = nn.Parameter(torch.ones(num_rules, input_dim))
        # 后件权重 (规则数 x (输入维度+1) x 输出维度)
        self.consequent_weights = nn.Parameter(torch.randn(num_rules, input_dim + 1, output_dim))
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # 计算隶属度函数 (高斯函数)
        # x: [batch_size, input_dim]
        # centers: [num_rules, input_dim]
        # widths: [num_rules, input_dim]
        
        # 扩展维度进行广播计算
        x_expanded = x.unsqueeze(1)  # [batch_size, 1, input_dim]
        centers_expanded = self.centers.unsqueeze(0)  # [1, num_rules, input_dim]
        widths_expanded = self.widths.unsqueeze(0)  # [1, num_rules, input_dim]
        
        # 计算高斯隶属度
        membership = torch.exp(-0.5 * ((x_expanded - centers_expanded) / widths_expanded) ** 2)
        # membership: [batch_size, num_rules, input_dim]
        
        # 计算规则激活强度 (取最小值)
        firing_strength = torch.prod(membership, dim=2)  # [batch_size, num_rules]
        
        # 归一化激活强度
        firing_strength_norm = firing_strength / (torch.sum(firing_strength, dim=1, keepdim=True) + 1e-8)
        
        # 计算后件输出
        # 添加偏置项
        x_with_bias = torch.cat([x, torch.ones(batch_size, 1, device=x.device)], dim=1)  # [batch_size, input_dim+1]
        
        # 计算每个规则的后件输出
        consequent_outputs = []
        for i in range(self.num_rules):
            # consequent_weights[i]: [input_dim+1, output_dim]
            rule_output = torch.matmul(x_with_bias, self.consequent_weights[i])  # [batch_size, output_dim]
            consequent_outputs.append(rule_output)
        
        consequent_outputs = torch.stack(consequent_outputs, dim=1)  # [batch_size, num_rules, output_dim]
        
        # 加权平均得到最终输出
        final_output = torch.sum(firing_strength_norm.unsqueeze(2) * consequent_outputs, dim=1)
        
        return final_output, firing_strength_norm

class Type2TSKLayer(nn.Module):
    """Type-2 TSK模糊层"""
    def __init__(self, input_dim, num_rules, output_dim):
        super(Type2TSKLayer, self).__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.output_dim = output_dim
        
        # Type-2模糊集参数
        self.centers_lower = nn.Parameter(torch.randn(num_rules, input_dim))
        self.centers_upper = nn.Parameter(torch.randn(num_rules, input_dim))
        self.widths_lower = nn.Parameter(torch.ones(num_rules, input_dim))
        self.widths_upper = nn.Parameter(torch.ones(num_rules, input_dim))
        
        # 后件权重
        self.consequent_weights = nn.Parameter(torch.randn(num_rules, input_dim + 1, output_dim))
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # 计算下界和上界隶属度
        x_expanded = x.unsqueeze(1)
        
        # 下界隶属度
        membership_lower = torch.exp(-0.5 * ((x_expanded - self.centers_lower.unsqueeze(0)) / self.widths_lower.unsqueeze(0)) ** 2)
        # 上界隶属度  
        membership_upper = torch.exp(-0.5 * ((x_expanded - self.centers_upper.unsqueeze(0)) / self.widths_upper.unsqueeze(0)) ** 2)
        
        # 计算激活强度
        firing_lower = torch.prod(membership_lower, dim=2)
        firing_upper = torch.prod(membership_upper, dim=2)
        
        # 使用Karnik-Mendel算法简化版本
        firing_strength = (firing_lower + firing_upper) / 2
        firing_strength_norm = firing_strength / (torch.sum(firing_strength, dim=1, keepdim=True) + 1e-8)
        
        # 计算后件输出
        x_with_bias = torch.cat([x, torch.ones(batch_size, 1, device=x.device)], dim=1)
        
        consequent_outputs = []
        for i in range(self.num_rules):
            rule_output = torch.matmul(x_with_bias, self.consequent_weights[i])
            consequent_outputs.append(rule_output)
        
        consequent_outputs = torch.stack(consequent_outputs, dim=1)
        
        # 加权平均
        final_output = torch.sum(firing_strength_norm.unsqueeze(2) * consequent_outputs, dim=1)
        
        return final_output, firing_strength_norm

class TSKCNN(nn.Module):
    """TSK + CNN架构"""
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=8, fuzzy_type=1, **kwargs):
        super(TSKCNN, self).__init__()
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        
        # CNN特征提取层
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 64), padding=(0, 32))
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(nChan, 1))
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8))
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=(1, 16), padding=(0, 8))
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.AvgPool2d(kernel_size=(1, 4))
        
        # 延迟初始化TSK层
        self.feature_dim = None
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        self.nClass = nClass
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
        
    def _get_cnn_output_size(self):
        """计算CNN输出特征维度"""
        with torch.no_grad():
            x = torch.randn(1, 1, self.nChan, self.nTime)
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            x = self.pool3(F.relu(self.bn3(self.conv3(x))))
            return x.numel()
    
    def _get_fbms_output_size(self):
        """计算FBMSNet输出特征维度"""
        with torch.no_grad():
            x = torch.randn(1, 1, self.nChan, self.nTime)
            features = []
            for i in range(4):
                fb_out = F.relu(self.filter_banks[i](x))
                sf_out = F.relu(self.spatial_filters[i](fb_out))
                features.append(sf_out)
            x = torch.cat(features, dim=1)
            x = self.feature_fusion(x)
            return x.numel()
    
    def forward(self, x):
        # CNN特征提取
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # 展平特征
        features_flat = torch.flatten(x, start_dim=1)
        
        # 延迟初始化TSK层
        if self.feature_dim is None:
            self.feature_dim = features_flat.size(1)
            if self.fuzzy_type == 1:
                self.tsk_layer = Type1TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
            else:
                self.tsk_layer = Type2TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(features_flat)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': features_flat,
            'membership': membership,
            'tsk_output': tsk_output
        }

class TSKFBMSNet(nn.Module):
    """TSK + FBMSNet架构"""
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=12, fuzzy_type=2, **kwargs):
        super(TSKFBMSNet, self).__init__()
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        
        # 滤波器组
        self.filter_banks = nn.ModuleList([
            nn.Conv2d(1, 8, kernel_size=(1, 64), padding=(0, 32)) for _ in range(4)
        ])
        
        # 空间滤波器
        self.spatial_filters = nn.ModuleList([
            nn.Conv2d(8, 8, kernel_size=(nChan, 1)) for _ in range(4)
        ])
        
        # 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 16), padding=(0, 8)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1, 4))
        )
        
        # 延迟初始化TSK层
        self.feature_dim = None
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        self.nClass = nClass
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
        
    def _get_fbms_output_size(self):
        """计算FBMSNet输出特征维度"""
        with torch.no_grad():
            x = torch.randn(1, 1, self.nChan, self.nTime)
            features = []
            for i in range(4):
                fb_out = F.relu(self.filter_banks[i](x))
                sf_out = F.relu(self.spatial_filters[i](fb_out))
                features.append(sf_out)
            x = torch.cat(features, dim=1)
            x = self.feature_fusion(x)
            return x.numel()
    
    def forward(self, x):
        # 滤波器组处理
        features = []
        for i in range(4):
            fb_out = F.relu(self.filter_banks[i](x))
            sf_out = F.relu(self.spatial_filters[i](fb_out))
            features.append(sf_out)
        
        # 特征融合
        x = torch.cat(features, dim=1)
        x = self.feature_fusion(x)
        
        # 展平特征
        features_flat = torch.flatten(x, start_dim=1)
        
        # 延迟初始化TSK层
        if self.feature_dim is None:
            self.feature_dim = features_flat.size(1)
            if self.fuzzy_type == 1:
                self.tsk_layer = Type1TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
            else:
                self.tsk_layer = Type2TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(features_flat)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': features_flat,
            'membership': membership,
            'tsk_output': tsk_output
        }

class TSKTransformer(nn.Module):
    """TSK + Transformer架构"""
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=15, fuzzy_type=2):
        super(TSKTransformer, self).__init__()
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        self.d_model = 128
        
        # 输入投影
        self.input_projection = nn.Linear(nChan, self.d_model)
        
        # 位置编码
        self.pos_encoding = self._create_positional_encoding(nTime, self.d_model)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # 延迟初始化TSK层
        self.feature_dim = None
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        self.nClass = nClass
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
        
    def _create_positional_encoding(self, seq_len, d_model):
        """创建位置编码"""
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 处理输入格式 [batch, 1, nChan, nTime] -> [batch, nChan, nTime]
        if len(x.shape) == 4:
            x = x.squeeze(1)  # 移除通道维度
        
        # 输入投影 [batch_size, nChan, nTime] -> [batch_size, nTime, d_model]
        x_projected = self.input_projection(x.transpose(1, 2))  # [batch_size, nTime, d_model]
        
        # 添加位置编码
        x_projected = x_projected + self.pos_encoding[:, :x_projected.size(1), :].to(x.device)
        
        # Transformer编码
        transformer_output = self.transformer_encoder(x_projected)  # [batch_size, nTime, d_model]
        
        # 全局平均池化
        pooled_features = torch.mean(transformer_output, dim=1)  # [batch_size, d_model]
        
        # 延迟初始化TSK层
        if self.feature_dim is None:
            self.feature_dim = pooled_features.size(1)
            if self.fuzzy_type == 1:
                self.tsk_layer = Type1TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
            else:
                self.tsk_layer = Type2TSKLayer(self.feature_dim, self.num_rules, self.nClass).to(x.device)
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(pooled_features)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': pooled_features,
            'membership': membership,
            'tsk_output': tsk_output
        }

# 网络工厂函数
def create_tsk_network(network_type, nChan=22, nTime=1000, nClass=4, num_rules=8, fuzzy_type=1, **kwargs):
    """创建TSK网络"""
    if network_type == 'TSK_CNN':
        return TSKCNN(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=num_rules, fuzzy_type=fuzzy_type, **kwargs)
    elif network_type == 'TSK_FBMSNet':
        return TSKFBMSNet(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=num_rules, fuzzy_type=fuzzy_type, **kwargs)
    elif network_type == 'TSK_Transformer':
        return TSKTransformer(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=num_rules, fuzzy_type=fuzzy_type)
    else:
        raise ValueError(f"Unknown network type: {network_type}")

if __name__ == "__main__":
    # 测试TSK网络
    print("Testing TSK Networks...")
    
    # 测试参数
    batch_size = 2
    nChan = 22
    nTime = 1000
    nClass = 4
    
    # 创建测试数据
    x = torch.randn(batch_size, 1, nChan, nTime)
    
    # 测试TSK_CNN
    print("\n1. Testing TSK_CNN...")
    tsk_cnn = TSKCNN(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=8, fuzzy_type=1)
    output, info = tsk_cnn(x)
    print(f"TSK_CNN output shape: {output.shape}")
    print(f"Features shape: {info['features'].shape}")
    print(f"Membership shape: {info['membership'].shape}")
    
    # 测试TSK_FBMSNet
    print("\n2. Testing TSK_FBMSNet...")
    tsk_fbms = TSKFBMSNet(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=12, fuzzy_type=2)
    output, info = tsk_fbms(x)
    print(f"TSK_FBMSNet output shape: {output.shape}")
    print(f"Features shape: {info['features'].shape}")
    print(f"Membership shape: {info['membership'].shape}")
    
    # 测试TSK_Transformer
    print("\n3. Testing TSK_Transformer...")
    x_transformer = torch.randn(batch_size, nChan, nTime)  # Transformer需要不同的输入格式
    tsk_transformer = TSKTransformer(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=15, fuzzy_type=2)
    output, info = tsk_transformer(x_transformer)
    print(f"TSK_Transformer output shape: {output.shape}")
    print(f"Features shape: {info['features'].shape}")
    print(f"Membership shape: {info['membership'].shape}")
    
    print("\nAll TSK networks tested successfully!")
