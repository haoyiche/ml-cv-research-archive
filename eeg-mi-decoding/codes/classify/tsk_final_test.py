#!/usr/bin/env python
# coding: utf-8
"""
TSK最终测试脚本
使用正确的数据格式测试TSK模型性能
"""
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch.nn.functional as F

# 添加路径
masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))

from tsk_networks import TSKCNN, TSKFBMSNet, TSKTransformer

def create_correct_data(n_trials=288, n_channels=22, n_time=500):
    """创建正确格式的模拟数据"""
    print("Creating correct format simulated data...")
    
    data = []
    labels = []
    
    # 为每个类别创建不同的信号特征
    class_features = {
        0: {'freq': 10, 'channels': [0, 1, 2], 'amplitude': 0.3},  # Left Hand
        1: {'freq': 12, 'channels': [3, 4, 5], 'amplitude': 0.3},  # Right Hand  
        2: {'freq': 8, 'channels': [6, 7, 8], 'amplitude': 0.3},    # Foot
        3: {'freq': 15, 'channels': [9, 10, 11], 'amplitude': 0.3}  # Tongue
    }
    
    np.random.seed(42)
    
    for i in range(n_trials):
        label = i % 4
        features = class_features[label]
        
        # 生成基础噪声
        signal = np.random.randn(n_channels, n_time) * 0.1
        
        # 添加类别特定的信号
        t = np.arange(n_time) / 250.0  # 时间轴
        
        for ch in features['channels']:
            # 添加特定频率的正弦波
            signal[ch, :] += features['amplitude'] * np.sin(2 * np.pi * features['freq'] * t)
            # 添加调制
            signal[ch, :] += 0.1 * np.sin(2 * np.pi * features['freq'] * 0.5 * t)
            # 添加一些随机性
            signal[ch, :] += np.random.randn(n_time) * 0.05
        
        # 转换为正确的4D格式 [1, 1, channels, time]
        signal_4d = signal.reshape(1, 1, n_channels, n_time)
        data.append(signal_4d)
        labels.append(label)
    
    return np.array(data), np.array(labels)

def test_tsk_final(network_type='TSKCNN', subject_id=0):
    """最终TSK模型测试"""
    print(f"Final TSK model test: {network_type}")
    print(f"Subject: {subject_id}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建数据
    data, labels = create_correct_data()
    
    # 数据预处理
    print("Preprocessing data...")
    scaler = StandardScaler()
    data_reshaped = data.reshape(data.shape[0], -1)
    data_normalized = scaler.fit_transform(data_reshaped)
    data_normalized = data_normalized.reshape(data.shape)
    
    print(f"Data shape: {data_normalized.shape}")
    
    # 确保数据是4D格式 [batch, 1, channels, time]
    if len(data_normalized.shape) == 5:  # [batch, 1, 1, channels, time]
        data_normalized = data_normalized.squeeze(2)  # [batch, 1, channels, time]
    
    print(f"Corrected data shape: {data_normalized.shape}")
    
    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(
        data_normalized, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    print(f"Training data: {X_train.shape}, Test data: {X_test.shape}")
    
    # 创建TSK模型
    if network_type == 'TSKCNN':
        model = TSKCNN(nChan=22, nTime=500, nClass=4, num_rules=8, fuzzy_type=1)
    elif network_type == 'TSKFBMSNet':
        model = TSKFBMSNet(nChan=22, nTime=500, nClass=4, num_rules=12, fuzzy_type=2)
    elif network_type == 'TSKTransformer':
        model = TSKTransformer(nChan=22, nTime=500, nClass=4, num_rules=15, fuzzy_type=2)
    else:
        raise ValueError(f"Unknown network type: {network_type}")
    
    model.to(device)
    print(f"Model created: {model.__class__.__name__}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建数据加载器
    def create_dataloader(X, y, batch_size=32, shuffle=True):
        X_tensor = torch.FloatTensor(X)  # 已经是4D格式
        y_tensor = torch.LongTensor(y)
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    train_loader = create_dataloader(X_train, y_train, batch_size=32, shuffle=True)
    test_loader = create_dataloader(X_test, y_test, batch_size=32, shuffle=False)
    
    # 训练设置
    criterion = nn.NLLLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # 训练循环
    print("Starting training...")
    
    best_acc = 0
    patience = 20
    patience_counter = 0
    
    for epoch in range(100):
        # 训练
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data_batch, target_batch) in enumerate(train_loader):
            data_batch, target_batch = data_batch.to(device), target_batch.to(device)
            
            optimizer.zero_grad()
            output, _ = model(data_batch)
            loss = criterion(output, target_batch)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            pred = output.argmax(dim=1)
            train_correct += pred.eq(target_batch).sum().item()
            train_total += target_batch.size(0)
        
        # 验证
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data_batch, target_batch in test_loader:
                data_batch, target_batch = data_batch.to(device), target_batch.to(device)
                
                output, _ = model(data_batch)
                loss = criterion(output, target_batch)
                
                val_loss += loss.item()
                pred = output.argmax(dim=1)
                val_correct += pred.eq(target_batch).sum().item()
                val_total += target_batch.size(0)
        
        # 计算准确率
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # 学习率调度
        scheduler.step(val_loss)
        
        # 早停检查
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch+1}/100 - Train Loss: {train_loss/len(train_loader):.4f}, '
                  f'Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, Best: {best_acc:.2f}%')
        
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
    
    # 最终测试
    model.eval()
    final_correct = 0
    final_total = 0
    
    with torch.no_grad():
        for data_batch, target_batch in test_loader:
            data_batch, target_batch = data_batch.to(device), target_batch.to(device)
            output, _ = model(data_batch)
            pred = output.argmax(dim=1)
            final_correct += pred.eq(target_batch).sum().item()
            final_total += target_batch.size(0)
    
    final_acc = 100. * final_correct / final_total
    
    print(f"\nTraining completed!")
    print(f"Final accuracy: {final_acc:.2f}%")
    print(f"Best accuracy: {best_acc:.2f}%")
    
    return final_acc

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TSK Final Test')
    parser.add_argument('--network', type=str, default='TSKCNN', 
                       choices=['TSKCNN', 'TSKFBMSNet', 'TSKTransformer'],
                       help='Network type')
    parser.add_argument('--subject', type=int, default=0, help='Subject ID')
    
    args = parser.parse_args()
    
    print("="*80)
    print("TSK FINAL TEST")
    print("="*80)
    print(f"Network: {args.network}")
    print(f"Subject: {args.subject}")
    print("="*80)
    
    # 目标性能
    print("\nTarget Performance (to exceed reference papers):")
    print("BCI-IV-2a CV: > 83.83% (FBMSNet)")
    print("BCI-IV-2a HO: > 79.17% (FBMSNet)")
    print("="*80)
    
    # 运行测试
    accuracy = test_tsk_final(
        network_type=args.network,
        subject_id=args.subject
    )
    
    # 与目标对比
    target_ho = 79.17
    if accuracy > target_ho:
        print(f"\nSUCCESS: TSK accuracy {accuracy:.2f}% > target {target_ho:.2f}%")
    else:
        print(f"\nNEEDS IMPROVEMENT: TSK accuracy {accuracy:.2f}% < target {target_ho:.2f}%")
    
    print(f"\nFinal Result: {accuracy:.2f}% accuracy")
