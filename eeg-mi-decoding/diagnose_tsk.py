#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TSK系统诊断脚本 - 检查所有依赖和配置
"""
import sys
import os

print("="*70)
print("TSK System Diagnosis")
print("="*70)

# 1. 检查Python版本
print("\n[1/8] Python Version")
print(f"  Python: {sys.version}")
print(f"  Version: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

# 2. 检查必要的包
print("\n[2/8] Required Packages")
required_packages = [
    'torch', 'numpy', 'pandas', 'sklearn', 
    'xlwt', 'scipy', 'matplotlib'
]

missing_packages = []
for package in required_packages:
    try:
        __import__(package)
        print(f"  [OK] {package}")
    except ImportError:
        print(f"  [MISSING] {package}")
        missing_packages.append(package)

if missing_packages:
    print(f"\n  [ERROR] Missing packages: {', '.join(missing_packages)}")
    print(f"  Install with: pip install {' '.join(missing_packages)}")
else:
    print("  [OK] All packages available")

# 3. 检查CUDA
print("\n[3/8] CUDA Support")
try:
    import torch
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  Device count: {torch.cuda.device_count()}")
        print(f"  Current device: {torch.cuda.current_device()}")
        print(f"  Device name: {torch.cuda.get_device_name(0)}")
    else:
        print("  [WARNING] CUDA not available, will use CPU")
except Exception as e:
    print(f"  [ERROR] {e}")

# 4. 检查项目路径
print("\n[4/8] Project Structure")
current_dir = os.getcwd()
print(f"  Current directory: {current_dir}")

required_dirs = [
    'codes/centralRepo',
    'codes/classify',
    'data/bci42a/multiviewPython',
]

for dir_path in required_dirs:
    if os.path.exists(dir_path):
        print(f"  [OK] {dir_path}")
    else:
        print(f"  [MISSING] {dir_path}")

# 5. 检查TSK网络文件
print("\n[5/8] TSK Network Files")
tsk_files = [
    'codes/centralRepo/tsk_fuzzy_networks_optimized.py',
    'codes/centralRepo/networks.py',
    'codes/classify/tsk_ho_optimized.py',
    'codes/classify/tsk_cv_optimized.py',
]

for file_path in tsk_files:
    if os.path.exists(file_path):
        size = os.path.getsize(file_path) / 1024
        print(f"  [OK] {file_path} ({size:.1f} KB)")
    else:
        print(f"  [MISSING] {file_path}")

# 6. 检查数据文件
print("\n[6/8] Data Files")
data_label_file = 'data/bci42a/multiviewPython/dataLabels.csv'
if os.path.exists(data_label_file):
    print(f"  [OK] {data_label_file}")
    # 统计数据文件数量
    data_dir = 'data/bci42a/multiviewPython'
    dat_files = [f for f in os.listdir(data_dir) if f.endswith('.dat')]
    print(f"  Data files: {len(dat_files)} .dat files")
else:
    print(f"  [MISSING] {data_label_file}")

# 7. 测试TSK网络导入
print("\n[7/8] TSK Network Import Test")
try:
    sys.path.insert(1, 'codes/centralRepo')
    import networks
    
    tsk_networks = ['TSKCNN', 'TSKFBMSNet', 'TSKEEGNet']
    available = []
    
    for net_name in tsk_networks:
        if net_name in dir(networks):
            available.append(net_name)
            print(f"  [OK] {net_name} available")
        else:
            print(f"  [MISSING] {net_name}")
    
    if len(available) == len(tsk_networks):
        print("  [OK] All TSK networks imported successfully")
    else:
        print(f"  [WARNING] Only {len(available)}/{len(tsk_networks)} networks available")
        
except Exception as e:
    print(f"  [ERROR] Failed to import networks: {e}")
    import traceback
    traceback.print_exc()

# 8. 测试实例化一个网络
print("\n[8/8] Network Instantiation Test")
try:
    import torch
    sys.path.insert(1, 'codes/centralRepo')
    import networks
    
    # 尝试创建TSKCNN
    model = networks.TSKCNN(
        nChan=22, nTime=1000, nClass=4, nBands=9,
        dropoutP=0.5, num_rules=4, fuzzy_type=1
    )
    
    # 测试前向传播
    test_input = torch.randn(2, 9, 22, 1000)
    model.eval()
    with torch.no_grad():
        output = model(test_input)
    
    print(f"  [OK] TSKCNN instantiated successfully")
    print(f"  Input shape: {test_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
except Exception as e:
    print(f"  [ERROR] Failed to instantiate network: {e}")
    import traceback
    traceback.print_exc()

# 总结
print("\n" + "="*70)
print("Diagnosis Complete")
print("="*70)

if missing_packages:
    print("\n[ACTION REQUIRED] Install missing packages:")
    print(f"  pip install {' '.join(missing_packages)}")
else:
    print("\n[STATUS] System appears ready for TSK experiments")
    print("\nNext steps:")
    print("  1. Run test_simple_tsk.py to verify with small data")
    print("  2. Check run_tsk_in_ide.py for IDE-friendly execution")

print("="*70)









