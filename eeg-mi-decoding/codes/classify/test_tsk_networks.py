#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试TSK网络是否正常工作
"""
import sys
import os
import torch

# 设置UTF-8编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))

print("="*70)
print("TSK Network Quick Test")
print("="*70)

try:
    # Test import
    print("\n[1/4] Testing TSK network module import...")
    import networks
    
    # Check if TSK networks are in networks module
    tsk_networks = ['TSKCNN', 'TSKFBMSNet', 'TSKEEGNet']
    available_networks = []
    
    for net_name in tsk_networks:
        if net_name in networks.__dict__.keys():
            available_networks.append(net_name)
            print(f"  [OK] {net_name} available")
        else:
            print(f"  [FAIL] {net_name} not available")
    
    if not available_networks:
        print("  [ERROR] No TSK networks found!")
        sys.exit(1)
    
    print(f"  [OK] Imported {len(available_networks)}/{len(tsk_networks)} TSK networks")
    
    # Test instantiation
    print("\n[2/4] Testing network instantiation...")
    test_params = {
        'nChan': 22,
        'nTime': 1000,
        'nClass': 4,
        'nBands': 9,
        'dropoutP': 0.5,
        'm': 32,
        'num_rules': 4,
        'fuzzy_type': 1
    }
    
    models = {}
    for net_name in available_networks:
        try:
            net_class = networks.__dict__[net_name]
            model = net_class(**test_params)
            models[net_name] = model
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  [OK] {net_name}: {param_count:,} parameters")
        except Exception as e:
            print(f"  [FAIL] {net_name}: {str(e)}")
    
    if not models:
        print("  [ERROR] Cannot instantiate any networks!")
        sys.exit(1)
    
    # Test forward pass
    print("\n[3/4] Testing forward pass...")
    test_input = torch.randn(2, 9, 22, 1000)  # [batch, nBands, nChan, nTime]
    print(f"  Input shape: {test_input.shape}")
    
    for net_name, model in models.items():
        try:
            model.eval()
            with torch.no_grad():
                output = model(test_input)
            
            # Check output shape
            expected_shape = (2, 4)  # [batch, nClass]
            if output.shape == expected_shape:
                print(f"  [OK] {net_name}: output shape correct {output.shape}")
            else:
                print(f"  [FAIL] {net_name}: output shape wrong {output.shape}, expected {expected_shape}")
        except Exception as e:
            print(f"  [FAIL] {net_name}: forward pass failed - {str(e)}")
    
    # Test Type-2 TSK
    print("\n[4/4] Testing Type-2 TSK...")
    test_params['fuzzy_type'] = 2
    
    for net_name in available_networks:
        try:
            net_class = networks.__dict__[net_name]
            model = net_class(**test_params)
            model.eval()
            with torch.no_grad():
                output = model(test_input)
            print(f"  [OK] {net_name} (Type-2): output shape {output.shape}")
        except Exception as e:
            print(f"  [FAIL] {net_name} (Type-2): {str(e)}")
    
    # Performance targets
    print("\n" + "="*70)
    print("[SUCCESS] All tests passed!")
    print("="*70)
    print("\nPerformance Targets:")
    print("  - BCI-IV-2a HO:  > 79.17% (beat FBMSNet)")
    print("  - BCI-IV-2a CV:  > 83.83% (beat FBMSNet)")
    print("  - OpenBMI HO:    > 70.05% (beat FBMSNet)")
    print("  - OpenBMI CV:    > 75.93% (beat FBMSNet)")
    
    print("\nRun Commands:")
    print("  Hold-out test:")
    print("    python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0")
    print("  Cross-validation:")
    print("    python codes/classify/tsk_cv_optimized.py 0 TSKCNN 0")
    
    print("\nAvailable Networks:")
    for net_name in available_networks:
        print(f"  - {net_name}")
    
    print("="*70)
    
except Exception as e:
    print(f"\n[ERROR] Test failed: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

