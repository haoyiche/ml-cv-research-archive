#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量运行TSK实验的脚本
方便测试所有网络和配置
"""
import os
import sys
import subprocess
import time
from datetime import datetime

# 实验配置
EXPERIMENTS = {
    'quick_test': {
        'name': '快速测试 (单被试)',
        'commands': [
            'python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0 0',
            'python codes/classify/tsk_ho_optimized.py 0 TSKFBMSNet 0 0',
            'python codes/classify/tsk_ho_optimized.py 0 TSKEEGNet 0 0',
        ]
    },
    'full_holdout': {
        'name': '完整Hold-out验证 (所有被试)',
        'commands': [
            'python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0',
            'python codes/classify/tsk_ho_optimized.py 0 TSKFBMSNet 0',
            'python codes/classify/tsk_ho_optimized.py 0 TSKEEGNet 0',
        ]
    },
    'cross_validation': {
        'name': '10折交叉验证 (耗时长)',
        'commands': [
            'python codes/classify/tsk_cv_optimized.py 0 TSKCNN 0',
            'python codes/classify/tsk_cv_optimized.py 0 TSKFBMSNet 0',
            'python codes/classify/tsk_cv_optimized.py 0 TSKEEGNet 0',
        ]
    },
    'openbmi': {
        'name': 'OpenBMI数据集测试',
        'commands': [
            'python codes/classify/tsk_ho_optimized.py 1 TSKCNN 0',
            'python codes/classify/tsk_ho_optimized.py 1 TSKFBMSNet 0',
            'python codes/classify/tsk_ho_optimized.py 1 TSKEEGNet 0',
        ]
    }
}

def run_experiment(exp_name):
    """运行指定的实验"""
    if exp_name not in EXPERIMENTS:
        print(f"[ERROR] Unknown experiment: {exp_name}")
        print(f"Available: {list(EXPERIMENTS.keys())}")
        return
    
    exp_config = EXPERIMENTS[exp_name]
    print("="*80)
    print(f"Starting: {exp_config['name']}")
    print("="*80)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Experiments: {len(exp_config['commands'])}")
    print()
    
    results = []
    
    for i, cmd in enumerate(exp_config['commands'], 1):
        print(f"\n[{i}/{len(exp_config['commands'])}] Running: {cmd}")
        print("-"*80)
        
        start_time = time.time()
        
        try:
            # 运行命令
            result = subprocess.run(
                cmd,
                shell=True,
                check=True,
                capture_output=False  # 显示实时输出
            )
            
            elapsed = time.time() - start_time
            status = "SUCCESS"
            print(f"\n[{status}] Completed in {elapsed/60:.1f} minutes")
            
        except subprocess.CalledProcessError as e:
            elapsed = time.time() - start_time
            status = "FAILED"
            print(f"\n[{status}] Error after {elapsed/60:.1f} minutes")
            print(f"Error: {e}")
        
        results.append({
            'command': cmd,
            'status': status,
            'time': elapsed
        })
        
        print("-"*80)
    
    # 总结
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    
    for i, result in enumerate(results, 1):
        network = result['command'].split()[3] if len(result['command'].split()) > 3 else "Unknown"
        print(f"{i}. {network:15s} - {result['status']:10s} ({result['time']/60:.1f} min)")
    
    total_time = sum(r['time'] for r in results)
    success_count = sum(1 for r in results if r['status'] == 'SUCCESS')
    
    print(f"\nTotal: {success_count}/{len(results)} succeeded")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    print("="*80)

def list_experiments():
    """列出所有可用的实验"""
    print("="*80)
    print("Available Experiments")
    print("="*80)
    
    for exp_name, config in EXPERIMENTS.items():
        print(f"\n{exp_name}:")
        print(f"  {config['name']}")
        print(f"  Commands: {len(config['commands'])}")
        for cmd in config['commands']:
            network = cmd.split()[3] if len(cmd.split()) > 3 else "Unknown"
            print(f"    - {network}")
    
    print("\n" + "="*80)
    print("Usage:")
    print(f"  python {os.path.basename(__file__)} <experiment_name>")
    print(f"  python {os.path.basename(__file__)} list")
    print("\nExample:")
    print(f"  python {os.path.basename(__file__)} quick_test")
    print("="*80)

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("No experiment specified!")
        list_experiments()
        sys.exit(1)
    
    exp_name = sys.argv[1]
    
    if exp_name == 'list':
        list_experiments()
    else:
        run_experiment(exp_name)









