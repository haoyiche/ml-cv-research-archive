#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查TSK实验结果的脚本
快速查看最新实验的性能
"""
import os
import glob
import pandas as pd
from datetime import datetime

def find_latest_results(base_path='output/bci42a'):
    """查找最新的实验结果"""
    
    result_dirs = []
    
    # 检查tsk_ses2Test和tsk_cv目录
    for exp_type in ['tsk_ses2Test', 'tsk_cv']:
        exp_path = os.path.join(base_path, exp_type)
        if os.path.exists(exp_path):
            # 找到所有时间戳目录
            subdirs = [d for d in os.listdir(exp_path) 
                      if os.path.isdir(os.path.join(exp_path, d))]
            
            for subdir in subdirs:
                full_path = os.path.join(exp_path, subdir)
                result_file = os.path.join(full_path, 'results.xls')
                
                if os.path.exists(result_file):
                    mtime = os.path.getmtime(result_file)
                    result_dirs.append({
                        'path': full_path,
                        'type': exp_type,
                        'time': mtime,
                        'time_str': datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S'),
                        'result_file': result_file
                    })
    
    # 按时间排序
    result_dirs.sort(key=lambda x: x['time'], reverse=True)
    
    return result_dirs

def parse_results(result_file):
    """解析Excel结果文件"""
    try:
        # 读取Excel文件
        df = pd.read_excel(result_file, sheet_name=0)
        
        # 提取测试准确率
        if 'testAcc' in df.columns:
            test_accs = df['testAcc'].dropna().values
            
            if len(test_accs) > 0:
                mean_acc = test_accs.mean() * 100 if test_accs.max() <= 1 else test_accs.mean()
                std_acc = test_accs.std() * 100 if test_accs.max() <= 1 else test_accs.std()
                return {
                    'mean': mean_acc,
                    'std': std_acc,
                    'n_subjects': len(test_accs),
                    'all_accs': test_accs
                }
        
        return None
    except Exception as e:
        print(f"  [WARNING] Failed to parse {result_file}: {e}")
        return None

def main():
    print("="*80)
    print("TSK Experiment Results Checker")
    print("="*80)
    
    # 查找结果
    results = find_latest_results()
    
    if not results:
        print("\n[WARNING] No results found!")
        print("Please run experiments first:")
        print("  python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0")
        return
    
    print(f"\nFound {len(results)} experiment(s)\n")
    
    # 显示最新的5个结果
    for i, result in enumerate(results[:5], 1):
        print(f"\n[{i}] {result['type']}")
        print(f"    Time: {result['time_str']}")
        print(f"    Path: {result['path']}")
        
        # 解析性能
        perf = parse_results(result['result_file'])
        
        if perf:
            print(f"    Performance:")
            print(f"      Test Accuracy: {perf['mean']:.2f}% ± {perf['std']:.2f}%")
            print(f"      Subjects: {perf['n_subjects']}")
            
            # 与基准对比
            if 'ses2Test' in result['type']:  # Hold-out
                baseline = 79.17
                baseline_name = "FBMSNet (HO)"
            else:  # Cross-validation
                baseline = 83.83
                baseline_name = "FBMSNet (CV)"
            
            diff = perf['mean'] - baseline
            if diff > 0:
                print(f"      vs {baseline_name}: +{diff:.2f}% [BETTER] ✓")
            else:
                print(f"      vs {baseline_name}: {diff:.2f}% [NEEDS IMPROVEMENT]")
            
            # 显示各被试详情
            if perf['n_subjects'] <= 9:
                print(f"      By Subject:")
                for j, acc in enumerate(perf['all_accs']):
                    acc_val = acc * 100 if acc <= 1 else acc
                    print(f"        Subject {j}: {acc_val:.2f}%")
        else:
            print("    [WARNING] Could not parse results")
        
        print("-"*80)
    
    print("\nTo view detailed results, open:")
    print(f"  {results[0]['result_file']}")
    print("="*80)

if __name__ == '__main__':
    main()









