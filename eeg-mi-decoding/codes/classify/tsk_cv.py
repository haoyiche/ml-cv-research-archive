#!/usr/bin/env python
# coding: utf-8
"""
TSK 10 fold cross-validation classification analysis of BCI Comp IV-2a and Korea datasets
基于TSK模糊系统的10折交叉验证
@author: TSK Implementation
"""
import numpy as np
import torch
import sys
import os
import time
import csv
import random
import math
import copy
from statistics import mean

import xlwt

masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))
from eegDataset import eegDataset
from baseModel import baseModel
import networks
import transforms
from saveData import fetchData

# 导入TSK网络
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsk_networks import create_tsk_network

# reporting settings
debug = False

def tsk_cv(datasetId = None, network = None, nGPU = None, subTorun=None, centerLossEnable=False, num_rules=8, fuzzy_type=1):

    #%% Set the defaults use these to quickly run the network
    datasetId = datasetId or 0
    network = network or 'TSK_CNN'
    nGPU = nGPU or 0
    subTorun= subTorun or None
    selectiveSubs = False
    
    # decide which data to operate on:
    # datasetId ->  0:BCI-IV-2a data,    1: Korea data
    datasets = ['bci42a', 'korea']
    
    #%% Define all the model and training related options here.
    config = {}

    config['centerLossEnable'] = centerLossEnable

    # Data load options:
    config['preloadData'] = False # whether to load the complete data in the memory

    # Random seed
    config['randSeed']  = 20190821
    
    # Network related details
    config['network'] = network
    config['batchSize'] = 16
    
    # TSK specific parameters
    config['num_rules'] = num_rules
    config['fuzzy_type'] = fuzzy_type
    
    if datasetId == 1:
        config['modelArguments'] = {'nChan': 20, 'nTime': 1000, 'dropoutP': 0.5,
                                    'nBands':9, 'm' : 32, 'temporalLayer': 'LogVarLayer',
                                    'nClass': 2, 'doWeightNorm': True,
                                    'num_rules': num_rules, 'fuzzy_type': fuzzy_type}
    elif datasetId == 0:
        config['modelArguments'] = {'nChan': 22, 'nTime': 1000, 'dropoutP': 0.5,
                                    'nBands':9, 'm' : 32, 'temporalLayer': 'LogVarLayer',
                                    'nClass': 4, 'doWeightNorm': True,
                                    'num_rules': num_rules, 'fuzzy_type': fuzzy_type}
    
    # Training related details    
    config['modelTrainArguments'] = {'stopCondi':  {'c': {'Or': {'c1': {'MaxEpoch': {'maxEpochs': 1500, 'varName' : 'epoch'}},
                                                       'c2': {'NoDecrease': {'numEpochs' : 200, 'varName': 'valInacc'}} } }},
          'classes': [0,1], 'sampler' : 'RandomSampler', 'loadBestModel': True,
          'bestVarToCheck': 'valInacc', 'continueAfterEarlystop':True,'lr': 1e-3}
            
    if datasetId ==0:
        config['modelTrainArguments']['classes'] = [0,1,2,3] # 4 class data

    config['transformArguments'] = None

    # add some more run specific details.
    config['cv'] = '10Fold'
    config['kFold'] = 10
    config['data'] = 'raw'
    config['subTorun'] = subTorun
    config['trainDataToUse'] = 1.0   # How much data to use for training
    config['validationSet'] = 0.2   # how much of the training data will be used a validation set

    # network initialization details:
    config['loadNetInitState'] = True
    config['pathNetInitState'] = config['network'] + '_'+ str(datasetId)

    #%% Define data path things here. Do it once and forget it!
    # Input data base folder:
    toolboxPath = os.path.dirname(masterPath)
    config['inDataPath'] = os.path.join(toolboxPath, 'data')
    
    # Input data datasetId folders
    if config['network'] in ['TSK_FBMSNet']:
        modeInFol = 'multiviewPython' # FBMSNet uses multi-view data
    else:
        modeInFol = 'rawPython'

    # set final input location
    config['inDataPath'] = os.path.join(config['inDataPath'], datasets[datasetId], modeInFol)
    config['dataLabelsPath'] = os.path.join(config['inDataPath'], 'dataLabels.csv')

    #%% Define output folder
    config['outPath'] = os.path.join(masterPath, 'output', datasets[datasetId], 'cv')
    config['outPath'] = os.path.join(config['outPath'], time.strftime('%Y-%m-%d--%H-%M-%S'))
    os.makedirs(config['outPath'], exist_ok=True)

    #%% Save the config file
    config['configFileName'] = os.path.join(config['outPath'], 'config.csv')
    with open(config['configFileName'], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerows(config.items())

    #%% Load the data
    print('Loading the data...')
    data = eegDataset(config['inDataPath'], config['dataLabelsPath'], 
                      transform=None, preloadData=config['preloadData'])

    #%% Create the model
    print('Creating the model...')
    
    # 使用TSK网络工厂函数创建模型
    if network.startswith('TSK_'):
        model = create_tsk_network(
            network_type=network,
            nChan=config['modelArguments']['nChan'],
            nTime=config['modelArguments']['nTime'],
            nClass=config['modelArguments']['nClass'],
            num_rules=config['num_rules'],
            fuzzy_type=config['fuzzy_type']
        )
    else:
        # 使用原有网络
        model = getattr(networks, config['network'])(**config['modelArguments'])

    #%% Create the base model
    print('Creating the base model...')
    baseModel_ = baseModel(model, resultsSavePath=config['outPath'], nGPU=nGPU, batchSize=config['batchSize'])

    #%% Train the model
    print('Training the model...')
    
    # 确定要训练的被试
    if config['subTorun'] is None:
        subjects_to_run = list(range(9))  # BCI-IV-2a有9个被试
    elif isinstance(config['subTorun'], list):
        if len(config['subTorun']) >= 2:
            subjects_to_run = list(range(config['subTorun'][0], config['subTorun'][1]))
        else:
            subjects_to_run = config['subTorun']
    else:
        subjects_to_run = [config['subTorun']]
    
    print(f'Subjects to run: {subjects_to_run}')
    
    # 训练每个被试
    for sub in subjects_to_run:
        print(f'\nTraining subject {sub}...')
        
        # 创建被试特定的输出目录
        sub_out_path = os.path.join(config['outPath'], f'sub{sub}')
        os.makedirs(sub_out_path, exist_ok=True)
        
        # 训练模型
        baseModel_.train(data, sub, sub_out_path)
        
        print(f'Subject {sub} training completed!')

    print('\nAll subjects training completed!')
    print(f'Results saved to: {config["outPath"]}')

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TSK Cross-Validation')
    parser.add_argument('--dataset', type=int, default=0, help='Dataset ID (0: BCI-IV-2a, 1: Korea)')
    parser.add_argument('--network', type=str, default='TSK_CNN', 
                       choices=['TSK_CNN', 'TSK_FBMSNet', 'TSK_Transformer'],
                       help='Network type')
    parser.add_argument('--subject', type=int, default=None, help='Subject ID to run')
    parser.add_argument('--num_rules', type=int, default=8, help='Number of fuzzy rules')
    parser.add_argument('--fuzzy_type', type=int, default=1, choices=[1, 2], help='Fuzzy system type')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID (0 for GPU, 1 for CPU)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("TSK FUZZY SYSTEM CROSS-VALIDATION")
    print("="*80)
    print(f"Dataset: {args.dataset} ({'BCI-IV-2a' if args.dataset == 0 else 'Korea'})")
    print(f"Network: {args.network}")
    print(f"Subject: {args.subject if args.subject is not None else 'All'}")
    print(f"Rules: {args.num_rules}")
    print(f"Fuzzy Type: Type-{args.fuzzy_type}")
    print("="*80)
    
    # 运行TSK交叉验证
    tsk_cv(
        datasetId=args.dataset,
        network=args.network,
        nGPU=args.gpu,
        subTorun=args.subject,
        num_rules=args.num_rules,
        fuzzy_type=args.fuzzy_type
    )
