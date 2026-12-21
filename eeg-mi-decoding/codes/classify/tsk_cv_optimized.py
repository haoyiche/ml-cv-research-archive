#!/usr/bin/env python
# coding: utf-8
"""
TSK 10-fold Cross-validation - 优化版本
基于cv.py的TSK实现，完全兼容项目框架

目标性能：
- BCI-IV-2a: > 83.83% (超越FBMSNet baseline)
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
import networks  # TSK网络已经添加到networks模块中
import transforms
from saveData import fetchData

# reporting settings
debug = False

def tsk_cv(datasetId=None, network=None, nGPU=None, subTorun=None, centerLossEnable=False):

    #%% Set the defaults
    datasetId = datasetId or 0
    network = network or 'TSKCNN'
    nGPU = nGPU or 0
    subTorun = subTorun or None
    selectiveSubs = False
    
    # decide which data to operate on:
    # datasetId ->  0:BCI-IV-2a data,    1: Korea data
    datasets = ['bci42a', 'korea']
    
    #%% Define all the model and training related options here.
    config = {}

    config['centerLossEnable'] = centerLossEnable
    
    # Data load options:
    config['preloadData'] = False

    # Random seed
    config['randSeed'] = 20190821
    
    # Network related details
    config['network'] = network
    config['batchSize'] = 16
    
    if datasetId == 1:
        config['modelArguments'] = {'nChan': 20, 'nTime': 1000, 'dropoutP': 0.6,
                                    'nBands': 9, 'm': 32, 'temporalLayer': 'LogVarLayer',
                                    'nClass': 2, 'doWeightNorm': True,
                                    'num_rules': 4, 'fuzzy_type': 2}
    elif datasetId == 0:
        config['modelArguments'] = {'nChan': 22, 'nTime': 1000, 'dropoutP': 0.6,
                                    'nBands': 9, 'm': 32, 'temporalLayer': 'LogVarLayer',
                                    'nClass': 4, 'doWeightNorm': True,
                                    'num_rules': 4, 'fuzzy_type': 2}
    
    # Training related details
    config['modelTrainArguments'] = {'stopCondi': {'c': {'Or': {'c1': {'MaxEpoch': {'maxEpochs': 1500, 'varName': 'epoch'}},
                                                       'c2': {'NoDecrease': {'numEpochs': 200, 'varName': 'valInacc'}}}}},
          'classes': [0, 1], 'sampler': 'RandomSampler', 'loadBestModel': True,
          'bestVarToCheck': 'valInacc', 'continueAfterEarlystop': True, 'lr': 1e-3,
          'optimFns': 'AdamW', 'optimFnArgs': {'weight_decay': 1e-3}}
            
    if datasetId == 0:
        config['modelTrainArguments']['classes'] = [0, 1, 2, 3]  # 4 class data

    config['transformArguments'] = None

    # add some more run specific details.
    config['cv'] = 'subSpecific-Kfold'
    config['kFold'] = 10
    config['data'] = 'raw'
    config['subTorun'] = subTorun

    # CV fold details.
    config['loadCVFold'] = True
    config['pathCVFold'] = {0: 'CVIdx-subSpec-bci42a-seq.json',
                            1: 'CVIdx-subSpec-korea-seq.json'}

    # network initialization details:
    config['loadNetInitState'] = True
    config['pathNetInitState'] = config['network'] + '_' + str(datasetId)

    #%% Define data path things here.
    toolboxPath = os.path.dirname(masterPath)
    config['inDataPath'] = os.path.join(toolboxPath, 'data')
    
    # Input data datasetId folders
    # TSK网络使用multiview数据（9个频段）
    if config['network'] in ['TSKCNN', 'TSKFBMSNet', 'TSKEEGNet', 'FBMSNet']:
        modeInFol = 'multiviewPython'
    else:
        modeInFol = 'rawPython'

    # set final input location
    config['inDataPath'] = os.path.join(config['inDataPath'], datasets[datasetId], modeInFol)

    # Path to the input data labels file
    config['inLabelPath'] = os.path.join(config['inDataPath'], 'dataLabels.csv')
    
    # give full path to the pathCVFold
    for key, val in config['pathCVFold'].items():
        config['pathCVFold'][key] = os.path.join(masterPath, 'cvFiles', val)
    config['pathCVFold'] = config['pathCVFold'][datasetId]
    if (not os.path.exists(config['pathCVFold'])) or config['kFold'] != 10:
        config['loadCVFold'] = False
    
    # Output folder:
    config['outPath'] = os.path.join(toolboxPath, 'output')
    config['outPath'] = os.path.join(config['outPath'], datasets[datasetId], 'tsk_cv')

    # Network initialization:
    config['pathNetInitState'] = os.path.join(masterPath, 'netInitModels', config['pathNetInitState'] + '.pth')
    config['netInitStateExists'] = os.path.isfile(config['pathNetInitState'])
    
    #%% Functions
    def setRandom(seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def excelAddData(worksheet, startCell, data, isNpData=False):
        if type(data) is not list:
            data = [[data]]
        elif type(data[0]) is not list:
            data = [data]
        else:
            data = data

        rowStart = startCell[0]
        colStart = startCell[1]

        for i, row in enumerate(data):
            for j, col in enumerate(row):
                if isNpData:
                    worksheet.write(rowStart + i, colStart + j, col.item())
                else:
                    worksheet.write(rowStart + i, colStart + j, col)

        return worksheet

    def dictToCsv(filePath, dictToWrite):
        with open(filePath, 'w') as csv_file:
            writer = csv.writer(csv_file)
            for key, value in dictToWrite.items():
                writer.writerow([key, value])

    def splitKfold(idx1, k, doShuffle=True):
        idx = copy.deepcopy(idx1)
        lenFold = math.ceil(len(idx) / k)
        if doShuffle:
            np.random.shuffle(idx)
        return [idx[i * lenFold:i * lenFold + lenFold] for i in range(k)]

    def loadSplitFold(idx, path, subNo):
        import json
        with open(path) as json_file:
            data = json.load(json_file)
        data = data[subNo]
        folds = []
        for i in list(set(data)):
            folds.append([idx[j] for (j, val) in enumerate(data) if val == i])
        return folds

    def generateBalancedFolds(idx, label, kFold=5):
        from sklearn.model_selection import StratifiedKFold
        folds = []
        skf = StratifiedKFold(n_splits=kFold)
        for train, test in skf.split(idx, label):
            folds.append([idx[i] for i in list(test)])
        return folds

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    #%% Create output folder
    randomFolder = str(time.strftime("%Y-%m-%d--%H-%M", time.localtime())) + '-' + str(random.randint(1, 1000))
    config['outPath'] = os.path.join(config['outPath'], randomFolder, '')
    if not os.path.exists(config['outPath']):
        os.makedirs(config['outPath'])
    print('Outputs will be saved in folder : ' + config['outPath'])

    # Write the config dictionary
    dictToCsv(os.path.join(config['outPath'], 'config.csv'), config)

    #%% Check and compose transforms
    if config['transformArguments'] is not None:
        if len(config['transformArguments']) > 1:
            transform = transforms.Compose([transforms.__dict__[key](**value) for key, value in config['transformArguments'].items()])
        else:
            transform = transforms.__dict__[list(config['transformArguments'].keys())[0]](**config['transformArguments'][list(config['transformArguments'].keys())[0]])
    else:
        transform = None

    #%% check and Load the data
    print('Data loading in progress')
    fetchData(os.path.dirname(config['inDataPath']), datasetId)
    data = eegDataset(dataPath=config['inDataPath'], dataLabelsPath=config['inLabelPath'], preloadData=config['preloadData'], transform=transform)
    print('Data loading finished')
    
    # Select only the session 1 data
    if len(data.labels[0]) > 4:
        idx = [i for i, x in enumerate(data.labels) if x[4] == '0']
        data.createPartialDataset(idx)
        
    #%% Check and load the model
    if config['network'] in networks.__dict__.keys():
        network_class = networks.__dict__[config['network']]
    else:
        raise AssertionError('No network named ' + config['network'] + ' is defined in the networks.py file')

    # Load the net and print trainable parameters:
    net = network_class(**config['modelArguments'])
    print('Trainable Parameters in the network are: ' + str(count_parameters(net)))

    #%% check and load/save the network initialization.
    if config['loadNetInitState']:
        if config['netInitStateExists']:
            netInitState = torch.load(config['pathNetInitState'])
        else:
            setRandom(config['randSeed'])
            net = network_class(**config['modelArguments'])
            netInitState = net.to('cpu').state_dict()
            torch.save(netInitState, config['pathNetInitState'])

    #%% Find all the subjects to run
    subs = sorted(set([d[3] for d in data.labels]))
    nSub = len(subs)
    
    ## Set sub2run
    # Normalize subject selection to support: None, single id [k], range [start,end), or explicit list
    def _normalize_subs(subs_arg, total_subs):
        if subs_arg is None:
            return list(range(total_subs))
        if isinstance(subs_arg, (list, tuple)):
            if len(subs_arg) == 0:
                return list(range(total_subs))
            if len(subs_arg) == 1:
                idx = subs_arg[0]
                idx = max(0, min(idx, total_subs - 1))
                return [idx]
            if len(subs_arg) == 2:
                start = max(0, subs_arg[0])
                end = min(subs_arg[1], total_subs)
                if end <= start:
                    return [start]
                return list(range(start, end))
            return sorted(set([i for i in subs_arg if 0 <= i < total_subs]))
        try:
            val = int(subs_arg)
            val = max(0, min(val, total_subs - 1))
            return [val]
        except Exception:
            return list(range(total_subs))

    config['subTorun'] = _normalize_subs(config['subTorun'], nSub)

    #%% Let the training begin
    trainResults = []
    valResults = []
    testResults = []

    for i, sub in enumerate(subs):
        # for each subject
        if i not in config['subTorun']:
            continue

        start = time.time()

        # Run the cross-validation over all the folds
        subIdx = [i for i, x in enumerate(data.labels) if x[3] in sub]
        subY = [data.labels[i][2] for i in subIdx]

        if config['loadCVFold']:
            subIdxFold = loadSplitFold(subIdx, config['pathCVFold'], i)
        else:
            subIdxFold = generateBalancedFolds(subIdx, subY, config['kFold'])

        trainResultsCV = []
        valResultsCV = []
        testResultsCV = []

        for j, folds in enumerate(subIdxFold):
            # for each fold:
            testIdx = folds
            rFolds = copy.deepcopy(subIdxFold)
            if j + 1 < config['kFold']:
                valIdx = rFolds[j + 1]
            else:
                valIdx = rFolds[0]
            rFolds.remove(testIdx)
            rFolds.remove(valIdx)
            trainIdx = [i for sl in rFolds for i in sl]

            # separate the train, test and validation data
            testData = copy.deepcopy(data)
            testData.createPartialDataset(testIdx, loadNonLoadedData=True)
            trainData = copy.deepcopy(data)
            trainData.createPartialDataset(trainIdx, loadNonLoadedData=True)
            valData = copy.deepcopy(data)
            valData.createPartialDataset(valIdx, loadNonLoadedData=True)

            # Call the network
            net = network_class(**config['modelArguments'])
            net.load_state_dict(netInitState, strict=False)
            outPathSub = os.path.join(config['outPath'], 'sub' + str(i), 'fold' + str(j))
            model = baseModel(net=net, resultsSavePath=outPathSub, batchSize=config['batchSize'], nGPU=nGPU)
            model.train(trainData, valData, testData, **config['modelTrainArguments'], centerLossEnable=config['centerLossEnable'])

            # extract the important results.
            trainResultsCV.append([d['results']['trainBest'] for d in model.expDetails])
            valResultsCV.append([d['results']['valBest'] for d in model.expDetails])
            testResultsCV.append([d['results']['test'] for d in model.expDetails])

        # Average the results.
        trainAccCV = [[r['acc'] for r in result] for result in trainResultsCV]
        trainAccCV = list(map(list, zip(*trainAccCV)))
        trainAccCV = [mean(data) for data in trainAccCV]
        valAccCV = [[r['acc'] for r in result] for result in valResultsCV]
        valAccCV = list(map(list, zip(*valAccCV)))
        valAccCV = [mean(data) for data in valAccCV]
        testAccCV = [[r['acc'] for r in result] for result in testResultsCV]
        testAccCV = list(map(list, zip(*testAccCV)))
        testAccCV = [mean(data) for data in testAccCV]

        # same for CM
        trainCmCV = [[r['cm'] for r in result] for result in trainResultsCV]
        trainCmCV = list(map(list, zip(*trainCmCV)))
        trainCmCV = [np.stack(tuple([cm for cm in cms]), axis=2) for cms in trainCmCV]
        trainCmCV = [np.mean(data, axis=2) for data in trainCmCV]

        valCmCV = [[r['cm'] for r in result] for result in valResultsCV]
        valCmCV = list(map(list, zip(*valCmCV)))
        valCmCV = [np.stack(tuple([cm for cm in cms]), axis=2) for cms in valCmCV]
        valCmCV = [np.mean(data, axis=2) for data in valCmCV]

        testCmCV = [[r['cm'] for r in result] for result in testResultsCV]
        testCmCV = list(map(list, zip(*testCmCV)))
        testCmCV = [np.stack(tuple([cm for cm in cms]), axis=2) for cms in testCmCV]
        testCmCV = [np.mean(data, axis=2) for data in testCmCV]

        # Put everything back.
        temp1 = []
        temp2 = []
        temp3 = []
        for iTemp, trainAc in enumerate(trainAccCV):
            temp1.append({'acc': trainAc, 'cm': trainCmCV[iTemp]})
            temp2.append({'acc': valAccCV[iTemp], 'cm': valCmCV[iTemp]})
            temp3.append({'acc': testAccCV[iTemp], 'cm': testCmCV[iTemp]})

        # append to original results
        trainResults.append(temp1)
        valResults.append(temp2)
        testResults.append(temp3)

        # save the results
        results = {'train:': trainResults[-1], 'val: ': valResults[-1], 'test': testResults[-1]}
        dictToCsv(os.path.join(outPathSub, 'results.csv'), results)

        # Time taken
        print("Time taken = " + str(time.time() - start))

    #%% Extract and write the results to excel file.
    trainAcc = [[r['acc'] for r in result] for result in trainResults]
    trainAcc = list(map(list, zip(*trainAcc)))
    valAcc = [[r['acc'] for r in result] for result in valResults]
    valAcc = list(map(list, zip(*valAcc)))
    testAcc = [[r['acc'] for r in result] for result in testResults]
    testAcc = list(map(list, zip(*testAcc)))

    print("Results sequence is train, val , test")
    print(trainAcc)
    print(valAcc)
    print(testAcc)

    # Calculate mean and std (show as %, ASCII only)
    if testAcc:
        all_accs = [acc for sublist in testAcc for acc in sublist]
        mean_acc = np.mean(all_accs)
        std_acc = np.std(all_accs)
        scale = 100.0 if (len(all_accs) > 0 and max(all_accs) <= 1.0) else 1.0
        mean_pct = mean_acc * scale
        std_pct = std_acc * scale
        print(f"\nTest Accuracy: {mean_pct:.2f}% ± {std_pct:.2f}%")
        
        # Compare with target (target is in %)
        target_acc = 83.83
        if mean_pct > target_acc:
            print(f"[OK] {mean_pct:.2f}% > {target_acc:.2f}% (target)")
        else:
            print(f"[NEEDS IMPROVEMENT] {mean_pct:.2f}% < {target_acc:.2f}% (target)")

    # append the confusion matrix
    trainCm = [[r['cm'] for r in result] for result in trainResults]
    trainCm = list(map(list, zip(*trainCm)))
    trainCm = [np.concatenate(tuple([cm for cm in cms]), axis=1) for cms in trainCm]

    valCm = [[r['cm'] for r in result] for result in valResults]
    valCm = list(map(list, zip(*valCm)))
    valCm = [np.concatenate(tuple([cm for cm in cms]), axis=1) for cms in valCm]

    testCm = [[r['cm'] for r in result] for result in testResults]
    testCm = list(map(list, zip(*testCm)))
    testCm = [np.concatenate(tuple([cm for cm in cms]), axis=1) for cms in testCm]

    print(trainCm)
    print(valCm)
    print(testCm)

    #%% Excel writing
    book = xlwt.Workbook(encoding="utf-8")
    for i, res in enumerate(trainAcc):
        sheet1 = book.add_sheet('exp-' + str(i + 1), cell_overwrite_ok=True)
        sheet1 = excelAddData(sheet1, [0, 0], ['SubId', 'trainAcc', 'valAcc', 'testAcc'])
        sheet1 = excelAddData(sheet1, [1, 0], [[sub] for sub in subs])
        sheet1 = excelAddData(sheet1, [1, 1], [[acc] for acc in trainAcc[i]], isNpData=True)
        sheet1 = excelAddData(sheet1, [1, 2], [[acc] for acc in valAcc[i]], isNpData=True)
        sheet1 = excelAddData(sheet1, [1, 3], [[acc] for acc in testAcc[i]], isNpData=True)

        # write the cm
        for isub, sub in enumerate(subs):
            sheet1 = excelAddData(sheet1,
                                  [len(trainAcc[0]) + 5, 0 + isub * len(config['modelTrainArguments']['classes'])], sub)
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 6, 0], ['train CM:'])
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 7, 0], trainCm[i].tolist(), isNpData=False)
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 11, 0], ['val CM:'])
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 12, 0], valCm[i].tolist(), isNpData=False)
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 17, 0], ['test CM:'])
        sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 18, 0], testCm[i].tolist(), isNpData=False)

    book.save(os.path.join(config['outPath'], 'results.xls'))

if __name__ == '__main__':
    arguments = sys.argv[1:]
    count = len(arguments)

    # Defaults for IDE run (no CLI needed)
    datasetId = 0
    network = 'TSKCNN'
    nGPU = '0'
    subTorun = [0]

    # Robust CLI parsing if provided
    try:
        if count > 0:
            datasetId = int(arguments[0])
        if count > 1 and arguments[1]:
            network = str(arguments[1])
        if count > 2 and arguments[2]:
            nGPU = str(arguments[2])
        if count > 3 and arguments[3]:
            arg3 = str(arguments[3]).strip()
            if '-' in arg3 and ',' not in arg3:
                parts = arg3.split('-')
                if len(parts) == 2:
                    start = int(parts[0])
                    end = int(parts[1])
                    subTorun = list(range(start, end))
            else:
                subTorun = [int(s) for s in arg3.split(',') if s != '']
    except Exception:
        pass

    # 运行TSK网络
    # 可选网络: TSKCNN, TSKFBMSNet, TSKEEGNet
    print("="*80)
    print("TSK 10-Fold Cross-Validation")
    print("="*80)
    print(f"Target: BCI-IV-2a CV > 83.83% (FBMSNet baseline)")
    print(f"Dataset: {datasetId}, Network: {network}, GPU: {nGPU}, Subs: {subTorun}")
    print("="*80)
    
    tsk_cv(datasetId=datasetId, network=network, nGPU=nGPU, subTorun=subTorun, centerLossEnable=False)

