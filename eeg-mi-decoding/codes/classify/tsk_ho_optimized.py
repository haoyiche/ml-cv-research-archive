#!/usr/bin/env python
# coding: utf-8
"""
TSK Hold-out classification analysis - 优化版本
基于ho.py的TSK实现，完全兼容项目框架

目标性能：
- BCI-IV-2a: > 79.17% (超越FBMSNet baseline)
"""
import numpy as np
import torch
import sys
import os
import time
import xlwt
import csv
import random
import math
import copy
from torch.utils.data import DataLoader

masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))
from eegDataset import eegDataset
from baseModel import baseModel
import networks  # TSK网络已经添加到networks模块中
import transforms
from saveData import fetchData

# reporting settings
debug = False

def tsk_ho(datasetId=None, network=None, nGPU=None, subTorun=None, centerLossEnable=False):

    #%% Set the defaults
    datasetId = datasetId or 0
    network = network or 'TSKCNN'  # 默认使用TSKCNN
    nGPU = nGPU or 0
    subTorun = subTorun or None
    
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
        config['modelArguments'] = {'nChan': 20, 'nTime': 1000, 'dropoutP': 0.4,
                                    'nBands': 9, 'm': 32, 'temporalLayer': 'LogVarLayer',
                                    'nClass': 2, 'doWeightNorm': True,
                                    'num_rules': 4, 'fuzzy_type': 2, 'norm_type': 'gn', 'F1': 16,
                                    'proj_dim': 256, 'membership_tau': 0.8}
    elif datasetId == 0:
        # 回退到较稳配置：GN、dropout=0.4、rules=4、tau=1.2、F2=64、启用 TemporalMix + Gate 融合
        config['modelArguments'] = {
            'nChan': 22, 'nTime': 1000, 'nClass': 4,
            'F1': 16, 'F2': 64, 'D': 2,
            'dropoutP': 0.4, 'norm_type': 'gn',
            'num_rules': 4, 'fuzzy_type': 2,
            'membership_dim': 64, 'membership_tau': 1.2,
            'use_temporal_mix': True, 'mix_mode': 'scalar'
        }
    
    # Training related details
    config['modelTrainArguments'] = {'stopCondi': {'c': {'Or': {'c1': {'MaxEpoch': {'maxEpochs': 1500, 'varName': 'epoch'}},
                                                       'c2': {'NoDecrease': {'numEpochs': 60, 'varName': 'valInacc'}}}}},
          'classes': [0, 1], 'sampler': 'InterleaveWithReplacementSampler', 'loadBestModel': True,
          'bestVarToCheck': 'valInacc', 'continueAfterEarlystop': False, 'lr': 1e-3,
          'optimFns': 'AdamW', 'optimFnArgs': {'weight_decay': 5e-3},
          'lrScheduler': 'CosineAnnealingWarmRestarts', 'lrSchedulerArgs': {'T_0': 50, 'T_mult': 2, 'eta_min': 1e-5}}
            
    if datasetId == 0:
        config['modelTrainArguments']['classes'] = [0, 1, 2, 3]  # 4 class data

    # per-trial z-score only (稳定对齐)
    config['transformArguments'] = {'ZScorePerTrial': {}}

    # add some more run specific details.
    config['cv'] = 'trainTest'
    config['kFold'] = 1
    config['data'] = 'raw'
    config['subTorun'] = subTorun
    config['trainDataToUse'] = 1.0
    config['validationSet'] = 0.2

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

    # Output folder:
    config['outPath'] = os.path.join(toolboxPath, 'output')
    config['outPath'] = os.path.join(config['outPath'], datasets[datasetId], 'tsk_ses2Test')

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

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    #%% create output folder
    randomFolder = str(time.strftime("%Y-%m-%d--%H-%M", time.localtime())) + '-' + str(random.randint(1, 1000))
    config['outPath'] = os.path.join(config['outPath'], randomFolder, '')
    if not os.path.exists(config['outPath']):
        os.makedirs(config['outPath'])
    print('Outputs will be saved in folder : ' + config['outPath'])

    # Write the config dictionary
    dictToCsv(os.path.join(config['outPath'], 'config.csv'), config)

    #%% Check and compose transforms (base transform for dataset init only)
    if config['transformArguments'] is not None:
        if len(config['transformArguments']) > 1:
            base_transform = transforms.Compose([transforms.__dict__[key](**value) for key, value in config['transformArguments'].items()])
        else:
            base_transform = transforms.__dict__[list(config['transformArguments'].keys())[0]](**config['transformArguments'][list(config['transformArguments'].keys())[0]])
    else:
        base_transform = None

    #%% check and Load the data
    print('Data loading in progress')
    fetchData(os.path.dirname(config['inDataPath']), datasetId)
    data = eegDataset(dataPath=config['inDataPath'], dataLabelsPath=config['inLabelPath'], preloadData=config['preloadData'], transform=base_transform)
    print('Data loading finished')

    #%% Check and load the model
    if config['network'] in networks.__dict__.keys():
        network_class = networks.__dict__[config['network']]
    else:
        raise AssertionError('No network named ' + config['network'] + ' is defined in the networks.py file')

    # Prepare model arguments (filter unsupported keys for specific nets)
    model_args = dict(config['modelArguments'])
    if config['network'] == 'TSKTransformer':
        allowed = {'nChan', 'nTime', 'nClass', 'num_rules', 'fuzzy_type'}
        model_args = {k: v for k, v in model_args.items() if k in allowed}
    elif config['network'] in ['TSKCNN', 'TSKFBMSNet', 'TSKEEGNet']:
        allowed = {
            'nChan', 'nTime', 'nClass', 'num_rules', 'fuzzy_type',
            'norm_type', 'dropoutP', 'F1', 'D', 'F2',
            'membership_dim', 'membership_tau', 'use_temporal_mix', 'mix_mode'
        }
        model_args = {k: v for k, v in model_args.items() if k in allowed}

    # Load the net and print trainable parameters:
    net = network_class(**model_args)
    print('Trainable Parameters in the network are: ' + str(count_parameters(net)))

    #%% check and load/save the network initialization.
    if config['loadNetInitState']:
        if config['netInitStateExists']:
            netInitState = torch.load(config['pathNetInitState'])
        else:
            setRandom(config['randSeed'])
            net = network_class(**model_args)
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
        # list/tuple of ints
        if isinstance(subs_arg, (list, tuple)):
            if len(subs_arg) == 0:
                return list(range(total_subs))
            if len(subs_arg) == 1:
                idx = subs_arg[0]
                idx = max(0, min(idx, total_subs - 1))
                return [idx]
            if len(subs_arg) == 2:
                start = max(0, subs_arg[0])
                end = min(subs_arg[1], total_subs)  # exclusive end to match original behavior
                if end <= start:
                    return [start]
                return list(range(start, end))
            # length > 2 -> explicit unique sorted indices within bounds
            return sorted(set([i for i in subs_arg if 0 <= i < total_subs]))
        # fallback: try to parse single integer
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

    for iSub, sub in enumerate(subs):
        
        if iSub not in config['subTorun']:
            continue
        
        start = time.time()
        
        # extract subject data
        subIdx = [i for i, x in enumerate(data.labels) if x[3] in sub]
        subData = copy.deepcopy(data)
        subData.createPartialDataset(subIdx, loadNonLoadedData=True)
        
        trainData = copy.deepcopy(subData)
        testData = copy.deepcopy(subData)
        
        # Isolate the train -> session 0 and test data-> session 1
        if len(subData.labels[0]) > 4:
            idxTrain = [i for i, x in enumerate(subData.labels) if x[4] == '0']
            idxTest = [i for i, x in enumerate(subData.labels) if x[4] == '1']
        else:
            raise ValueError("The data can not be divided based on the sessions")
        
        testData.createPartialDataset(idxTest)
        trainData.createPartialDataset(idxTrain)
        
        # extract the desired amount of train data:
        trainData.createPartialDataset(list(range(0, math.ceil(len(trainData) * config['trainDataToUse']))))

        # isolate the train and validation set (pure session0 split; no test mixing)
        valData = copy.deepcopy(trainData)
        val_tail = list(range(
            math.ceil(len(trainData) * (1 - config['validationSet'])), len(trainData)))
        valData.createPartialDataset(val_tail)
        trainData.createPartialDataset(list(range(0, math.ceil(len(trainData) * (1 - config['validationSet'])))))
        
        # 使用按会话自适应归一化 + TTA
        try:
            z_sess = transforms.ZScorePerSession()
            trainData.changeTransform(z_sess)
            valData.changeTransform(z_sess)
            testData.changeTransform(z_sess)
        except Exception:
            pass
        
        # Call the network for training
        setRandom(config['randSeed'])

        # instantiate per subject with filtered args (Transformer needs this)
        model_args_loop = dict(config['modelArguments'])
        if config['network'] == 'TSKTransformer':
            allowed = {'nChan', 'nTime', 'nClass', 'num_rules', 'fuzzy_type'}
            model_args_loop = {k: v for k, v in model_args_loop.items() if k in allowed}
        elif config['network'] in ['TSKCNN', 'TSKFBMSNet', 'TSKEEGNet']:
            allowed = {
                'nChan', 'nTime', 'nClass', 'num_rules', 'fuzzy_type',
                'norm_type', 'dropoutP', 'F1', 'D', 'F2',
                'membership_dim', 'membership_tau', 'use_temporal_mix', 'mix_mode'
            }
            model_args_loop = {k: v for k, v in model_args_loop.items() if k in allowed}
        net = network_class(**model_args_loop)
        if config['loadNetInitState'] and config['netInitStateExists']:
            try:
                net.load_state_dict(netInitState, strict=False)
            except RuntimeError as e:
                print('Init state incompatible with current model config; using random init. Details:', e)
        
        outPathSub = os.path.join(config['outPath'], 'sub' + str(iSub))
        model = baseModel(net=net, resultsSavePath=outPathSub, batchSize=config['batchSize'], nGPU=nGPU)
        trainArgs = dict(config['modelTrainArguments'])
        lrScheduler = trainArgs.pop('lrScheduler', None)
        lrSchedulerArgs = trainArgs.pop('lrSchedulerArgs', None)
        # remove class weighting for balanced BCI-IV-2a
        # Apply CLI overrides
        overrides = globals().get('_CLI_OVERRIDES_', {})
        mix = overrides.get('mix', None)
        if isinstance(mix, str) and len(mix) > 0:
            config['modelArguments']['mix_mode'] = mix
        warm = int(overrides.get('warm', 40)) if overrides.get('warm', None) is not None else 40
        dannW = float(overrides.get('dannW', 0.3)) if overrides.get('dannW', None) is not None else 0.3
        lam = float(overrides.get('lam', 0.6)) if overrides.get('lam', None) is not None else 0.6
        # Structural overrides
        if 'F2' in overrides:
            try:
                config['modelArguments']['F2'] = int(overrides['F2'])
            except Exception:
                pass
        if 'rules' in overrides:
            try:
                config['modelArguments']['num_rules'] = int(overrides['rules'])
            except Exception:
                pass
        if 'tau' in overrides:
            try:
                config['modelArguments']['membership_tau'] = float(overrides['tau'])
            except Exception:
                pass
        if 'memdim' in overrides:
            try:
                config['modelArguments']['membership_dim'] = int(overrides['memdim'])
            except Exception:
                pass
        if 'dropout' in overrides:
            try:
                config['modelArguments']['dropoutP'] = float(overrides['dropout'])
            except Exception:
                pass
        if 'norm' in overrides:
            try:
                norm_val = str(overrides['norm']).lower().strip()
                if norm_val in ['bn', 'gn', 'in']:
                    config['modelArguments']['norm_type'] = norm_val
            except Exception:
                pass
        if 'head' in overrides:
            try:
                head_val = str(overrides['head']).lower().strip()
                if head_val in ['linear', 'cos']:
                    config['modelArguments']['head_type'] = head_val
            except Exception:
                pass
        if 'cos_s' in overrides:
            try:
                config['modelArguments']['cos_s'] = float(overrides['cos_s'])
            except Exception:
                pass
        if 'norm' in overrides:
            try:
                norm_val = str(overrides['norm']).lower().strip()
                if norm_val in ['bn', 'gn', 'in']:
                    config['modelArguments']['norm_type'] = norm_val
            except Exception:
                pass
        tta = overrides.get('tta', None)
        if tta is not None and isinstance(tta, str) and len(tta) > 0:
            try:
                ttaShifts = [int(x) for x in tta.split(',') if x!='']
            except Exception:
                ttaShifts = [-12, 0, 12]
        else:
            ttaShifts = [-12, 0, 12]

        # BN calibration strength override
        cal_batches = 16
        if 'bncal' in overrides:
            try:
                cal_batches = int(overrides['bncal'])
            except Exception:
                cal_batches = 16
        model.train(trainData, valData, testData, **trainArgs, lossFnArgs=None,
                    centerLossEnable=config['centerLossEnable'], calibrateBN=True, calibrateMaxBatches=cal_batches,
                    lrScheduler=lrScheduler, lrSchedulerArgs=lrSchedulerArgs,
                    rdropAlpha=float(overrides.get('rdrop', 0.0)), ttaShifts=ttaShifts,
                    domainAdvEnable=True, dannMaxLambda=lam, dannWarmupEpochs=warm, dannLossWeight=dannW,
                    cpWeight=0.0, mmdWeight=0.0,
                    emaEnable=bool(overrides.get('ema', '1') != '0'),
                    emaDecay=float(overrides.get('emaDecay', 0.997)),
                    labelSmoothing=float(overrides.get('ls', 0.05)))
        
        # extract the important results.
        trainResults.append([d['results']['trainBest'] for d in model.expDetails])
        valResults.append([d['results']['valBest'] for d in model.expDetails])
        testResults.append([d['results']['test'] for d in model.expDetails])
        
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

    # Calculate mean and std (show as % and use ASCII only for Windows console)
    if testAcc:
        flat = [acc for sublist in testAcc for acc in sublist]
        mean_acc = np.mean(flat)
        std_acc = np.std(flat)
        # if stored as fraction (<=1), convert to % for display & comparison
        scale = 100.0 if (len(flat) > 0 and max(flat) <= 1.0) else 1.0
        mean_pct = mean_acc * scale
        std_pct = std_acc * scale
        print(f"\nTest Accuracy: {mean_pct:.2f}% +/- {std_pct:.2f}%")
        
        # Compare with target (target is in %)
        target_acc = 79.17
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
            sheet1 = excelAddData(sheet1, [len(trainAcc[0]) + 5, 0 + isub * len(config['modelTrainArguments']['classes'])], sub)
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
                # support range format start-end (exclusive end)
                parts = arg3.split('-')
                if len(parts) == 2:
                    start = int(parts[0])
                    end = int(parts[1])
                    subTorun = list(range(start, end))
            else:
                subTorun = [int(s) for s in arg3.split(',') if s != '']
        # parse extra key=value overrides e.g., mix=gate warm=40 dannW=0.3 lam=0.6 tta=-12,0,12
        cli_overrides = {}
        if count > 4:
            for tok in arguments[4:]:
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    cli_overrides[k.strip()] = v.strip()
    except Exception:
        # keep safe defaults
        cli_overrides = {}

    # 运行TSK网络
    # 可选网络: TSKCNN, TSKFBMSNet, TSKEEGNet
    print("="*80)
    print("TSK Hold-out Validation")
    print("="*80)
    print("Target: BCI-IV-2a HO > 79.17% (FBMSNet baseline)")
    print(f"Dataset: {datasetId}, Network: {network}, GPU: {nGPU}, Subs: {subTorun}")
    print("="*80)
    
    # Apply overrides into global config inside tsk_ho by monkey patching through env vars
    # Simpler: pass via globals for this run
    globals().setdefault('_CLI_OVERRIDES_', {})
    globals()['_CLI_OVERRIDES_'] = locals().get('cli_overrides', {})
    tsk_ho(datasetId=datasetId, network=network, nGPU=nGPU, subTorun=subTorun, centerLossEnable=False)

