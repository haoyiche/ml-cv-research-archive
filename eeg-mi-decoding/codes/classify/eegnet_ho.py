#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EEGNet Hold-out Validation Script for BCI Competition IV-2a Dataset
"""

import sys
import os

# Add the centralRepo to the path
masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))
sys.path.insert(1, os.path.join(masterPath, 'classify'))

# Import required modules
from centralRepo.networks import FBMSNet
from centralRepo.eegnet_networks import EEGNet
from centralRepo.ho import ho

def main():
    """
    Main function for EEGNet hold-out validation
    """
    print("=== EEGNet Hold-out Validation ===")
    print("Dataset: BCI Competition IV-2a")
    print("Network: EEGNet")
    print("Mode: Hold-out Validation")
    print("=" * 50)
    
    # EEGNet configuration
    config = {
        'dataPath': os.path.join(masterPath, 'data', 'bci42a'), 
        'inPath': os.path.join(masterPath, 'data', 'bci42a'),
        'outPath': os.path.join(masterPath, 'output'),
        'modeInFol': 'multiviewPython',  # Use multiviewPython for 9 frequency bands
        'modeOutFol': 'eegnet_ses2Test', # EEGNet specific output folder
        'network': 'EEGNet',
        'modelArguments': {
            'nChan': 22, 
            'nTime': 1000, 
            'nClass': 4,
            'F1': 8,
            'D': 2, 
            'F2': 16,
            'dropoutRate': 0.25,
            'kernLength': 64
        },
        'modelTrainArguments': {
            'stopCondi': {'c': {'Or': {'c1': {'MaxEpoch': {'maxEpochs': 2000, 'varName': 'epoch'}}, 
                                     'c2': {'NoDecrease': {'numEpochs': 300, 'varName': 'valInacc'}}}}},
            'classes': [0, 1, 2, 3], 
            'sampler': 'RandomSampler',
            'loadBestModel': True, 
            'bestVarToCheck': 'valInacc', 
            'continueAfterEarlystop': True, 
            'lr': 0.001
        },
        'preloadData': False,
        'batchSize': 16,
        'centerLossEnable': False,
        'randSeed': 20190821,
        'datasetId': 1  # BCI Competition IV-2a
    }
    
    # Generate the output folder automatically
    import datetime
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d--%H-%M-%f')[:-3]
    config['modeOutFol'] = f"eegnet_ses2Test/{timestamp}"
    
    try:
        # Run hold-out validation
        results = ho(config)
        
        print("\n=== Hold-out Validation Completed ===")
        print(f"Results saved to: {config['modeOutFol']}")
        
        # Print summary results
        if results and len(results) > 0:
            accuracies = [r['acc'] for r in results]
            avg_accuracy = sum(accuracies) / len(accuracies)
            print(f"Average Test Accuracy: {avg_accuracy:.3f}")
            print(f"Individual Patient Accuracies:")
            for i, acc in enumerate(accuracies):
                print(f"  Subject {i+1}: {acc:.3f}")
        
    except Exception as e:
        print(f"Error during hold-out validation: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


