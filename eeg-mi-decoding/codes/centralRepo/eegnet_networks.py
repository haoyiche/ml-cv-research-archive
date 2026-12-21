import torch
import torch.nn as nn
from torchsummary import summary
import sys

# Assuming Conv2dWithConstraint and LinearWithConstraint are available from centralRepo.networks
from .networks import Conv2dWithConstraint, LinearWithConstraint

class EEGNet(nn.Module):
    """
    EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces.
    Adapted for multi-frequency band input (9 bands) by concatenating time dimension.
    """
    def __init__(self, nChan=22, nTime=1000, nClass=4, 
                 F1=8, D=2, F2=16, 
                 dropoutRate=0.25, kernLength=64, 
                 sampling_rate=250, *args, **kwargs):
        super(EEGNet, self).__init__()
        
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.dropoutRate = dropoutRate
        self.kernLength = kernLength
        
        # Block 1: Temporal convolution
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength//2), bias=False),
            nn.BatchNorm2d(F1),
        )
        
        # Block 2: Depthwise convolution + Spatial filtering
        self.block2 = nn.Sequential(
            Conv2dWithConstraint(F1, F1*D, (nChan, 1), groups=F1, max_norm=1.0, bias=False),
            nn.BatchNorm2d(F1*D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropoutRate)
        )
        
        # Block 3: Separable convolution
        self.block3 = nn.Sequential(
            nn.Conv2d(F1*D, F1*D, (1, 16), padding=(0, 8), groups=F1*D, bias=False),
            nn.Conv2d(F1*D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropoutRate)
        )
        
        self.feature_size = self._get_conv_output_size()
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            LinearWithConstraint(self.feature_size, nClass, max_norm=0.25),
            nn.LogSoftmax(dim=1)
        )
    
    def _get_conv_output_size(self):
        """Calculate the output size after convolution layers"""
        with torch.no_grad():
            # Create dummy input with 9 frequency bands concatenated
            dummy_input = torch.zeros(1, 9, self.nChan, self.nTime)
            x = dummy_input.reshape(1, 1, self.nChan, self.nTime * 9)
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            return x.numel()
    
    def forward(self, x):
        """
        Forward pass
        Args:
            x: Input tensor of shape [batch, channels, time, frequency_bands]
        Returns:
            output: Log probabilities [batch, nClass]
            features: Extracted features [batch, feature_size]
        """
        batch_size = x.size(0)
        # Reshape to concatenate frequency bands in time dimension
        x = x.reshape(batch_size, 1, self.nChan, self.nTime * 9)
        
        # Forward through blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        features = torch.flatten(x, start_dim=1)
        output = self.classifier(x)
        
        return output, features


class EEGNet_Original(nn.Module):
    """
    Original EEGNet implementation for single frequency band input.
    """
    def __init__(self, nChan=22, nTime=1000, nClass=4, 
                 F1=8, D=2, F2=16, 
                 dropoutRate=0.25, kernLength=64, 
                 sampling_rate=250, *args, **kwargs):
        super(EEGNet_Original, self).__init__()
        
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.dropoutRate = dropoutRate
        self.kernLength = kernLength
        
        # Block 1: Temporal convolution
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength//2), bias=False),
            nn.BatchNorm2d(F1),
        )
        
        # Block 2: Depthwise convolution + Spatial filtering
        self.block2 = nn.Sequential(
            Conv2dWithConstraint(F1, F1*D, (nChan, 1), groups=F1, max_norm=1.0, bias=False),
            nn.BatchNorm2d(F1*D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropoutRate)
        )
        
        # Block 3: Separable convolution
        self.block3 = nn.Sequential(
            nn.Conv2d(F1*D, F1*D, (1, 16), padding=(0, 8), groups=F1*D, bias=False),
            nn.Conv2d(F1*D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropoutRate)
        )
        
        self.feature_size = self._get_conv_output_size()
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            LinearWithConstraint(self.feature_size, nClass, max_norm=0.25),
            nn.LogSoftmax(dim=1)
        )
    
    def _get_conv_output_size(self):
        """Calculate the output size after convolution layers"""
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, self.nChan, self.nTime)
            x = dummy_input
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            return x.numel()
    
    def forward(self, x):
        """
        Forward pass for single frequency band input
        Args:
            x: Input tensor of shape [batch, 1, channels, time]
        Returns:
            output: Log probabilities [batch, nClass]
            features: Extracted features [batch, feature_size]
        """
        # Forward through blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        features = torch.flatten(x, start_dim=1)
        output = self.classifier(x)
        
        return output, features


if __name__ == "__main__":
    # Test EEGNet with multi-frequency bands
    print("Testing EEGNet with 9 frequency bands...")
    net = EEGNet(nChan=22, nTime=1000).cuda()
    summary(net, (9, 22, 1000))
    
    print("\nTesting EEGNet_Original (single frequency band)...")
    net_orig = EEGNet_Original(nChan=22, nTime=1000).cuda()
    summary(net_orig, (1, 22, 1000))


