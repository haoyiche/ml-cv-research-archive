#!/usr/bin/env python
# coding: utf-8
"""
Helper transforms to modify the EEG data at runtime.
@author: Ravikiran Mane
"""
import copy
import numpy as np
import scipy.signal as signal
import torch

class Compose(object):
    """Composes several transforms together.

    Args:
        transforms (list of ``Transform`` objects): list of transforms to compose.

    Example:
        >>> transforms.Compose([
        >>>     transforms.CenterCrop(10),
        >>>     transforms.ToTensor(),
        >>> ])
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += '    {0}'.format(t)
        format_string += '\n)'
        return format_string

class ChangeSampleClass(object):
    """
    Change the label of the the sample.
    fromClass and toClass are the list where samples with labels in fromClass
    will be changed to have corresponding labels in toClass.
    """

    def __init__(self, fromClass, toClass):
        self.fromClass = fromClass
        self.toClass = toClass

    def __call__(self, data):

        if data['label'] in self.fromClass:
            data['label'] = self.toClass[self.fromClass.index(data['label'])]

        return data

class SelectTimeRange(object):
    """
    Select Partial time range from the trial.
    time range should be specified as a 2 element list with [nStart, nStop] (both points included)
    tAxis : the time axis.  by default its tAxis = 1 (the columns are considered time)
    """

    def __init__(self, tRange, tAxis = 1):
        self.tRange = range(tRange[0], tRange[1])
        self.tAxis = tAxis

    def __call__(self, data1):

        data = copy.deepcopy(data1)
        data['data'] = np.take(data['data'], self.tRange, axis= self.tAxis)
        return data

class filterBank(object):
    
    """
    filter the given signal in the specific bands using cheby2 iir filtering.
    If only one filter is specified then it acts as a simple filter and returns 2d matrix
    Else, the output will be 3d with the filtered signals appended in the third dimension.
    axis is the time dimension along which the filtering will be applied
    """

    def __init__(self, filtBank, fs, filtAllowance=2, axis=1, filtType='filter'):
        self.filtBank = filtBank
        self.fs = fs
        self.filtAllowance =filtAllowance
        self.axis = axis
        self.filtType=filtType

    def bandpassFilter(self, data, bandFiltCutF,  fs, filtAllowance=2, axis=1, filtType='filter'):
        """
         Filter a signal using cheby2 iir filtering.

        Parameters
        ----------
        data: 2d/ 3d np array
            trial x channels x time
        bandFiltCutF: two element list containing the low and high cut off frequency in hertz.
            if any value is specified as None then only one sided filtering will be performed
        fs: sampling frequency
        filtAllowance: transition bandwidth in hertz
        filtType: string, available options are 'filtfilt' and 'filter'

        Returns
        -------
        dataOut: 2d/ 3d np array after filtering
            Data after applying bandpass filter.
        """
        aStop = 30 # stopband attenuation
        aPass = 3 # passband attenuation
        nFreq= fs/2 # Nyquist frequency
        
        if (bandFiltCutF[0] == 0 or bandFiltCutF[0] is None) and (bandFiltCutF[1] == None or bandFiltCutF[1] >= fs / 2.0):
            # no filter
            print("Not doing any filtering. Invalid cut-off specifications")
            return data
        
        elif bandFiltCutF[0] == 0 or bandFiltCutF[0] is None:
            # low-pass filter
            print("Using lowpass filter since low cut hz is 0 or None")
            fPass =  bandFiltCutF[1]/ nFreq
            fStop =  (bandFiltCutF[1]+filtAllowance)/ nFreq
            # find the order
            [N, ws] = signal.cheb2ord(fPass, fStop, aPass, aStop)
            b, a = signal.cheby2(N, aStop, fStop, 'lowpass')
        
        elif (bandFiltCutF[1] is None) or (bandFiltCutF[1] == fs / 2.0):
            # high-pass filter
            print("Using highpass filter since high cut hz is None or nyquist freq")
            fPass =  bandFiltCutF[0]/ nFreq
            fStop =  (bandFiltCutF[0]-filtAllowance)/ nFreq
            # find the order
            [N, ws] = signal.cheb2ord(fPass, fStop, aPass, aStop)
            b, a = signal.cheby2(N, aStop, fStop, 'highpass')
        
        else:
            # band-pass filter
            # print("Using bandpass filter")
            fPass =  (np.array(bandFiltCutF)/ nFreq).tolist()
            fStop =  [(bandFiltCutF[0]-filtAllowance)/ nFreq, (bandFiltCutF[1]+filtAllowance)/ nFreq]
            # find the order
            [N, ws] = signal.cheb2ord(fPass, fStop, aPass, aStop)
            b, a = signal.cheby2(N, aStop, fStop, 'bandpass')

        if filtType == 'filtfilt':
            dataOut = signal.filtfilt(b, a, data, axis=axis)
        else:
            dataOut = signal.lfilter(b, a, data, axis=axis)
        return dataOut

    def __call__(self, data1):

        data = copy.deepcopy(data1)
        d = data['data']

        # initialize output
        out  = np.zeros([*d.shape, len(self.filtBank)])

        # repetitively filter the data.
        for i, filtBand in enumerate(self.filtBank):
            out[:,:,i] = self.bandpassFilter(d, filtBand, self.fs, self.filtAllowance,
                    self.axis, self.filtType)

        # remove any redundant 3rd dimension
        if len(self.filtBank) <= 1:
            out =np.squeeze(out, axis = 2)

        data['data'] = torch.from_numpy(out).float()
        return data

class filterBankFIR(object):
    """
    filter the given trial in the specific bands.
    If only one filter is specified then it acts as a simple filter and returns 2d matrix
    Else, the output will be 3d with the filtered signals appended in the third dimension.
    axis is the time dimension along which the filtering will be applied
    """

    def __init__(self, filtBank, fs, filtOrder=10, axis=1, filtType='filtfilt'):
        self.filtBank = filtBank
        self.fs = fs
        self.filtOrder = filtOrder
        self.axis = axis
        self.filtType=filtType

    def bandpassFilter(self, data, bandFiltCutF, fs, filtOrder=50, axis=1, filtType='filter'):
        """
         Bandpass signal applying FIR filter of given order.

        Parameters
        ----------
        data: 2d/ 3d np array
            trial x channels x time
        bandFiltCutF: two element list containing the low and high cut off frequency.
            if any value is specified as None then only one sided filtering will be performed
        fs: sampling frequency
        filtOrder: order of the filter
        filtType: string, available options are 'filtfilt' and 'filter'

        Returns
        -------
        dataOut: 2d/ 3d np array after filtering
            Data after applying bandpass filter.
        """
        # being FIR filter the a will be [1]
        a = [1]

        if (bandFiltCutF[0] == 0 or bandFiltCutF[0] is None) and (bandFiltCutF[1] == None or bandFiltCutF[1] == fs / 2.0):
            # no filter
            print("Not doing any filtering. Invalid cut-off specifications")
            return data
        elif bandFiltCutF[0] == 0 or bandFiltCutF[0] is None:
            # low-pass filter
            print("Using lowpass filter since low cut hz is 0 or None")
            h = signal.firwin(numtaps = filtOrder+1,
                                 cutoff = bandFiltCutF[1], pass_zero="lowpass", fs = fs)
        elif (bandFiltCutF[1] is None) or (bandFiltCutF[1] == fs / 2.0):
            # high-pass filter
            print("Using highpass filter since high cut hz is None or nyquist freq")
            h = signal.firwin(numtaps = filtOrder+1,
                              cutoff = bandFiltCutF[0], pass_zero="highpass", fs = fs)
        else:
            h = signal.firwin(numtaps = filtOrder+1,
                                 cutoff = bandFiltCutF, pass_zero="bandpass", fs = fs)

        if filtType == 'filtfilt':
            dataOut = signal.filtfilt(h, a, data, axis=axis)
        else:
            dataOut = signal.lfilter(h, a, data, axis=axis)
        return dataOut

    def __call__(self, data1):

        data = copy.deepcopy(data1)
        d = data['data']

        # initialize output
        out  = np.zeros([*d.shape, len(self.filtBank)])

        # check if the filter order is less than number of samples in
        # the data else set the order to nsample
        if self.filtOrder > d.shape[self.axis]:
            self.filtOrder = self.axis

        # repetitively filter the data.
        for i, filtBand in enumerate(self.filtBank):
            out[:,:,i] = self.bandpassFilter(d, filtBand, self.fs, self.filtOrder,
                    self.axis, self.filtType)

        # remove any redundant 3rd dimension
        if len(self.filtBank) <= 1:
            out =np.squeeze(out, axis = 2)

        data['data'] = torch.from_numpy(out).float()
        return data


class ZScorePerTrial(object):
    """
    Per-trial z-score normalization along time for each channel (and band if present).
    Expects data['data'] shape: [channels, time] or [channels, time, bands].
    """
    def __init__(self, eps=1e-8):
        self.eps = eps

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        x = data['data']
        # numpy array expected
        if isinstance(x, torch.Tensor):
            x = x.numpy()

        if x.ndim == 2:  # [C, T]
            mean = x.mean(axis=1, keepdims=True)
            std = x.std(axis=1, keepdims=True)
            x = (x - mean) / (std + self.eps)
        elif x.ndim == 3:  # [C, T, B]
            mean = x.mean(axis=1, keepdims=True)
            std = x.std(axis=1, keepdims=True)
            x = (x - mean) / (std + self.eps)
        else:
            return data

        data['data'] = x
        return data

class ZScorePerSession(object):
    """
    Per-session z-score: requires 'session' in sample, keeps running mean/std per session id.
    """
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.stats = {}  # session -> {'mean': ndarray, 'std': ndarray, 'n': int}

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        sess = data.get('session', None)
        x = data['data']
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        if x.ndim not in (2,3):
            data['data'] = x
            return data
        # compute per-channel mean/std over time (and bands if present)
        if x.ndim == 2:
            mean = x.mean(axis=1, keepdims=True)
            std = x.std(axis=1, keepdims=True)
        else:  # [C, T, B]
            mean = x.mean(axis=1, keepdims=True)
            std = x.std(axis=1, keepdims=True)
        if sess is not None:
            if sess not in self.stats:
                self.stats[sess] = {'mean': mean.copy(), 'std': std.copy(), 'n': 1}
            else:
                st = self.stats[sess]
                st['mean'] = 0.9 * st['mean'] + 0.1 * mean
                st['std'] = 0.9 * st['std'] + 0.1 * std
                st['n'] += 1
            mean = self.stats[sess]['mean']
            std = self.stats[sess]['std']
        x = (x - mean) / (std + self.eps)
        data['data'] = x
        return data

class ZScoreFixed(object):
    """
    使用固定的 mean/std 做 z-score。mean/std 需与数据形状可广播。
    适用形状: [C, T] 或 [C, T, B]
    """
    def __init__(self, mean, std, eps=1e-8):
        self.mean = mean
        self.std = std
        self.eps = eps

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        x = data['data']
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        data['data'] = (x - self.mean) / (self.std + self.eps)
        return data

class AdditiveGaussianNoise(object):
    """对数据添加零均值高斯噪声。"""
    def __init__(self, sigma=0.03):
        self.sigma = float(sigma)

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        x = data['data']
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        noise = np.random.randn(*x.shape).astype(x.dtype) * self.sigma
        data['data'] = x + noise
        return data

class RandomTimeShift(object):
    """在时间维进行随机平移(循环移位)。"""
    def __init__(self, max_shift=25):
        self.max_shift = int(max_shift)

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        x = data['data']
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        if x.ndim == 2:  # [C, T]
            shift = np.random.randint(-self.max_shift, self.max_shift + 1)
            x = np.roll(x, shift, axis=1)
        elif x.ndim == 3:  # [C, T, B]
            shift = np.random.randint(-self.max_shift, self.max_shift + 1)
            x = np.roll(x, shift, axis=1)
        data['data'] = x
        return data

class RandomChannelDropout(object):
    """随机丢弃部分通道(置零)，模拟通道噪声/失真。"""
    def __init__(self, p=0.1):
        self.p = float(p)

    def __call__(self, data1):
        data = copy.deepcopy(data1)
        x = data['data']
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        if x.ndim in (2, 3):  # [C, T] or [C, T, B]
            num_channels = x.shape[0]
            drop_mask = (np.random.rand(num_channels) < self.p)
            if drop_mask.any():
                if x.ndim == 2:
                    x[drop_mask, :] = 0
                else:
                    x[drop_mask, :, :] = 0
        data['data'] = x
        return data

