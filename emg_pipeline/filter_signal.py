# emg_pipeline/filter.py

"""
filter_signal.py

Preprocessing and filtering routines for surface EMG signals.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def _bandpass_filter(signal, fs, lowcut, highcut, order):
    # Design bandpass Butterworth filter and apply it
    nyq = fs / 2
    low = lowcut / nyq
    high = highcut / nyq

    b, a = butter(order, [low, high], btype='bandpass')
    return filtfilt(b, a, signal)


def _notch_filter(signal, fs, notch_freq=60.0, quality_factor=30):
    # Design notch filter and apply it
    nyq = fs / 2
    w0 = notch_freq / nyq
    
    b, a = iirnotch(w0, quality_factor)
    return filtfilt(b, a, signal)


def filter_emg(signal, fs, lowcut=20.0, highcut=450.0, order=4):

    # Apply bandpass and notch filtering to EMG signal
    filtered = _bandpass_filter(signal, fs, lowcut, highcut, order)

    filtered = _notch_filter(filtered, fs)

    return filtered



