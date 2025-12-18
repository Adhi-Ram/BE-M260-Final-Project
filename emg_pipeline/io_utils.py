# emg_pipeline/io_utils.py

import numpy as np
import pandas as pd

def load_emg_csv(path):
    df = pd.read_csv(path, header=None)
    time = df.iloc[:, 0].values          # time array
    data = df.iloc[:, 1:].values         # EMG channels
    fs = 2000                            # sampling frequency
    n_channels = data.shape[1]
    return time, data, fs, n_channels

