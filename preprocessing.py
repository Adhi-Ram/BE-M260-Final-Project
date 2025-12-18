import numpy as np

from emg_pipeline.io_utils import load_emg_csv
from emg_pipeline.filter_signal import filter_emg
from emg_pipeline.detect_spikes import detect_spikes
from emg_pipeline.align_spikes import align_spikes
from emg_pipeline.features import extract_features

from config import DATA_PATH, CHANNEL_IDX, FEATURE_PATH

def run_preprocessing(
    data_path=DATA_PATH,
    channel_idx=CHANNEL_IDX,
    lowcut=20,
    highcut=450,
    order=4,
    k=8.0,
    refractory_ms=2.0,
    pre_ms=3.0,
    post_ms=7.0,
    n_pca=3,
):
    """
    Full preprocessing pipeline:
    load -> filter -> detect spikes -> align -> extract features

    Returns a dict so notebooks can plot any stage
    """
    # Load + select channel
    time, data, fs, n_channels = load_emg_csv(data_path)
    x = data[:, channel_idx]

    # Filter
    xf = filter_emg(x, fs, lowcut=lowcut, highcut=highcut, order=order)

    # Detect spikes + extract waveforms
    spike_idx, waveforms, sigma, thr = detect_spikes(
        xf, fs, k=k, refractory_ms=refractory_ms, pre_ms=pre_ms, post_ms=post_ms
    )

    # Align waveforms
    center_idx = int(round((pre_ms / 1000.0) * fs))
    aligned_waveforms, shifts = align_spikes(waveforms, center_idx=center_idx)

    # Features
    X = extract_features(aligned_waveforms, n_pca=n_pca)

    return {
        "time": time,
        "fs": fs,
        "n_channels": n_channels,
        "raw": x,
        "filtered": xf,
        "spike_idx": spike_idx,
        "waveforms": waveforms,
        "sigma": sigma,
        "threshold": thr,
        "center_idx": center_idx,
        "aligned_waveforms": aligned_waveforms,
        "shifts": shifts,
        "X": X,
        "params": {
            "lowcut": lowcut,
            "highcut": highcut,
            "order": order,
            "k": k,
            "refractory_ms": refractory_ms,
            "pre_ms": pre_ms,
            "post_ms": post_ms,
            "n_pca": n_pca,
        },
    }


def save_feature_matrix(X, feature_path=FEATURE_PATH):
    """Save X to disk as a .npy file."""
    np.save(feature_path, X)