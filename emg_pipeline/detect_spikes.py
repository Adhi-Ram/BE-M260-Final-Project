# emg_pipeline/detect_spikes.py

"""
detect_spikes.py

Spike (event) detection for EMG signals using NEO + MAD-based thresholding.
"""

import numpy as np


def _estimate_sigma_mad(x):
    """
    Estimate noise standard deviation using Median Absolute Deviation (MAD)
    """
    x = np.asarray(x).ravel()
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return mad / 0.6745


def _to_samples(ms, fs):
    """
    Convert milliseconds to samples
    """
    return int(np.round((ms / 1000.0) * fs))


def _neo(x):
    """
    Nonlinear Energy Operator (NEO)
    """
    x = np.asarray(x)
    y = np.zeros_like(x)
    y[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    return y


def detect_spikes(
    signal,
    fs,
    k=8.0,
    refractory_ms=2.0,
    pre_ms=3.0,
    post_ms=7.0,
):
    """
    Detect spikes in a filtered EMG signal using NEO + MAD thresholding.
    Waveforms are extracted from the original filtered signal.
    """
    x = np.asarray(signal).ravel()
    n = x.size

    # Apply NEO
    neo_x = _neo(x)

    # Noise estimate + threshold (on NEO signal)
    sigma = _estimate_sigma_mad(neo_x)
    threshold = k * sigma

    # Threshold crossings on NEO
    mask = neo_x > threshold
    crossing_idx = np.flatnonzero(mask)

    if crossing_idx.size == 0:
        return (
            np.array([], dtype=int),
            np.empty((0, 0)),
            sigma,
            threshold,
        )

    # Convert ms to samples
    refractory_samp = max(1, _to_samples(refractory_ms, fs))
    pre_samp = max(0, _to_samples(pre_ms, fs))
    post_samp = max(0, _to_samples(post_ms, fs))
    window_len = pre_samp + post_samp + 1

    # Group consecutive crossings into events
    splits = np.where(np.diff(crossing_idx) > 1)[0] + 1
    events = np.split(crossing_idx, splits)

    # Pick strongest NEO peak per event
    candidate_peaks = []
    for ev in events:
        if ev.size == 0:
            continue
        peak = ev[np.argmax(neo_x[ev])]
        candidate_peaks.append(int(peak))

    if not candidate_peaks:
        return (
            np.array([], dtype=int),
            np.empty((0, 0)),
            sigma,
            threshold,
        )

    candidate_peaks = np.array(candidate_peaks, dtype=int)
    candidate_peaks.sort()

    # Enforce refractory period
    spike_idx = [candidate_peaks[0]]
    last = candidate_peaks[0]

    for p in candidate_peaks[1:]:
        if p - last >= refractory_samp:
            spike_idx.append(p)
            last = p
        else:
            # keep event with stronger NEO response
            if neo_x[p] > neo_x[last]:
                spike_idx[-1] = p
                last = p

    spike_idx = np.array(spike_idx, dtype=int)

    # Extract waveforms from original filtered signal
    valid = (spike_idx - pre_samp >= 0) & (spike_idx + post_samp < n)
    spike_idx = spike_idx[valid]

    waveforms = np.zeros((spike_idx.size, window_len))
    for i, p in enumerate(spike_idx):
        waveforms[i, :] = x[p - pre_samp : p + post_samp + 1]

    return spike_idx, waveforms, sigma, threshold