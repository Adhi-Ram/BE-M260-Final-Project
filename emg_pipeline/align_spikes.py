import numpy as np

def align_spikes(waveforms, center_idx, max_shift=4, search_radius=6, pad_value=0.0):
    # Align spike waveforms to their most negative peak within a search window.
    W = np.asarray(waveforms)
    n_spikes, L = W.shape

    # Initialize aligned waveforms and shifts
    aligned = np.full((n_spikes, L), pad_value, dtype=float)
    shifts = np.zeros(n_spikes, dtype=int)

    # Align each waveform
    for i in range(n_spikes):
        w = W[i]

        left = max(0, center_idx - search_radius)
        right = min(L, center_idx + search_radius + 1)

        local_seg = w[left:right]

        # align to most negative point in the local window
        peak_idx = left + np.argmin(local_seg)

        # compute shift
        shift = center_idx - peak_idx
        if shift > max_shift:
            shift = max_shift
        elif shift < -max_shift:
            shift = -max_shift

        shifts[i] = shift

        # apply shift
        if shift > 0:
            aligned[i, shift:] = w[: L - shift]
        elif shift < 0:
            s = -shift
            aligned[i, : L - s] = w[s:]
        else:
            aligned[i, :] = w

    return aligned, shifts