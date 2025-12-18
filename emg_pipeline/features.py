# emg_pipeline/features.py


import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def extract_features(waveforms, n_pca=3):
    W = np.asarray(waveforms)

    # PCA on standardized waveforms
    Wz = StandardScaler().fit_transform(W)
    pca = PCA(n_components=n_pca)
    pca_feats = pca.fit_transform(Wz)  # (N, n_pca)

    # time-domain features
    ptp = np.ptp(W, axis=1).reshape(-1, 1)        # (N, 1)
    energy = np.sum(W ** 2, axis=1).reshape(-1, 1) # (N, 1)

    # concatenate 
    X = np.concatenate([pca_feats, ptp, energy], axis=1)

    # standardize final feature space (recommended before clustering)
    X = StandardScaler().fit_transform(X)

    return X