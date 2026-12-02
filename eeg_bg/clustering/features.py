"""Frequency-domain and connectivity features for TDbrain ECMAD clustering.

All feature extraction is deliberately condition-agnostic: the same channels,
filtering, epoching and artifact mask are applied to Raw, specific and coherent
signals.  Only the signal transformation differs across conditions.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy.signal import get_window

# The 22-channel montage requested for the TDbrain clustering experiment.
CHANNELS_22 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "T7", "C3", "Cz", "CP3", "FC4", "T8", "C4", "CPz", "CP4",
    "P3", "P4", "Pz", "O1", "O2",
]

BANDS = OrderedDict(
    [
        ("delta", (1.0, 4.0)),
        ("theta", (4.0, 8.0)),
        ("alpha", (8.0, 13.0)),
        ("beta", (13.0, 30.0)),
        ("gamma", (30.0, 45.0)),
    ]
)

_TOTAL_BAND = (1.0, 45.0)


def _band_masks(freqs: np.ndarray) -> dict[str, np.ndarray]:
    return OrderedDict(
        (name, (freqs >= lo) & (freqs < hi)) for name, (lo, hi) in BANDS.items()
    )


def summarize_spectrum(
    psd: np.ndarray,
    freqs: np.ndarray,
    total_band: tuple[float, float] = _TOTAL_BAND,
) -> dict[str, np.ndarray]:
    """Summarize a Welch PSD array.

    Parameters
    ----------
    psd : ndarray, shape (..., n_channels, n_freqs)
    freqs : ndarray, shape (n_freqs,)

    Returns
    -------
    dict with ``log_power`` (..., n_channels, n_bands), ``rel_power`` (same),
    ``entropy`` (..., n_channels) and ``median_freq`` (..., n_channels).
    """
    total_mask = (freqs >= total_band[0]) & (freqs < total_band[1])
    total_power = np.trapezoid(psd[..., total_mask], freqs[total_mask], axis=-1)

    band_powers = []
    for mask in _band_masks(freqs).values():
        band_powers.append(
            np.trapezoid(psd[..., mask], freqs[mask], axis=-1)
        )
    band_power = np.stack(band_powers, axis=-1)
    rel_power = band_power / (total_power[..., None] + 1e-12)
    log_power = np.log10(band_power + 1e-12)

    total_psd = psd[..., total_mask]
    prob = total_psd / (total_psd.sum(axis=-1, keepdims=True) + 1e-12)
    entropy = -np.sum(prob * np.log(prob + 1e-12), axis=-1) / np.log(
        max(int(total_mask.sum()), 2)
    )

    cumulative = np.cumsum(prob, axis=-1)
    median_idx = np.argmax(cumulative >= 0.5, axis=-1)
    median_freq = freqs[total_mask][median_idx]

    return {
        "log_power": log_power,
        "rel_power": rel_power,
        "entropy": entropy,
        "median_freq": median_freq,
    }


def _epoch_csd(
    epoch: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment-wise cross-spectral matrices for one epoch.

    Returns
    -------
    s_mean : complex ndarray (n_channels, n_channels, n_freqs)
        Mean cross-spectrum across segments.
    im_segments : ndarray (n_segments, n_channels, n_channels, n_freqs)
        Imaginary part of each segment cross-spectrum (used for wPLI).
    freqs : ndarray (n_freqs,)
    """
    n_channels, n_times = epoch.shape
    step = nperseg - noverlap
    starts = np.arange(0, n_times - nperseg + 1, step)
    if starts.size == 0:
        raise ValueError("epoch shorter than nperseg")
    segments = np.stack(
        [epoch[:, start : start + nperseg] for start in starts], axis=0
    )
    segments = segments - segments.mean(axis=-1, keepdims=True)
    window = get_window("hann", nperseg)
    segments = segments * window[None, None, :]
    spectra = np.fft.rfft(segments, axis=-1)
    # spectra: (n_segments, n_channels, n_freqs)
    cross = spectra[:, :, None, :] * np.conj(spectra[:, None, :, :])
    s_mean = cross.mean(axis=0)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / sfreq)
    return s_mean, np.imag(cross), freqs


def epoch_connectivity(
    epochs: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-epoch coherence and weighted phase-lag index.

    Parameters
    ----------
    epochs : ndarray (n_epochs, n_channels, n_times)

    Returns
    -------
    coherence : ndarray (n_epochs, n_pairs, n_bands)
    wpli : ndarray (n_epochs, n_pairs, n_bands)
    freqs : ndarray (n_freqs,)
    """
    n_channels = epochs.shape[1]
    pairs_i, pairs_j = np.triu_indices(n_channels, k=1)
    coherence_epochs = []
    wpli_epochs = []
    freqs = None
    for epoch in epochs:
        s_mean, im_segments, freqs = _epoch_csd(
            epoch, sfreq, nperseg, noverlap
        )
        auto = np.real(s_mean[np.arange(n_channels), np.arange(n_channels), :])
        denom = auto[pairs_i] * auto[pairs_j] + 1e-12
        coh_freq = (
            np.abs(s_mean[pairs_i, pairs_j, :]) ** 2 / denom
        )  # (n_pairs, n_freqs)
        im_mean = im_segments.mean(axis=0)[pairs_i, pairs_j, :]
        im_abs_mean = np.abs(im_segments).mean(axis=0)[pairs_i, pairs_j, :]
        wpli_freq = np.abs(im_mean) / (im_abs_mean + 1e-12)
        coherence_epochs.append(coh_freq)
        wpli_epochs.append(wpli_freq)

    masks = _band_masks(freqs)
    coherence = np.stack(
        [np.stack([c[:, m].mean(axis=-1) for m in masks.values()], axis=-1)
         for c in coherence_epochs],
        axis=0,
    )
    wpli = np.stack(
        [np.stack([w[:, m].mean(axis=-1) for m in masks.values()], axis=-1)
         for w in wpli_epochs],
        axis=0,
    )
    return coherence, wpli, freqs


def frequency_feature_names(
    channels: list[str] | None = None,
    bands: dict[str, tuple[float, float]] | None = None,
) -> list[str]:
    channels = channels or CHANNELS_22
    bands = bands or BANDS
    names = []
    for channel in channels:
        for band in bands:
            names.append(f"freq_{channel}_{band}_logpow")
        for band in bands:
            names.append(f"freq_{channel}_{band}_relpow")
        names.append(f"freq_{channel}_entropy")
        names.append(f"freq_{channel}_median_freq")
    return names


def connectivity_feature_names(
    channels: list[str] | None = None,
    bands: dict[str, tuple[float, float]] | None = None,
) -> list[str]:
    channels = channels or CHANNELS_22
    bands = bands or BANDS
    names = []
    for i in range(len(channels)):
        for j in range(i + 1, len(channels)):
            for band in bands:
                names.append(f"conn_{channels[i]}-{channels[j]}_{band}_coh")
                names.append(f"conn_{channels[i]}-{channels[j]}_{band}_wpli")
    return names


FREQUENCY_NAMES = frequency_feature_names()
CONNECTIVITY_NAMES = connectivity_feature_names()
FEATURE_NAMES = FREQUENCY_NAMES + CONNECTIVITY_NAMES
BLOCK_SLICES = {
    "frequency": (0, len(FREQUENCY_NAMES)),
    "connectivity": (len(FREQUENCY_NAMES), len(FEATURE_NAMES)),
}


def build_feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def _frequency_block(
    epochs: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
) -> np.ndarray:
    from scipy.signal import welch

    freqs, psd = welch(
        epochs,
        fs=sfreq,
        nperseg=nperseg,
        noverlap=noverlap,
        axis=-1,
        detrend="constant",
        scaling="density",
    )
    summary = summarize_spectrum(psd, freqs)
    # (n_epochs, n_channels, 5) each; concatenate per channel
    parts = [
        summary["log_power"],
        summary["rel_power"],
        summary["entropy"][..., None],
        summary["median_freq"][..., None],
    ]
    features = np.concatenate(parts, axis=-1)  # (n_epochs, n_ch, 12)
    features = features.mean(axis=0)  # (n_ch, 12)
    return features.reshape(-1)


def _connectivity_block(
    epochs: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
) -> np.ndarray:
    coherence, wpli, _ = epoch_connectivity(epochs, sfreq, nperseg, noverlap)
    # (n_epochs, n_pairs, n_bands) -> mean over epochs
    coherence = coherence.mean(axis=0)  # (n_pairs, n_bands)
    wpli = wpli.mean(axis=0)
    stacked = np.stack([coherence, wpli], axis=-1)  # (n_pairs, n_bands, 2)
    return stacked.reshape(-1)


def extract_epoch_features(
    epochs: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
) -> np.ndarray:
    """Extract the 2,574-dimensional feature vector from (n_epochs, n_ch, n_t) data."""
    freq = _frequency_block(epochs, sfreq, nperseg, noverlap)
    conn = _connectivity_block(epochs, sfreq, nperseg, noverlap)
    return np.concatenate([freq, conn])


def extract_recording_features(
    signals: dict[str, np.ndarray],
    sfreq: float,
    epoch_samples: int,
    artifact_threshold_uv: float,
    min_good_epochs: int,
    nperseg: int,
    noverlap: int,
) -> dict:
    """Extract features for all conditions of one recording.

    Parameters
    ----------
    signals : mapping condition name -> (n_channels, n_times) array in µV.
        Keys must include ``"raw"``.  All arrays must share the same channel
        order and length.
    """
    if "raw" not in signals:
        raise ValueError("signals must contain a 'raw' entry")
    n_times = min(arr.shape[1] for arr in signals.values())
    n_epochs = n_times // epoch_samples
    if n_epochs < 1:
        raise ValueError("recording shorter than one epoch")
    n_times = n_epochs * epoch_samples

    def to_epochs(arr: np.ndarray) -> np.ndarray:
        return (
            arr[:, :n_times]
            .reshape(arr.shape[0], n_epochs, epoch_samples)
            .transpose(1, 0, 2)
        )

    raw_epochs = to_epochs(signals["raw"])
    bad_epochs = np.abs(raw_epochs).max(axis=(1, 2)) > artifact_threshold_uv
    good_epochs = ~bad_epochs
    n_good = int(good_epochs.sum())
    use_good = n_good >= min_good_epochs

    out: dict[str, np.ndarray] = {}
    for name, arr in signals.items():
        epochs = to_epochs(arr)
        all_features = extract_epoch_features(
            epochs, sfreq, nperseg, noverlap
        )
        out[f"{name}__all"] = all_features.astype(np.float32)
        if use_good:
            out[f"{name}__good"] = extract_epoch_features(
                epochs[good_epochs], sfreq, nperseg, noverlap
            ).astype(np.float32)
        else:
            out[f"{name}__good"] = np.full(
                all_features.shape, np.nan, dtype=np.float32
            )
    out["bad_epochs"] = bad_epochs
    out["n_epochs"] = np.array(n_epochs, dtype=np.int16)
    out["n_good"] = np.array(n_good, dtype=np.int16)
    out["use_good"] = np.array(use_good, dtype=bool)
    return out
