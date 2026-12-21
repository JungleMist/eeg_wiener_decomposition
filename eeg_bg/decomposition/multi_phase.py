"""Phase-independent channel-group Wiener decomposition for several gates.

``decompose_multi`` computes the cross-spectral density and the Wiener solve
once per target and frequency, then applies any number of phase gates to the
same coefficients.  Each returned ``(specific, coherent)`` pair is numerically
identical to ``wiener_phasegated.decompose_epoch`` (the module's contract test
checks bit identity) but the shared work is done once instead of once per gate.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.signal import welch

from .phase_gate import phase_gate_weights
from .wiener import (
    WienerSolveError,
    _max_target_ref_coherence,
    _resolve_channel_index,
    apply_wiener_filter,
    build_frequency_masks,
    estimate_cross_psd,
    filter_magnitude_threshold_from_config,
    nperseg_from_config,
    protected_band_from_config,
    zero_protected_filter_bins,
)


def wiener_config(groups, *, phasegated: bool, sfreq: float,
                  epoch_length_sec: float, nperseg: int | None = None,
                  nperseg_sec: float | None = None,
                  freq_band=(0.5, 40.0), coherence_threshold: float = 0.15,
                  filter_magnitude_threshold: float | None = None) -> dict:
    """Classifier Wiener settings shared by ECMAD and the MWF baseline."""
    if nperseg is None:
        if nperseg_sec is None:
            raise ValueError("nperseg or nperseg_sec must be provided")
        resolved_nperseg = max(1, int(round(float(nperseg_sec) * float(sfreq))))
    else:
        resolved_nperseg = int(nperseg)
    wiener_cfg = {
        "mode": "phasegated" if phasegated else "frequency",
        "nperseg": resolved_nperseg,
        "freq_band": list(freq_band),
        "coherence_threshold": float(coherence_threshold),
        "coherent_gate_enabled": False,
        "protected_band_hz": None,
        "filter_magnitude_threshold": (
            None if filter_magnitude_threshold is None
            else float(filter_magnitude_threshold)
        ),
        "overlap_policy": "coherence_weighted",
    }
    if nperseg_sec is not None:
        wiener_cfg["nperseg_sec"] = float(nperseg_sec)
    return {
        "preprocessing": {"target_sfreq": float(sfreq),
                          "epoch_length_sec": float(epoch_length_sec)},
        "channels": {"channel_groups": [list(group) for group in groups],
                     "passthrough": []},
        "wiener": wiener_cfg,
    }


def _wiener_filter(S: np.ndarray, target_idx: int,
                   reg_factor: float = 1e-4) -> np.ndarray:
    """Per-frequency Wiener coefficients of one target.

    Numerically identical to ``wiener.compute_wiener_filter``; the reference
    block of the cross-PSD matrix is extracted once and the frequency bins are
    solved as one batched LAPACK call instead of a Python loop.
    """
    n_channels, _, n_freqs = S.shape
    ref_indices = [i for i in range(n_channels) if i != target_idx]
    n_ref = len(ref_indices)
    block = S[np.ix_(ref_indices, ref_indices)]
    cross = S[ref_indices, target_idx, :]
    matrices = block.transpose(2, 0, 1)                 # (freq, ref, ref)
    diagonal = np.real(np.diagonal(matrices, axis1=1, axis2=2)).mean(axis=1)
    epsilon = reg_factor * np.maximum(diagonal, 1e-30)
    matrices = matrices + epsilon[:, None, None] * np.eye(n_ref, dtype=complex)
    try:
        solution = np.linalg.solve(matrices, cross.T[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        raise WienerSolveError("Wiener solve failed") from exc
    if not np.all(np.isfinite(solution)):
        raise WienerSolveError("Wiener solve produced non-finite values")
    return solution.T


def decompose_multi(epoch: np.ndarray, ch_names: list[str], cfg: dict,
                    gates: dict) -> dict:
    """Channel-group Wiener decomposition of one epoch for several gates.

    ``gates`` maps a label to a phase-gate threshold in radians (``None`` for
    the ungated frequency mode).  The result for every label is exactly what
    ``wiener.decompose_epoch`` / ``wiener_phasegated.decompose_epoch`` return
    as ``(specific, coherent)``; only the phase-independent work (cross-PSD,
    coherence scores and Wiener solves) is shared between gates.
    """
    if cfg["wiener"].get("coherent_gate_enabled", True):
        raise ValueError("decompose_multi requires coherent_gate_enabled=False")
    if cfg["wiener"].get("overlap_policy", "coherence_weighted") != "coherence_weighted":
        raise ValueError("Only overlap_policy='coherence_weighted' is supported")
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = nperseg_from_config(cfg, sfreq)
    coh_threshold = cfg["wiener"]["coherence_threshold"]
    mag_threshold = filter_magnitude_threshold_from_config(cfg)
    protected_band_hz = protected_band_from_config(cfg)
    n_times = epoch.shape[1]
    freqs, _ = welch(epoch[0], fs=sfreq, nperseg=nperseg, window="boxcar")
    _, freq_mask = build_frequency_masks(freqs, cfg["wiener"]["freq_band"],
                                         protected_band_hz)
    accepted: dict[str, list] = {label: [] for label in gates}
    for group in cfg["channels"]["channel_groups"]:
        try:
            indices = [_resolve_channel_index(ch_names, ch) for ch in group]
        except ValueError:
            continue
        if len(indices) < 2:
            continue
        group_data = epoch[indices]
        _, S = estimate_cross_psd(group_data, sfreq, nperseg)
        for local_idx, global_idx in enumerate(indices):
            score = _max_target_ref_coherence(group_data, local_idx, sfreq,
                                              nperseg, freq_mask)
            if score < coh_threshold:
                continue
            try:
                base = _wiener_filter(S, local_idx)
            except WienerSolveError:
                continue
            for label, phase in gates.items():
                h = base if phase is None else base * phase_gate_weights(
                    S, local_idx, phase)
                h = zero_protected_filter_bins(h, sfreq, protected_band_hz)
                if (mag_threshold is not None and h.size
                        and float(np.max(np.abs(h))) > mag_threshold):
                    continue
                _, coherent = apply_wiener_filter(
                    group_data, h, local_idx, n_times, sfreq=sfreq,
                    protected_band_hz=protected_band_hz)
                accepted[label].append(("-".join(group), global_idx, score, coherent))
    output = {}
    for label in gates:
        specific = epoch.copy()
        coherent = np.zeros_like(epoch)
        by_channel: dict[int, list] = {}
        for pair_key, global_idx, score, candidate in accepted[label]:
            by_channel.setdefault(global_idx, []).append((pair_key, score, candidate))
        for global_idx, candidates in by_channel.items():
            ordered = sorted(candidates, key=lambda item: item[0])
            scores_ = np.array([item[1] for item in ordered], dtype=float)
            weights = (scores_ / scores_.sum() if scores_.sum() > 0
                       else np.full(len(ordered), 1.0 / len(ordered)))
            fused = np.zeros(n_times)
            for weight, (_, _, candidate) in zip(weights, ordered):
                fused = fused + weight * candidate
            coherent[global_idx] = fused
            specific[global_idx] = epoch[global_idx] - fused
        output[label] = (specific, coherent)
    return output


def wiener_continuous_multi(data_v: np.ndarray, ch_names: list[str], cfg: dict,
                            gates: dict) -> dict:
    """Continuous decomposition with 50% Hann-weighted overlap-add.

    ``data_v`` is one recording in volts, as MNE returns it.  The arithmetic
    mirrors ``eeg_bg.preprocessing.continuous.wiener_continuous_raw`` exactly
    (reflect padding, per-window volt conversion, protected-band restoration),
    so each gate reproduces that function bit for bit while the
    phase-independent work is shared.  Returns ``{label: specific}`` in volts;
    the coherent component is ``data_v - specific``.
    """
    local = deepcopy(cfg)
    sfreq = float(local["preprocessing"]["target_sfreq"])
    n_all = data_v.shape[1]
    if n_all < 2:
        raise ValueError("Recording is too short for Wiener processing")
    n_times = min(n_all, max(2, int(round(
        local["preprocessing"]["epoch_length_sec"] * sfreq))))
    local["wiener"]["nperseg"] = min(int(local["wiener"]["nperseg"]), n_times)
    hop = max(1, n_times // 2)
    pad = hop
    padded = np.pad(data_v, ((0, 0), (pad, pad)), mode="reflect")
    starts = list(range(0, padded.shape[1] - n_times + 1, hop))
    last = padded.shape[1] - n_times
    if not starts or starts[-1] != last:
        starts.append(last)
    taper = np.hanning(n_times + 2)[1:-1]
    numerators = {label: np.zeros_like(padded) for label in gates}
    denominator = np.zeros(padded.shape[1], dtype=float)
    for start in starts:
        parts = decompose_multi(padded[:, start:start + n_times] * 1e6, ch_names,
                                local, gates)
        for label, (specific, _) in parts.items():
            numerators[label][:, start:start + n_times] += specific * 1e-6 * taper
        denominator[start:start + n_times] += taper
    protected_band_hz = protected_band_from_config(local)
    protected_mask = None
    if protected_band_hz is not None:
        frequencies = np.fft.rfftfreq(n_all, d=1.0 / sfreq)
        protected_mask = ((frequencies >= protected_band_hz[0])
                          & (frequencies <= protected_band_hz[1]))
    denominator = np.maximum(denominator, np.finfo(float).eps)[pad:pad + n_all]
    output = {}
    for label, numerator in numerators.items():
        specific = numerator[:, pad:pad + n_all] / denominator[None, :]
        if protected_mask is not None:
            coherent_fft = np.fft.rfft(data_v - specific, axis=-1)
            coherent_fft[:, protected_mask] = 0.0
            specific = data_v - np.fft.irfft(coherent_fft, n=n_all, axis=-1)
        output[label] = specific
    return output


def mwf_epoch(epoch_uv: np.ndarray, cfg: dict,
              reg_factor: float = 1e-4) -> tuple[np.ndarray, int]:
    """Exact one-group frequency-mode MWF, batched over target channels.

    One all-channel group means every target has the same reference set; the
    per-target leave-one-out systems are solved in one LAPACK call.  The
    result matches ``wiener.decompose_epoch`` to machine precision.  Returns
    ``(specific, n_channels_with_coherent)``.
    """
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = min(int(cfg["wiener"]["nperseg"]), epoch_uv.shape[1])
    _, cross_psd = estimate_cross_psd(
        np.asarray(epoch_uv, dtype=np.float64), sfreq, nperseg)
    n_channels, n_times = epoch_uv.shape
    n_freqs = cross_psd.shape[2]
    n_ref = n_channels - 1
    matrices = np.empty((n_channels, n_freqs, n_ref, n_ref), dtype=complex)
    right = np.empty((n_channels, n_freqs, n_ref), dtype=complex)
    reference_sets = []
    for target in range(n_channels):
        references = np.r_[0:target, target + 1:n_channels]
        reference_sets.append(references)
        block = cross_psd[np.ix_(references, references)]
        matrices[target] = block.transpose(2, 0, 1)
        right[target] = cross_psd[references, target, :].T
    diagonal = np.real(np.diagonal(matrices, axis1=2, axis2=3)).mean(axis=2)
    epsilon = reg_factor * np.maximum(diagonal, 1e-30)
    matrices = matrices + epsilon[..., None, None] * np.eye(n_ref, dtype=complex)
    flat_matrices = matrices.reshape(-1, n_ref, n_ref)
    flat_right = right.reshape(-1, n_ref)
    try:
        solutions = np.linalg.solve(flat_matrices, flat_right[..., None])[..., 0]
        if not np.isfinite(solutions).all():
            raise np.linalg.LinAlgError("non-finite batched solution")
    except np.linalg.LinAlgError:
        # A single ill-conditioned target must not discard the recording.
        solutions = np.empty_like(flat_right)
        for target in range(n_channels):
            part = slice(target * n_freqs, (target + 1) * n_freqs)
            try:
                solution = np.linalg.solve(
                    flat_matrices[part], flat_right[part][..., None])[..., 0]
            except np.linalg.LinAlgError:
                solution = np.linalg.lstsq(
                    flat_matrices[part], flat_right[part], rcond=None)[0]
            solutions[part] = solution
    filters = np.zeros((n_channels, n_channels, n_freqs), dtype=complex)
    for target, references in enumerate(reference_sets):
        filters[target, references] = solutions[
            target * n_freqs:(target + 1) * n_freqs].T

    n_full = n_times // 2 + 1
    if n_freqs == n_full:
        filters_full = filters
    else:
        welch_bins = np.linspace(0.0, 1.0, n_freqs)
        full_bins = np.linspace(0.0, 1.0, n_full)
        filters_full = np.zeros((n_channels, n_channels, n_full), dtype=complex)
        for target in range(n_channels):
            for reference in range(n_channels):
                if target == reference:
                    continue
                filters_full[target, reference].real = np.interp(
                    full_bins, welch_bins, filters[target, reference].real)
                filters_full[target, reference].imag = np.interp(
                    full_bins, welch_bins, filters[target, reference].imag)
    protected = protected_band_from_config(cfg)
    coherent_fft = np.einsum(
        "trf,rf->tf", filters_full, np.fft.rfft(epoch_uv, axis=-1))
    if protected is not None:
        full_freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
        mask = (full_freqs >= protected[0]) & (full_freqs <= protected[1])
        coherent_fft[:, mask] = 0.0
    coherent = np.fft.irfft(coherent_fft, n=n_times, axis=-1)
    return (epoch_uv - coherent).astype(np.float32), int(
        np.count_nonzero(np.any(coherent != 0, axis=1)))


def ecmad_overlap_save_multi(
    data: np.ndarray,
    ch_names: list[str],
    cfg: dict,
    gates: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Continuous ECMAD decomposition using origin/ecmad overlap-save + Hann cross-fade.

    Mirrors ``scripts/ECMAD.py`` (epoch blocking, extended window by
    ``half = min(nperseg // 2, n_times)``, raised-cosine cross-fade over the
    boundary overlap) while sharing cross-PSD and Wiener solves across gates.
    When ``n_total > n_times`` and ``n_total % n_times != 0``, reflect-pads the
    tail to a full epoch multiple so every input sample is retained, then crops
    back to ``n_total``.  Returns ``{label: (specific, coherent)}`` in the same
    unit as ``data``.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (n_channels, n_times) array, got shape {arr.shape}")
    n_ch, n_total = arr.shape
    if n_total < 2:
        raise ValueError("Recording is too short for Wiener processing")

    local = deepcopy(cfg)
    sfreq = float(local["preprocessing"]["target_sfreq"])
    n_times = max(2, int(round(float(local["preprocessing"]["epoch_length_sec"]) * sfreq)))
    nperseg = nperseg_from_config(local, sfreq)

    if n_total <= n_times:
        local["wiener"]["nperseg"] = min(nperseg, n_total)
        local["wiener"].pop("nperseg_sec", None)
        return decompose_multi(arr, ch_names, local, gates)

    rem = n_total % n_times
    pad_right = (n_times - rem) % n_times
    padded = (
        np.pad(arr, ((0, 0), (0, pad_right)), mode="reflect")
        if pad_right > 0
        else arr
    )
    padded_total = padded.shape[1]
    n_epochs = padded_total // n_times
    epochs = [padded[:, i * n_times:(i + 1) * n_times] for i in range(n_epochs)]

    eff_nperseg = min(nperseg, n_times)
    local["wiener"]["nperseg"] = eff_nperseg
    local["wiener"].pop("nperseg_sec", None)
    half = min(eff_nperseg // 2, n_times)

    coh_blocks: dict = {label: [] for label in gates}
    for i, epoch in enumerate(epochs):
        parts = []
        if i > 0 and half > 0:
            parts.append(epochs[i - 1][:, -half:])
        parts.append(epoch)
        if i < n_epochs - 1 and half > 0:
            parts.append(epochs[i + 1][:, :half])
        ext = np.concatenate(parts, axis=1) if len(parts) > 1 else epoch
        lead_len = half if (i > 0 and half > 0) else 0
        out_len = n_times + (half if i < n_epochs - 1 else 0)
        decomposed = decompose_multi(ext, ch_names, local, gates)
        for label in gates:
            coh_blocks[label].append(
                decomposed[label][1][:, lead_len:lead_len + out_len]
            )

    output: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label in gates:
        coherent_cont = np.zeros((n_ch, padded_total), dtype=np.float64)
        blocks = coh_blocks[label]
        coherent_cont[:, :n_times] = blocks[0][:, :n_times]
        for b in range(1, n_epochs):
            start = b * n_times
            prev_blk = blocks[b - 1]
            cur_blk = blocks[b]
            ov = min(half, padded_total - start)
            if ov > 0:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov)))
                coherent_cont[:, start:start + ov] = (
                    (1.0 - ramp) * prev_blk[:, n_times:n_times + ov]
                    + ramp * cur_blk[:, :ov]
                )
            coherent_cont[:, start + ov:start + n_times] = cur_blk[:, ov:n_times]
        coherent = coherent_cont[:, :n_total]
        specific = arr - coherent
        output[label] = (specific, coherent)
    return output


def ecmad_overlap_save_epoch_runs(
    epochs: np.ndarray,
    starts: np.ndarray,
    step: int,
    ch_names: list[str],
    cfg: dict,
    gates: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Apply ``ecmad_overlap_save_multi`` per contiguous run of fixed-size epochs.

    Adjacent epochs whose ``starts`` differ by ``step`` are concatenated into a
    single continuous segment for overlap-save + Hann cross-fade, while gaps
    (e.g. rejected windows or seizure buffers) are never stitched together.
    """
    epochs_arr = np.asarray(epochs)
    if epochs_arr.ndim != 3:
        raise ValueError(f"Expected 3D (n_win, n_ch, n_samples) array, got {epochs_arr.shape}")
    n_win, n_ch, epoch_samples = epochs_arr.shape
    if n_win == 0:
        return {
            label: (
                np.empty_like(epochs_arr, dtype=np.float32),
                np.empty_like(epochs_arr, dtype=np.float32),
            )
            for label in gates
        }

    starts_arr = np.asarray(starts, dtype=np.int64)
    if starts_arr.shape != (n_win,):
        raise ValueError(f"starts shape {starts_arr.shape} does not match n_win={n_win}")

    breaks = np.flatnonzero(np.diff(starts_arr) != step) + 1
    boundaries = [0, *breaks.tolist(), n_win]

    specific_out = {
        label: np.empty((n_win, n_ch, epoch_samples), dtype=np.float32)
        for label in gates
    }
    coherent_out = {
        label: np.empty((n_win, n_ch, epoch_samples), dtype=np.float32)
        for label in gates
    }
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        k = b - a
        block = (
            np.ascontiguousarray(epochs_arr[a:b], dtype=np.float64)
            .transpose(1, 0, 2)
            .reshape(n_ch, k * epoch_samples)
        )
        parts = ecmad_overlap_save_multi(block, ch_names, cfg, gates)
        for label, (spec, coh) in parts.items():
            specific_out[label][a:b] = (
                spec.reshape(n_ch, k, epoch_samples).transpose(1, 0, 2).astype(np.float32)
            )
            coherent_out[label][a:b] = (
                coh.reshape(n_ch, k, epoch_samples).transpose(1, 0, 2).astype(np.float32)
            )
    return {label: (specific_out[label], coherent_out[label]) for label in gates}
