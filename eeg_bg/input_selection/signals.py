"""Record-local preprocessing and phase sweep for unprotected phasegated ECMAD."""
from functools import lru_cache

import numpy as np
from scipy.signal import csd, welch, sosfiltfilt, hilbert
from scipy.signal.windows import hann

from eeg_bg.features.band_power import BANDS
from eeg_bg.features.connectivity import _bandpass_sos, build_connectivity_names
from eeg_bg.decomposition.wiener import build_frequency_masks
from .regions import regional_record_mapping


def conditions(cfg):
    yield 'raw', None, 'raw'
    for branch in ('coherent', 'specific', 'combo'):
        for phase in cfg['selection']['phases']:
            tag = 'pi' if phase == np.pi else str(float(phase))
            yield f'{branch}_{tag}', phase, branch


def feature_names(cfg, family):
    channels = cfg['channels']['standard_19']
    if family == 'power':
        return [f'{ch}_{band}_{kind}' for ch in channels for band in BANDS
                for kind in ('relative', 'log10_uv2')]
    return build_connectivity_names(cfg['selection']['pairs'])


def read_raw(path, cfg):
    import mne
    from pathlib import Path

    readers = {'.set': mne.io.read_raw_eeglab, '.edf': mne.io.read_raw_edf,
               '.fif': mne.io.read_raw_fif}
    reader = readers[Path(path).suffix.lower()]
    raw = reader(path, preload=True, verbose='ERROR')
    layout = cfg['channels']['standard_19']
    aliases = cfg['selection'].get('channel_aliases', {})
    if 'regional_groups' in cfg['channels']:
        mapping = regional_record_mapping(layout, raw.ch_names, aliases)
    else:
        present = {name.upper(): name for name in raw.ch_names}
        mapping = {}
        for name in layout:
            source = present.get(name.upper()) or present.get(aliases.get(name, '').upper())
            if source:
                mapping[source] = name
    if len(mapping) < 2:
        raise ValueError(f'Insufficient EEG channels in {path}')
    available = list(mapping.values())
    raw.pick(list(mapping)).reorder_channels(list(mapping)).rename_channels(mapping)
    raw.set_eeg_reference(ref_channels=available, projection=False, verbose='ERROR')
    prep = cfg['preprocessing']
    raw.filter(*prep['bandpass'], method='iir', verbose='ERROR')
    raw.resample(prep['target_sfreq'], verbose='ERROR')
    signal = raw.get_data() * 1e6
    if not np.isfinite(signal).all():
        raise ValueError(f'Nonfinite EEG in {path}')
    return signal, available


def accepted_epochs(data, cfg):
    prep = cfg['preprocessing']
    length = round(prep['epoch_length_sec'] * prep['target_sfreq'])
    count = data.shape[-1] // length
    epochs = data[:, :count*length].reshape(len(data), count, length).transpose(1, 0, 2)
    keep = np.max(np.abs(epochs), axis=(1, 2)) <= prep['artifact_threshold_uv']
    return np.flatnonzero(keep) * length, epochs[keep]


def window_filters(chunk, names, cfg):
    """Welch CSD, target-wise dense solves and Hann coherence shared across phases."""
    params = cfg['wiener']
    if (params['mode'] != 'phasegated' or params['coherent_gate_enabled']
            or params['protected_band_hz'] is not None
            or params['overlap_policy'] != 'coherence_weighted'):
        raise ValueError('This selector requires unprotected phasegated coherence-weighted ECMAD')
    sfreq = cfg['preprocessing']['target_sfreq']
    segment = min(chunk.shape[-1], params['nperseg'])
    spectra = np.fft.rfft(chunk)
    candidates = []
    for group in sorted(cfg['channels']['channel_groups'], key='-'.join):
        if 'regional_groups' in cfg['channels']:
            group = [name for name in group if name in names]
        if len(group) < 2 or not set(group).issubset(names):
            continue
        ids = np.asarray([names.index(name) for name in group])
        data = chunk[ids]
        args = dict(fs=sfreq, nperseg=segment)
        freq, box = csd(data[:, None], data[None, :], window='boxcar', **args)
        _, smooth = csd(data[:, None], data[None, :], window='hann', **args)
        _, mask = build_frequency_masks(freq, params['freq_band'], None)
        auto = smooth[np.arange(len(ids)), np.arange(len(ids))].real
        denom = auto[:, None] * auto[None, :]
        coherence = np.divide(abs(smooth)**2, denom, out=np.zeros_like(denom), where=denom > 0)
        for i, target in enumerate(ids):
            refs = np.flatnonzero(np.arange(len(ids)) != i)
            score = coherence[i, refs][:, mask].max()
            if score < params['coherence_threshold']:
                continue
            matrix = box[refs[:, None], refs].transpose(2, 0, 1).copy()
            diagonal = np.arange(len(refs))
            reg = 1e-4 * np.maximum(matrix[:, diagonal, diagonal].real.mean(1), 1e-30)
            matrix[:, diagonal, diagonal] += reg[:, None]
            try:
                coeff = np.linalg.solve(matrix, box[refs, i].T[..., None])[..., 0].T
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(coeff).all():
                candidates.append((target, score, coeff, abs(np.angle(box[i, refs])), spectra[ids[refs]]))
    return candidates


@lru_cache(maxsize=32)
def interpolation(n_in, n_out):
    x = np.linspace(0, n_in-1, n_out)
    lo = x.astype(int)
    return lo, np.minimum(lo + 1, n_in-1), x-lo


def reconstruct(candidates, shape, phase, magnitude_limit):
    """Overlap-add coherent estimate; ``magnitude_limit=None`` imposes no cap."""
    coherent = np.zeros(shape)
    weights = np.zeros(shape[0])
    for target, score, coeff, angles, spectra in candidates:
        h = coeff * (angles <= phase)
        if magnitude_limit is not None and np.max(abs(h)) > magnitude_limit:
            continue
        lo, hi, fraction = interpolation(h.shape[-1], spectra.shape[-1])
        response = h[:, lo] + fraction * (h[:, hi] - h[:, lo])
        coherent[target] += score * np.fft.irfft((response*spectra).sum(0), n=shape[-1])
        weights[target] += score
    active = weights > 0
    coherent[active] /= weights[active, None]
    return coherent


def block_windows(epochs, starts, names, cfg):
    """Retain only phase-independent window work for this recording."""
    length = epochs.shape[-1]
    hop = length // 2
    blocks = []
    for indices in np.split(np.arange(len(starts)), np.flatnonzero(np.diff(starts) != length)+1):
        block = epochs[indices].transpose(1, 0, 2).reshape(len(names), -1)
        padded = np.pad(block * 1e-6, ((0, 0), (hop, hop)), mode='reflect') * 1e6
        offsets = list(range(0, padded.shape[1]-length+1, hop))
        if offsets[-1] != padded.shape[1]-length:
            offsets.append(padded.shape[1]-length)
        tiles = [(i, window_filters(padded[:, i:i+length], names, cfg)) for i in offsets]
        blocks.append((padded.shape, tiles))
    return blocks


def coherent_epochs(blocks, length, phase, cfg):
    taper = np.hanning(length+2)[1:-1]
    hop = length//2
    output = []
    for shape, tiles in blocks:
        numerator = np.zeros(shape)
        denominator = np.zeros(shape[-1])
        for start, candidates in tiles:
            coherent = reconstruct(candidates, (shape[0], length), phase,
                                   cfg['wiener'].get('filter_magnitude_threshold', 50.0))
            numerator[:, start:start+length] += coherent * taper
            denominator[start:start+length] += taper
        mid = numerator[:, hop:-hop] / denominator[hop:-hop]
        output.append(mid.reshape(shape[0], -1, length).transpose(1, 0, 2))
    return np.concatenate(output)


def extract_features(epochs, names, cfg, families):
    """Vectorize over epochs; feature column order follows feature_names()."""
    sf = cfg['preprocessing']['target_sfreq']
    seg = cfg['selection']['feature_nperseg']
    layout = cfg['channels']['standard_19']
    out = {}
    if 'power' in families:
        freq, psd = welch(epochs, fs=sf, window='boxcar', nperseg=seg)
        def integral(low, high):
            mask = (freq >= low) & (freq <= high)
            return np.trapezoid(psd[..., mask], freq[mask], axis=-1)
        total = integral(0.5, 40)
        powers = np.full((len(epochs), len(layout), len(BANDS), 2), np.nan)
        for j, bounds in enumerate(BANDS.values()):
            value = integral(*bounds)
            pos = [layout.index(name) for name in names]
            powers[:, pos, j, 0] = value / (total + 1e-30)
            powers[:, pos, j, 1] = np.log10(np.maximum(value, 1e-12))
        out['power'] = powers.reshape(len(epochs), -1).astype('float32')
    if 'connectivity' in families:
        pairs = cfg['selection']['pairs']
        result = np.full((len(epochs), len(pairs), len(BANDS), 2), np.nan)
        present = [i for i, (a,b) in enumerate(pairs) if a in names and b in names]
        left = [names.index(pairs[i][0]) for i in present]
        right = [names.index(pairs[i][1]) for i in present]
        frames = np.lib.stride_tricks.sliding_window_view(epochs, seg, axis=-1)[..., ::seg//2, :]
        fft = np.fft.rfft((frames-frames.mean(-1, keepdims=True)) * hann(seg, sym=False))
        power = (abs(fft)**2).mean(-2)
        cross = (fft[:, left] * fft[:, right].conj()).mean(-2)
        coh = abs(cross)**2 / (power[:, left]*power[:, right]+1e-30)
        freq = np.fft.rfftfreq(seg, 1/sf)
        for j, (low, high) in enumerate(BANDS.values()):
            mask = (freq >= low) & (freq <= high)
            filtered = sosfiltfilt(_bandpass_sos(low, high, sf), epochs, axis=-1)
            angles = np.angle(hilbert(filtered, axis=-1))
            plv = abs(np.exp(1j*(angles[:, left]-angles[:, right])).mean(-1))
            energy = power[..., mask].sum(-1)
            valid = (energy[:, left] > 0) & (energy[:, right] > 0)
            result[:, present, j, 0] = np.where(valid, coh[..., mask].mean(-1), np.nan)
            result[:, present, j, 1] = np.where(valid, plv, np.nan)
        out['connectivity'] = result.reshape(len(epochs), -1).astype('float32')
    return out


def recording_features(path, cfg, requests):
    """requests maps candidate names to needed feature families."""
    data, names = read_raw(path, cfg)
    starts, raw = accepted_epochs(data, cfg)
    out = {'starts': starts}
    if not len(starts):
        return out
    specs = list(conditions(cfg))
    blocks = None
    if 'raw' in requests:
        for family, value in extract_features(raw, names, cfg, requests['raw']).items():
            out[f'raw/{family}'] = value
    for phase in cfg['selection']['phases']:
        needs = {key:requests[key] for key, p, _ in specs if p == phase and key in requests}
        if not needs:
            continue
        if blocks is None:
            blocks = block_windows(raw, starts, names, cfg)
        coherent = coherent_epochs(blocks, raw.shape[-1], phase, cfg)
        for key, p, branch in specs:
            if p != phase or branch == 'combo':
                continue
            combo = next(k for k, v, b in specs if v == p and b == 'combo')
            families = set(needs.get(key, ())) | set(needs.get(combo, ()))
            if families:
                wave = coherent if branch == 'coherent' else raw - coherent
                for family, value in extract_features(wave, names, cfg, families).items():
                    out[f'{key}/{family}'] = value
    return out


def bank(features, candidate, family):
    if candidate.startswith('combo_'):
        tag = candidate.removeprefix('combo_')
        return np.concatenate([features[f'{b}_{tag}/{family}'] for b in ('coherent','specific')], axis=1)
    return features[f'{candidate}/{family}']
