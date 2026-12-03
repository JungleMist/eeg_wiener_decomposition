"""Standalone BIDS/Excel metadata loader, EC/EO span parser, ECMAD processor, and caching."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import butter, csd, hilbert, sosfiltfilt, welch
from scipy.signal.windows import hann
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from eeg_bg.decomposition.wiener import build_frequency_masks
from eeg_bg.features.band_power import BANDS
from eeg_bg.features.connectivity import build_connectivity_names

STANDARD_19 = [
    "FP1", "FP2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
CHANNEL_GROUPS = [
    ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"],
    ["F3", "T3", "C3", "Cz", "T5", "P3"],
    ["F4", "T4", "C4", "T6", "P4"],
    ["P3", "P4", "Pz", "O1", "O2"],
]
PAIRS = [
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"),
    ("T3", "T4"), ("T5", "T6"), ("P3", "P4"), ("O1", "O2"),
]
PHASES = [0.02, 0.05, 0.1, 0.3, 0.5, 1.0, float(np.pi)]
PHASE_TAGS = ["0.02", "0.05", "0.1", "0.3", "0.5", "1.0", "pi"]
PHASE_MAP = dict(zip(PHASE_TAGS, PHASES))

BANDPASS = (0.5, 40.0)
TARGET_SFREQ = 125
ARTIFACT_THRESHOLD_UV = 200.0
WHOLE_EPOCH_SEC = 20.0
STATE_EPOCH_SEC = 10.0
WIENER_NPERSEG = 500
WIENER_COH_THRESHOLD = 0.15
WIENER_MAG_THRESHOLD = 50.0
WIENER_FREQ_BAND = (0.5, 40.0)
FEATURE_NPERSEG = 250

EC_TRIGGERS = frozenset({1, 3, 5, 11, 13, 15})
EO_TRIGGERS = frozenset({2, 4, 6, 12, 14, 16})
CACHE_SCHEMA_VERSION = "ds003478_further_v1"


@contextmanager
def atomic_open(path: Path, mode: str = "wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            yield tmp
            tmp.flush()
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


def write_json(path: Path, payload: dict | list) -> None:
    with atomic_open(path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    with atomic_open(path, "w") as handle:
        frame.to_csv(handle, index=False)


def feature_names(family: str) -> list[str]:
    if family == "power":
        return [
            f"{ch}_{band}_{kind}"
            for ch in STANDARD_19
            for band in BANDS
            for kind in ("relative", "log10_uv2")
        ]
    if family == "connectivity":
        return build_connectivity_names(PAIRS)
    raise ValueError(f"Unknown feature family: {family}")


def parse_xlsx_sheet1(xlsx_path: Path) -> pd.DataFrame:
    """Parse Data_4_Import_REST.xlsx strictly by XML column letters (no openpyxl required)."""
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(xlsx_path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root:
                shared_strings.append(
                    "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t"))
                )
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        parsed_rows: list[dict[str, str | None]] = []
        for row in sheet.iter(f"{ns_main}row"):
            cell_map: dict[str, str | None] = {}
            for cell in row:
                ref = cell.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                if not col:
                    continue
                ctype = cell.attrib.get("t")
                val_node = cell.find(f"{ns_main}v")
                val = val_node.text if val_node is not None else None
                if ctype == "s" and val is not None:
                    val = shared_strings[int(val)]
                elif ctype == "inlineStr":
                    is_node = cell.find(f"{ns_main}is")
                    val = (
                        "".join(t.text or "" for t in is_node.iter() if t.tag.endswith("}t"))
                        if is_node is not None
                        else None
                    )
                cell_map[col] = val
            if cell_map:
                parsed_rows.append(cell_map)
    if not parsed_rows:
        raise ValueError(f"Empty worksheet in {xlsx_path}")
    header = {col: str(name).strip() for col, name in parsed_rows[0].items() if name is not None}
    records = []
    for row in parsed_rows[1:]:
        records.append({header[col]: row.get(col) for col in header})
    frame = pd.DataFrame(records)
    for col in ("id", "MDD", "HamD", "sex", "age", "BDI", "BDI_Anh", "BDI_Mel", "TAI"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def load_cohort_metadata(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load participants.tsv + Excel subscales and construct canonical splits."""
    data_root = data_root.expanduser().resolve()
    pts = pd.read_csv(data_root / "participants.tsv", sep="\t")
    if pts["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant_id in participants.tsv")

    xlsx_path = data_root / "code" / "Data_4_Import_REST.xlsx"
    if xlsx_path.exists():
        xdf = parse_xlsx_sheet1(xlsx_path)
        xdf = xdf.rename(columns={"id": "Original_ID", "BDI": "BDI_xlsx"})
        merged = pts.merge(
            xdf[["Original_ID", "BDI_xlsx", "BDI_Anh", "BDI_Mel", "TAI"]],
            on="Original_ID",
            how="left",
            validate="one_to_one",
        )
        valid_both = merged["BDI"].notna() & merged["BDI_xlsx"].notna()
        if not np.allclose(merged.loc[valid_both, "BDI"], merged.loc[valid_both, "BDI_xlsx"]):
            raise ValueError("BDI mismatch between participants.tsv and Data_4_Import_REST.xlsx")
        merged = merged.drop(columns=["BDI_xlsx"])
    else:
        merged = pts.copy()
        merged["BDI_Anh"] = np.nan
        merged["BDI_Mel"] = np.nan
        merged["TAI"] = np.nan

    bdi = merged["BDI"]
    merged["bdi_group"] = np.select(
        [bdi.isna(), bdi <= 13, (bdi > 13) & (bdi < 20), bdi >= 20],
        ["excluded", "low", "bridge", "high"],
        default="excluded",
    )
    merged["label"] = np.select(
        [bdi <= 13, bdi >= 20],
        [0, 1],
        default=-1,
    ).astype(int)
    merged["is_binary_eligible"] = merged["label"].isin([0, 1])

    binary_sub = merged[merged["is_binary_eligible"]].sort_values("participant_id").copy()
    _, test_sub = train_test_split(
        binary_sub, stratify=binary_sub["label"], test_size=0.2, random_state=42
    )
    merged["hist_split"] = np.where(
        ~merged["is_binary_eligible"],
        np.where(merged["bdi_group"] == "bridge", "bridge", "excluded"),
        np.where(merged["participant_id"].isin(test_sub["participant_id"]), "holdout", "development"),
    )

    sources = sorted(data_root.glob("sub-*/eeg/*_task-Rest_run-*_eeg.set"))
    rec_rows = []
    for src in sources:
        pid = src.parents[1].name
        rid = src.stem
        run_num = 1 if "run-01" in rid else (2 if "run-02" in rid else 0)
        evt = src.with_name(rid.replace("_eeg", "_events") + ".tsv")
        rec_rows.append(
            {
                "participant_id": pid,
                "recording_id": rid,
                "run": run_num,
                "path": str(src.resolve()),
                "events_path": str(evt.resolve()) if evt.exists() else "",
            }
        )
    records = pd.DataFrame(rec_rows).merge(
        merged, on="participant_id", how="left", validate="many_to_one"
    )
    records = records.sort_values("recording_id").reset_index(drop=True)
    return merged.sort_values("participant_id").reset_index(drop=True), records


def parse_ec_eo_spans(events_path: str | Path, duration_sec: float) -> list[tuple[str, float, float]]:
    """Parse contiguous EC/EO spans [(state, start_sec, end_sec), ...] from BIDS events.tsv."""
    if not events_path or not Path(events_path).exists():
        return []
    ev = pd.read_csv(events_path, sep="\t")
    if ev.empty or "value" not in ev.columns or "onset" not in ev.columns:
        return []
    ev = ev.copy()
    ev["val"] = pd.to_numeric(ev["value"], errors="coerce")
    ev["onset"] = pd.to_numeric(ev["onset"], errors="coerce")
    ev = ev[ev["val"].isin(EC_TRIGGERS | EO_TRIGGERS) & ev["onset"].notna()].sort_values("onset")
    if ev.empty:
        return []
    ev["state"] = np.where(ev["val"].isin(EC_TRIGGERS), "EC", "EO")
    gap = ev["onset"].diff().fillna(0.0) > 5.0
    ev["block_id"] = ((ev["state"] != ev["state"].shift()) | gap).cumsum()
    spans: list[tuple[str, float, float]] = []
    for _, grp in ev.groupby("block_id", sort=True):
        state = str(grp["state"].iloc[0])
        t0 = max(0.0, float(grp["onset"].min()))
        t1 = min(float(duration_sec), float(grp["onset"].max()) + 2.0)
        if t1 > t0:
            spans.append((state, t0, t1))
    return spans


def read_and_preprocess_set(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load EEGLAB .set, standardize 19 channels, average reference, 0.5-40 Hz IIR, 125 Hz, uV."""
    import mne

    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    present = {name.upper(): name for name in raw.ch_names}
    mapping: dict[str, str] = {}
    for ch in STANDARD_19:
        src = present.get(ch.upper()) or present.get(CHANNEL_ALIASES.get(ch, "").upper())
        if src:
            mapping[src] = ch
    if len(mapping) < 2:
        raise ValueError(f"Insufficient EEG channels in {path}")
    ordered_src = list(mapping.keys())
    ordered_dst = [mapping[s] for s in ordered_src]
    raw.pick(ordered_src).reorder_channels(ordered_src).rename_channels(mapping)
    raw.set_eeg_reference(ref_channels=ordered_dst, projection=False, verbose="ERROR")
    raw.filter(*BANDPASS, method="iir", verbose="ERROR")
    raw.resample(TARGET_SFREQ, verbose="ERROR")
    signal_uv = raw.get_data() * 1e6
    if not np.isfinite(signal_uv).all():
        raise ValueError(f"Non-finite EEG values in {path}")
    return signal_uv, ordered_dst


def slice_accepted_epochs(data_uv: np.ndarray, epoch_sec: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Slice non-overlapping epochs from a contiguous array and apply 200 uV peak mask."""
    length = round(epoch_sec * TARGET_SFREQ)
    n_total = data_uv.shape[-1] // length
    if n_total == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, data_uv.shape[0], length), dtype=np.float64), 0
    epochs = data_uv[:, : n_total * length].reshape(data_uv.shape[0], n_total, length).transpose(1, 0, 2)
    keep = np.max(np.abs(epochs), axis=(1, 2)) <= ARTIFACT_THRESHOLD_UV
    return np.flatnonzero(keep) * length, epochs[keep], int(n_total)


def _window_filters(chunk: np.ndarray, names: list[str]) -> list[tuple]:
    """Welch boxcar CSD solves + Hann coherence gate shared across all phase thresholds."""
    segment = min(chunk.shape[-1], WIENER_NPERSEG)
    spectra = np.fft.rfft(chunk)
    candidates = []
    for group in sorted(CHANNEL_GROUPS, key="-".join):
        if len(group) < 2 or not set(group).issubset(names):
            continue
        ids = np.asarray([names.index(ch) for ch in group])
        data = chunk[ids]
        freq, box = csd(data[:, None], data[None, :], fs=TARGET_SFREQ, nperseg=segment, window="boxcar")
        _, smooth = csd(data[:, None], data[None, :], fs=TARGET_SFREQ, nperseg=segment, window="hann")
        _, mask = build_frequency_masks(freq, WIENER_FREQ_BAND, None)
        auto = smooth[np.arange(len(ids)), np.arange(len(ids))].real
        denom = auto[:, None] * auto[None, :]
        coherence = np.divide(np.abs(smooth) ** 2, denom, out=np.zeros_like(denom), where=denom > 0)
        for i, target in enumerate(ids):
            refs = np.flatnonzero(np.arange(len(ids)) != i)
            score = float(coherence[i, refs][:, mask].max())
            if score < WIENER_COH_THRESHOLD:
                continue
            matrix = box[refs[:, None], refs].transpose(2, 0, 1).copy()
            diag = np.arange(len(refs))
            reg = 1e-4 * np.maximum(matrix[:, diag, diag].real.mean(1), 1e-30)
            matrix[:, diag, diag] += reg[:, None]
            try:
                coeff = np.linalg.solve(matrix, box[refs, i].T[..., None])[..., 0].T
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(coeff).all():
                candidates.append(
                    (int(target), score, coeff, np.abs(np.angle(box[i, refs])), spectra[ids[refs]])
                )
    return candidates


@lru_cache(maxsize=64)
def _interp_grid(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0, n_in - 1, n_out)
    lo = x.astype(int)
    return lo, np.minimum(lo + 1, n_in - 1), x - lo


def _reconstruct_tile(candidates: list[tuple], shape: tuple[int, int], phase: float) -> np.ndarray:
    coherent = np.zeros(shape, dtype=np.float64)
    weights = np.zeros(shape[0], dtype=np.float64)
    for target, score, coeff, angles, ref_spectra in candidates:
        h = coeff * (angles <= phase)
        if np.max(np.abs(h)) > WIENER_MAG_THRESHOLD:
            continue
        lo, hi, frac = _interp_grid(h.shape[-1], ref_spectra.shape[-1])
        resp = h[:, lo] + frac * (h[:, hi] - h[:, lo])
        coherent[target] += score * np.fft.irfft((resp * ref_spectra).sum(0), n=shape[-1])
        weights[target] += score
    active = weights > 0
    coherent[active] /= weights[active, None]
    return coherent


def _build_contiguous_blocks(epochs: np.ndarray, starts: np.ndarray, names: list[str]) -> list[tuple]:
    """Run phase-independent CSD solves on 50% overlapping tiles inside contiguous clean blocks."""
    if len(epochs) == 0:
        return []
    length = epochs.shape[-1]
    hop = length // 2
    blocks = []
    splits = np.flatnonzero(np.diff(starts) != length) + 1
    for idxs in np.split(np.arange(len(starts)), splits):
        block = epochs[idxs].transpose(1, 0, 2).reshape(len(names), -1)
        padded = np.pad(block * 1e-6, ((0, 0), (hop, hop)), mode="reflect") * 1e6
        offsets = list(range(0, padded.shape[1] - length + 1, hop))
        if offsets[-1] != padded.shape[1] - length:
            offsets.append(padded.shape[1] - length)
        tiles = [(off, _window_filters(padded[:, off : off + length], names)) for off in offsets]
        blocks.append((padded.shape, tiles))
    return blocks


def _eval_phase_blocks(blocks: list[tuple], length: int, phase: float) -> np.ndarray:
    if not blocks:
        return np.empty((0, len(STANDARD_19), length), dtype=np.float64)
    taper = np.hanning(length + 2)[1:-1]
    hop = length // 2
    out = []
    for shape, tiles in blocks:
        num = np.zeros(shape, dtype=np.float64)
        den = np.zeros(shape[-1], dtype=np.float64)
        for start, cands in tiles:
            coh = _reconstruct_tile(cands, (shape[0], length), phase)
            num[:, start : start + length] += coh * taper
            den[start : start + length] += taper
        mid = num[:, hop:-hop] / den[hop:-hop]
        out.append(mid.reshape(shape[0], -1, length).transpose(1, 0, 2))
    return np.concatenate(out, axis=0)


@lru_cache(maxsize=16)
def _bandpass_sos_cached(f_lo: float, f_hi: float, sfreq: float) -> np.ndarray:
    return butter(4, [f_lo, f_hi], btype="bandpass", fs=sfreq, output="sos")


def extract_features_from_epochs(
    epochs: np.ndarray, names: list[str], *, include_connectivity: bool = True
) -> dict[str, np.ndarray]:
    """Vectorized 190-dim power (+ optional 80-dim connectivity) extraction."""
    if len(epochs) == 0:
        res = {"power": np.empty((0, len(STANDARD_19) * len(BANDS) * 2), dtype=np.float32)}
        if include_connectivity:
            res["connectivity"] = np.empty((0, len(PAIRS) * len(BANDS) * 2), dtype=np.float32)
        return res

    freq_p, psd = welch(epochs, fs=TARGET_SFREQ, window="boxcar", nperseg=FEATURE_NPERSEG)

    def _integral(lo: float, hi: float) -> np.ndarray:
        mask = (freq_p >= lo) & (freq_p <= hi)
        return np.trapezoid(psd[..., mask], freq_p[mask], axis=-1)

    total = _integral(0.5, 40.0)
    pos = [names.index(ch) for ch in names]
    std_pos = [STANDARD_19.index(ch) for ch in names]
    powers = np.full((len(epochs), len(STANDARD_19), len(BANDS), 2), np.nan, dtype=np.float64)
    for j, bounds in enumerate(BANDS.values()):
        val = _integral(*bounds)
        powers[:, std_pos, j, 0] = val[:, pos] / (total[:, pos] + 1e-30)
        powers[:, std_pos, j, 1] = np.log10(np.maximum(val[:, pos], 1e-12))
    out = {"power": powers.reshape(len(epochs), -1).astype(np.float32)}

    if include_connectivity:
        seg = FEATURE_NPERSEG
        conn = np.full((len(epochs), len(PAIRS), len(BANDS), 2), np.nan, dtype=np.float64)
        present = [i for i, (a, b) in enumerate(PAIRS) if a in names and b in names]
        if present:
            left = [names.index(PAIRS[i][0]) for i in present]
            right = [names.index(PAIRS[i][1]) for i in present]
            frames = np.lib.stride_tricks.sliding_window_view(epochs, seg, axis=-1)[..., :: seg // 2, :]
            fft = np.fft.rfft((frames - frames.mean(-1, keepdims=True)) * hann(seg, sym=False))
            power = (np.abs(fft) ** 2).mean(-2)
            cross = (fft[:, left] * fft[:, right].conj()).mean(-2)
            coh = np.abs(cross) ** 2 / (power[:, left] * power[:, right] + 1e-30)
            freq_c = np.fft.rfftfreq(seg, 1.0 / TARGET_SFREQ)
            for j, (lo, hi) in enumerate(BANDS.values()):
                mask = (freq_c >= lo) & (freq_c <= hi)
                filtered = sosfiltfilt(_bandpass_sos_cached(lo, hi, TARGET_SFREQ), epochs, axis=-1)
                angles = np.angle(hilbert(filtered, axis=-1))
                plv = np.abs(np.exp(1j * (angles[:, left] - angles[:, right])).mean(-1))
                energy = power[..., mask].sum(-1)
                valid = (energy[:, left] > 0) & (energy[:, right] > 0)
                conn[:, present, j, 0] = np.where(valid, coh[..., mask].mean(-1), np.nan)
                conn[:, present, j, 1] = np.where(valid, plv, np.nan)
        out["connectivity"] = conn.reshape(len(epochs), -1).astype(np.float32)
    return out


@lru_cache(maxsize=8)
def _random_group_mixing_matrix(names_tuple: tuple[str, ...]) -> np.ndarray:
    """Fixed-seed deterministic group-peer spatial mixing matrix P (zero spectral/phase physics)."""
    names = list(names_tuple)
    n = len(names)
    peers = {i: set() for i in range(n)}
    for grp in CHANNEL_GROUPS:
        idxs = [names.index(ch) for ch in grp if ch in names]
        for i in idxs:
            for j in idxs:
                if i != j:
                    peers[i].add(j)
    rng = np.random.default_rng(20261203)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nbrs = sorted(peers[i])
        if not nbrs:
            continue
        w = rng.normal(size=len(nbrs))
        norm = np.linalg.norm(w)
        if norm > 0:
            w = 0.5 * w / norm
        mat[i, nbrs] = w
    return mat


def random_orthogonal_split(epochs: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic linear split u + v == epochs without ECMAD spectral/phase estimation."""
    if len(epochs) == 0:
        return epochs.copy(), epochs.copy()
    p_mat = _random_group_mixing_matrix(tuple(names))
    mixed = np.einsum("ij,ejt->eit", p_mat, epochs)
    u = 0.5 * (epochs + mixed)
    v = epochs - u
    return u, v


def compute_window_state_fractions(
    starts: np.ndarray, length: int, spans: list[tuple[str, float, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each window [s, s+length), compute fraction of samples in EC, EO, and transition gaps."""
    if len(starts) == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty
    ec_frac = np.zeros(len(starts), dtype=np.float32)
    eo_frac = np.zeros(len(starts), dtype=np.float32)
    for i, s0 in enumerate(starts):
        t0 = s0 / TARGET_SFREQ
        t1 = (s0 + length) / TARGET_SFREQ
        dur = t1 - t0
        ec_ov, eo_ov = 0.0, 0.0
        for state, a, b in spans:
            ov = max(0.0, min(t1, b) - max(t0, a))
            if state == "EC":
                ec_ov += ov
            elif state == "EO":
                eo_ov += ov
        ec_frac[i] = min(1.0, ec_ov / dur)
        eo_frac[i] = min(1.0, eo_ov / dur)
    trans_frac = np.clip(1.0 - ec_frac - eo_frac, 0.0, 1.0).astype(np.float32)
    return ec_frac, eo_frac, trans_frac


def _decompose_and_extract_regime(
    epochs: np.ndarray,
    starts: np.ndarray,
    names: list[str],
    prefix: str,
    *,
    include_rand_ortho: bool = False,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {f"{prefix}/starts": starts.astype(np.int64)}
    raw_feats = extract_features_from_epochs(epochs, names, include_connectivity=True)
    out[f"{prefix}/raw/power"] = raw_feats["power"]
    out[f"{prefix}/raw/connectivity"] = raw_feats["connectivity"]

    if include_rand_ortho:
        u, v = random_orthogonal_split(epochs, names)
        out[f"{prefix}/rand_ortho_u/power"] = extract_features_from_epochs(
            u, names, include_connectivity=False
        )["power"]
        out[f"{prefix}/rand_ortho_v/power"] = extract_features_from_epochs(
            v, names, include_connectivity=False
        )["power"]

    blocks = _build_contiguous_blocks(epochs, starts, names)
    length = epochs.shape[-1]
    for tag, phase in PHASE_MAP.items():
        coherent = _eval_phase_blocks(blocks, length, phase)
        specific = epochs - coherent
        coh_feats = extract_features_from_epochs(coherent, names, include_connectivity=True)
        spec_feats = extract_features_from_epochs(specific, names, include_connectivity=True)
        out[f"{prefix}/coherent_{tag}/power"] = coh_feats["power"]
        out[f"{prefix}/coherent_{tag}/connectivity"] = coh_feats["connectivity"]
        out[f"{prefix}/specific_{tag}/power"] = spec_feats["power"]
        out[f"{prefix}/specific_{tag}/connectivity"] = spec_feats["connectivity"]
    return out


def process_recording_file(
    path: str | Path,
    events_path: str | Path,
    *,
    recording_id: str,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str]]:
    """Load one .set file once and extract whole_20s, pure ec_10s, and pure eo_10s regimes."""
    signal_uv, names = read_and_preprocess_set(path)
    duration_sec = signal_uv.shape[-1] / TARGET_SFREQ
    spans = parse_ec_eo_spans(events_path, duration_sec)

    # 1. Whole-recording 20s epochs (exact parity with ds003478_input_selection)
    w_starts, w_epochs, w_total = slice_accepted_epochs(signal_uv, WHOLE_EPOCH_SEC)
    w_len = round(WHOLE_EPOCH_SEC * TARGET_SFREQ)
    ec_f, eo_f, tr_f = compute_window_state_fractions(w_starts, w_len, spans)
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(CACHE_SCHEMA_VERSION),
        "whole_20s/ec_frac": ec_f,
        "whole_20s/eo_frac": eo_f,
        "whole_20s/trans_frac": tr_f,
    }
    payload.update(
        _decompose_and_extract_regime(w_epochs, w_starts, names, "whole_20s", include_rand_ortho=True)
    )

    # 2 & 3. Pure EC and Pure EO 10s epochs strictly inside contiguous trigger blocks
    state_stats = {}
    for state in ("EC", "EO"):
        prefix = f"{state.lower()}_10s"
        all_starts, all_epochs = [], []
        total_cand = 0
        s_len = round(STATE_EPOCH_SEC * TARGET_SFREQ)
        for sp_state, t0, t1 in spans:
            if sp_state != state:
                continue
            i0 = int(np.ceil(t0 * TARGET_SFREQ))
            i1 = int(np.floor(t1 * TARGET_SFREQ))
            if i1 - i0 < s_len:
                continue
            st_local, ep_local, n_cand = slice_accepted_epochs(signal_uv[:, i0:i1], STATE_EPOCH_SEC)
            total_cand += n_cand
            if len(st_local):
                all_starts.append(i0 + st_local)
                all_epochs.append(ep_local)
        if all_epochs:
            st_cat = np.concatenate(all_starts)
            ep_cat = np.concatenate(all_epochs, axis=0)
        else:
            st_cat = np.empty(0, dtype=np.int64)
            ep_cat = np.empty((0, len(names), s_len), dtype=np.float64)
        payload.update(_decompose_and_extract_regime(ep_cat, st_cat, names, prefix, include_rand_ortho=False))
        state_stats[state] = (int(total_cand), int(len(st_cat)))

    meta = {
        "recording_id": recording_id,
        "duration_sec": float(duration_sec),
        "n_channels": len(names),
        "whole_total_windows": int(w_total),
        "whole_accepted_windows": int(len(w_starts)),
        "whole_rejection_rate": float(1.0 - len(w_starts) / w_total) if w_total > 0 else 1.0,
        "whole_mean_ec_frac": float(ec_f.mean()) if len(ec_f) else float("nan"),
        "whole_mean_eo_frac": float(eo_f.mean()) if len(eo_f) else float("nan"),
        "whole_mean_trans_frac": float(tr_f.mean()) if len(tr_f) else float("nan"),
        "ec_total_windows": state_stats["EC"][0],
        "ec_accepted_windows": state_stats["EC"][1],
        "eo_total_windows": state_stats["EO"][0],
        "eo_accepted_windows": state_stats["EO"][1],
    }
    return payload, meta


def recording_cache_path(cache_root: Path, recording_id: str) -> Path:
    return cache_root / "recordings" / f"{recording_id}.npz"


def _cache_worker(task: tuple[dict, Path]) -> dict:
    rec, cache_root = task
    rid = rec["recording_id"]
    dest = recording_cache_path(cache_root, rid)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            if str(z["schema_version"]) == CACHE_SCHEMA_VERSION:
                meta_path = dest.with_suffix(".json")
                if meta_path.exists():
                    return json.loads(meta_path.read_text())
    with threadpool_limits(limits=1):
        payload, meta = process_recording_file(
            rec["path"], rec["events_path"], recording_id=rid
        )
    meta.update(
        participant_id=rec["participant_id"],
        run=int(rec["run"]),
        label=int(rec["label"]),
        bdi_group=rec["bdi_group"],
        hist_split=rec["hist_split"],
    )
    with atomic_open(dest, "wb") as handle:
        np.savez(handle, **payload)
    write_json(dest.with_suffix(".json"), meta)
    return meta


def cache_all_recordings(
    records: pd.DataFrame, out_dir: Path, workers: int = 8
) -> pd.DataFrame:
    """Cache whole_20s, ec_10s, and eo_10s features for all valid-BDI (N=121) recordings."""
    eligible = records[records["bdi_group"].isin(["low", "bridge", "high"])].copy()
    cache_root = out_dir / "cache"
    tasks = [(row, cache_root) for row in eligible.to_dict("records")]
    metas: list[dict] = []
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            metas.append(_cache_worker(task))
            if i % 25 == 0 or i == len(tasks):
                print(f"Cached recordings {i}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, meta in enumerate(pool.map(_cache_worker, tasks), 1):
                metas.append(meta)
                if i % 25 == 0 or i == len(tasks):
                    print(f"Cached recordings {i}/{len(tasks)}", flush=True)
    audit_df = pd.DataFrame(metas).sort_values("recording_id").reset_index(drop=True)
    write_csv(out_dir / "tables" / "exp0_recording_cache_audit.csv", audit_df)
    return audit_df


def load_regime_bank(
    records: pd.DataFrame,
    out_dir: Path,
    regime: str,
    candidates: list[tuple[str, str]],
    *,
    run_filter: int | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Load window-level rows and feature matrices for a subset of records and conditions.

    `regime` is one of: 'whole_20s', 'ec_10s', 'eo_10s'.
    `candidates` is a list of (family, candidate_name) tuples.
    """
    sub = records
    if run_filter is not None:
        sub = sub[sub["run"] == run_filter]
    cache_root = out_dir / "cache"
    rows: list[pd.DataFrame] = []
    mats: dict[tuple[str, str], list[np.ndarray]] = {c: [] for c in candidates}
    for rec in sub.itertuples(index=False):
        path = recording_cache_path(cache_root, rec.recording_id)
        with np.load(path, allow_pickle=False) as z:
            starts = z[f"{regime}/starts"]
            if len(starts) == 0:
                continue
            rows.append(
                pd.DataFrame(
                    {
                        "participant_id": rec.participant_id,
                        "recording_id": rec.recording_id,
                        "run": int(rec.run),
                        "label": int(rec.label),
                        "bdi_group": rec.bdi_group,
                        "hist_split": rec.hist_split,
                        "start": starts,
                    }
                )
            )
            for fam, cand in candidates:
                if cand.startswith("combo_"):
                    tag = cand.removeprefix("combo_")
                    arr = np.concatenate(
                        [
                            z[f"{regime}/coherent_{tag}/{fam}"],
                            z[f"{regime}/specific_{tag}/{fam}"],
                        ],
                        axis=1,
                    )
                elif cand == "rand_ortho_combo":
                    arr = np.concatenate(
                        [
                            z[f"{regime}/rand_ortho_u/{fam}"],
                            z[f"{regime}/rand_ortho_v/{fam}"],
                        ],
                        axis=1,
                    )
                else:
                    arr = z[f"{regime}/{cand}/{fam}"]
                mats[(fam, cand)].append(arr)
    if not rows:
        return pd.DataFrame(), {c: np.empty((0, 0), dtype=np.float32) for c in candidates}
    row_df = pd.concat(rows, ignore_index=True)
    return row_df, {k: np.concatenate(v, axis=0) for k, v in mats.items()}


def candidate_catalog() -> list[str]:
    names = ["raw"]
    for branch in ("coherent", "specific", "combo"):
        for tag in PHASE_TAGS:
            names.append(f"{branch}_{tag}")
    return names
