#!/usr/bin/env python3
"""低通滤波 sweep 脚本：对若干 EEG 文件分别按多个截止频率做低通滤波并导出。

特性：
  1) 可设定多个截止频率（低通 sweep）—— 每个截止频率单独导出一份 EDF
     （``lowpass.cutoffs`` 或 ``--cutoffs`` 覆盖）；
  2) 可批处理文件——``-i`` 可传多个文件、glob 通配，或目录（递归收集受支持的
     EEG 文件）；缺省批量处理配置 ``paths.data_root``（默认 ``data/tempdata``）
     下所有文件。

处理顺序（均零相位）：
    可选 pre_bandpass（带通）→ 可选 工频陷波 → 低通（选定 cutoff）→ 导出
可加性不破坏：仅单文件线性滤波，逐点作用于全部通道。

输出目录结构：``<results_dir>/sweep_lp{cutoff}Hz/<相对路径>.edf``，每个截止频率
一个子目录，便于后续对照不同低通截止的效果。

用法：
  python scripts/lowpass_sweep.py                      # 默认批处理 paths.data_root
  python scripts/lowpass_sweep.py -i a.fif -i b.fif    # 多文件
  python scripts/lowpass_sweep.py -i 'data/**/raw.fif' --cutoffs 30,45,60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import mne
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

# ---- 自动定位 eeg_bg 工程框架（与 ECMAD 系列一致）----
_EEG_BG_CANDIDATES = [
    Path(__file__).resolve().parent.parent,
    Path(__file__).resolve().parent,
]
for _c in _EEG_BG_CANDIDATES:
    if (_c / "eeg_bg" / "__init__.py").exists():
        if str(_c) not in sys.path:
            sys.path.insert(0, str(_c))
        break
from eeg_bg.config.settings import load_config  # noqa: E402

_RAW_READERS = {
    ".fif.gz": "read_raw_fif",
    ".fif": "read_raw_fif",
    ".edf": "read_raw_edf",
    ".bdf": "read_raw_bdf",
    ".vhdr": "read_raw_brainvision",
    ".set": "read_raw_eeglab",
}


def _raw_suffix(name: str) -> str | None:
    n = name.lower()
    for suf in _RAW_READERS:
        if n.endswith(suf):
            return suf
    return None


def _is_supported(name: str) -> bool:
    return _raw_suffix(name) is not None


def _stem_without_raw_suffix(file_path: Path) -> str:
    suf = _raw_suffix(file_path.name)
    if suf is not None:
        return file_path.name[:-len(suf)]
    return file_path.stem


def load_raw(file_path: Path):
    suf = _raw_suffix(file_path.name)
    if suf is not None:
        return getattr(mne.io, _RAW_READERS[suf])(str(file_path), preload=True, verbose=False)
    raise ValueError(f"不支持的 EEG 格式: {file_path.suffix}")


def lowpass_sos(order: int, cutoff: float, sfreq: float):
    return butter(order, cutoff / (sfreq / 2.0), btype="lowpass", output="sos")


def filter_data(data: np.ndarray, sfreq: float, cfg_lp: dict) -> np.ndarray:
    """按配置对整段数据做 带通→陷波→(低通由外部逐 cutoff 调用处理，这里不含低通)。

    返回 (n_ch, n_times) 零相位滤波（可以是列表级联：每个噪声级联一次）。
    """
    out = data.astype(np.float64)
    pb = cfg_lp.get("pre_bandpass", None)
    if pb:
        sos = butter(4, [float(pb[0]) / (sfreq / 2.0), float(pb[1]) / (sfreq / 2.0)],
                     btype="bandpass", output="sos")
        out = sosfiltfilt(sos, out, axis=-1)
    for notch in cfg_lp.get("notch_freqs", []) or []:
        b, a = iirnotch(float(notch), Q=30.0, fs=sfreq)
        out = filtfilt(b, a, out, axis=-1)
    return out


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="低通滤波 sweep：多截止频率 × 多文件，逐文件导出 EDF")
    ap.add_argument("-i", "--input", nargs="+", default=None,
                    help="EEG 文件或目录（可多个；目录递归收集受支持文件；支持 glob）。"
                         "缺省=批量处理配置 paths.data_root 下全部文件")
    ap.add_argument("-c", "--config", default="configs/lowpass_sweep.yaml",
                    help="配置文件路径（默认 configs/lowpass_sweep.yaml）")
    ap.add_argument("-o", "--output", default=None,
                    help="输出目录（覆盖配置 paths.results_dir）")
    ap.add_argument("--cutoffs", default=None,
                    help="低通截止频率（Hz），逗号分隔，如 '30,45,60'（覆盖配置）")
    ap.add_argument("--order", type=int, default=None,
                    help="Butterworth 低通阶数（覆盖配置 lowpass.order）")
    args = ap.parse_args(argv)

    config_path_obj = Path(args.config).resolve()
    project_root = config_path_obj.parent.parent
    cfg = load_config(config_path_obj)
    lp_cfg = cfg.get("lowpass", {})
    cutoffs = [float(x) for x in args.cutoffs.split(",") if x.strip()] \
        if args.cutoffs else [float(c) for c in lp_cfg.get("cutoffs", [30.0])]
    if not cutoffs:
        ap.error("未配置低通截止频率（配置 lowpass.cutoffs 或 --cutoffs）")
    order = args.order if args.order is not None else int(lp_cfg.get("order", 4))

    out_root = Path(args.output) if args.output else Path(cfg["paths"]["results_dir"])

    # ---- 收集输入文件 ----
    if args.input:
        input_specs = args.input
        default_root = None
    else:
        default_data_root = Path(cfg.get("paths", {}).get("data_root", "data/tempdata"))
        if not default_data_root.is_absolute():
            default_data_root = project_root / default_data_root
        input_specs = [str(default_data_root)]
        default_root = default_data_root

    files: list[Path] = []
    for pat in input_specs:
        p = Path(pat)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and _is_supported(f.name):
                    files.append(f)
            continue
        if any(ch in p.name for ch in "*?"):
            files.extend(sorted(p.parent.glob(p.name)))
        else:
            files.append(p)
    if not files:
        ap.error("未找到任何输入文件")

    # 若输入为目录，用其路径作为相对路径根；否则用父目录
    if default_root is not None:
        root = default_root
    elif args.input and Path(args.input[0]).is_dir():
        root = Path(args.input[0])
    else:
        root = files[0].parent

    print(f"🔻 低通 sweep: 截止={cutoffs} Hz | order={order} | 文件数={len(files)}")
    print(f"   输出目录: {out_root}")

    for fp in tqdm(files):
        raw = load_raw(fp)
        sfreq = float(raw.info["sfreq"])
        data = raw.get_data()
        if any(c >= sfreq / 2.0 for c in cutoffs):
            bad = [c for c in cutoffs if c >= sfreq / 2.0]
            print(f"  ⚠️ {fp.name}: 截止频率 {bad} ≥ Nyquist({sfreq/2:.1f}Hz)，跳过该文件")
            continue
        nyq = sfreq / 2.0
        pre = filter_data(data, sfreq, lp_cfg)  # 带通+陷波（不含低通）
        try:
            rel = fp.relative_to(root)
        except ValueError:
            rel = Path(fp.name)
        stem = _stem_without_raw_suffix(fp)
        for c in cutoffs:
            sos = butter(order, c / nyq, btype="lowpass", output="sos")
            lp = sosfiltfilt(sos, pre, axis=-1)
            sub = out_root / f"sweep_lp{c:g}Hz" / rel.parent
            sub.mkdir(parents=True, exist_ok=True)
            out_edf = sub / f"{stem}_lp{c:g}Hz.edf"
            info = mne.create_info(ch_names=raw.ch_names, sfreq=sfreq,
                                   ch_types="eeg", verbose=False)
            mne.export.export_raw(str(out_edf), mne.io.RawArray(lp, info, verbose=False),
                                  fmt="edf", overwrite=True, verbose=False)
        print(f"  ✓ {fp.name}: {sfreq:.0f}Hz → 已导出 {len(cutoffs)} 个截止频率")

    print(f"✔ 完成 → {out_root}")


if __name__ == "__main__":
    main()
