"""Run ECMAD decomposition on cached epochs or raw EEG files.

Raw mode reads mainstream EEG formats (EDF/EDF+, BDF, FIF/FIF.GZ,
BrainVision, EEGLAB) at their native sample rate — no filtering or
resampling is applied. ``epoch_length_sec`` and ``wiener.nperseg_sec`` are
both expressed in seconds in the config; per file, ``nperseg`` is derived as
``nperseg_sec × sfreq`` so the config is independent of the input sample rate.

批处理 (BATCH)
--------------
* ``--source-mode raw`` + ``--raw-dir <dir>``: 递归扫描目录下所有主流 EEG
  文件（EDF/BDF/FIF/FIF.GZ/VHDR/SET），每个文件独立跑一遍。
* ``--source-mode npz``: 从 ``<cache_dir>/epochs`` 扫描 epoch 缓存。
* ``--source-mode other``: 直接处理已预处理后的 EEG 文件（读取方式同 raw），
  输出写入 ``<cache_dir>/ECMAD_<mode>/`` 且**不建 sweep 子目录**，而是在原有
  文件名后追加 ``_g<phase_gate>``（例如 ``sub-003.edf`` →
  ``sub-003_g0.05_specific.edf``）。
* ``-i <file>``: 单文件模式，跳过目录扫描（单文件路径也作为批处理的
  1-file batch 看待，不受 sweep 限制）。

参数自动化 (SWEEP)
-------------------
对单一/多个文件自动跑多组 ``phase_gate_threshold_rad``，每组参数输出到
独立子目录 ``sweep_g0.05/`` 等，互不冲突；缓存指纹（fingerprint）按实
际写入 cfg 生成，所以 sweeps 之间不会缓存命中。
* ``--sweep``: 启用 sweep，参数取自 yaml ``sweep:`` 区；
* ``--phase-gate VAL [VAL ...]``: CLI 覆盖 yaml 的 phase_gate 列表；
* ``--sweep-tag NAME``: 自定义输出目录后缀（默认按 phase_gate 值自动命名）。
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import numpy as np
from tqdm import tqdm
import mne

# ---- 自动定位 eeg_bg 工程框架 ----
_EEG_BG_CANDIDATES = [
    Path(__file__).resolve().parent.parent,                                  # 项目根目录
    Path(__file__).resolve().parent.parent.parent / "Scripts" / "ECMAD",     # ECMAD-ST/../Scripts/ECMAD
    Path("H:\\EEG\\Scripts\\ECMAD"),                                         # 硬编码备选
]
for _candidate in _EEG_BG_CANDIDATES:
    if _candidate.is_dir() and (_candidate / "eeg_bg" / "__init__.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

# ---- 工程框架标准导入 ----
from eeg_bg.config.settings import load_config
from eeg_bg.io.cache import make_wiener_cache_fingerprint, copy_cache_metadata

ECMAD_CACHE_SCHEMA_VERSION = 4  # v4: 跨 epoch 边界平滑（overlap-save + Hann 交叉淡化）

# 主流 EEG 原始格式 → MNE 读取器（按文件名后缀匹配；.fif.gz 须在 .fif 之前判定）
_RAW_READERS = {
    ".fif.gz": "read_raw_fif",
    ".edf":    "read_raw_edf",
    ".bdf":    "read_raw_bdf",
    ".fif":    "read_raw_fif",
    ".vhdr":   "read_raw_brainvision",   # BrainVision 头文件（.eeg/.vmrk 为同目录兄弟文件）
    ".set":    "read_raw_eeglab",         # EEGLAB（.fdt 为同目录兄弟文件）
}


def _raw_suffix(file_path: Path) -> str | None:
    """返回匹配到的原始 EEG 后缀（兼容复合后缀 .fif.gz）。"""
    name = file_path.name.lower()
    for suf in _RAW_READERS:
        if name.endswith(suf):
            return suf
    return None


def _stem_without_raw_suffix(file_path: Path) -> str:
    """返回剥离原始 EEG 后缀（含复合后缀 .fif.gz）后的主文件名。"""
    suf = _raw_suffix(file_path)
    if suf is not None:
        return file_path.name[:-len(suf)]
    return file_path.stem


def _load_raw_eeg(file_path: Path):
    """读取原始 EEG 文件，保留 native 采样率（不做滤波/重采样）。

    支持 EDF/EDF+、BDF、FIF/FIF.GZ、BrainVision (.vhdr)、EEGLAB (.set)。
    """
    suf = _raw_suffix(file_path)
    if suf is None:
        raise ValueError(f"Unsupported raw file format: {file_path.suffix}")
    reader = getattr(mne.io, _RAW_READERS[suf])
    return reader(file_path, preload=True, verbose=False)


def _peek_raw_sfreq(file_path: Path) -> float:
    """仅读取原始文件头获取 native 采样率（不加载整段数据）。"""
    suf = _raw_suffix(file_path)
    if suf is None:
        raise ValueError(f"Unsupported raw file format: {file_path.suffix}")
    reader = getattr(mne.io, _RAW_READERS[suf])
    raw = reader(file_path, preload=False, verbose=False)
    return float(raw.info["sfreq"])


def _runtime_cfg(cfg: dict, sfreq: float) -> dict:
    """注入按文件派生的运行时字段，返回 cfg 的深拷贝。

    滤波/重采样已移除：``target_sfreq`` 设为文件 native 采样率，供 wiener
    模块与缓存指纹沿用（二者仍从 cfg 读取该键）。``nperseg`` 由
    ``wiener.nperseg_sec`` × sfreq 换算为样本数。
    """
    cfg = deepcopy(cfg)
    cfg.setdefault("preprocessing", {})["target_sfreq"] = float(sfreq)
    wiener = cfg.setdefault("wiener", {})
    nperseg_sec = float(wiener.get("nperseg_sec", 4.0))
    wiener["nperseg"] = max(1, int(round(nperseg_sec * sfreq)))
    return cfg


def _raw_to_epochs(raw, cfg):
    """将 Raw 切片为固定长度 epoch，返回 (n_epochs, n_ch, n_times)。

    若 cfg['preprocessing']['max_duration_sec'] 设为正数，仅处理该时长（秒）
    的信号（从头截取），用于加速长时静息态数据的分解。
    """
    epoch_len = float(cfg["preprocessing"]["epoch_length_sec"])
    sfreq = float(raw.info["sfreq"])
    n_samples_epoch = int(epoch_len * sfreq)
    if n_samples_epoch <= 0:
        raise ValueError("epoch_length_sec × sfreq must yield > 0 samples")
    data = raw.get_data()                       # (n_ch, n_total)
    n_ch, n_total_samp = data.shape
    max_dur = cfg.get("preprocessing", {}).get("max_duration_sec", None)
    if max_dur is not None and float(max_dur) > 0:
        max_samp = int(float(max_dur) * sfreq)
        if max_samp < n_total_samp:
            n_total_samp = max_samp
            data = data[:, :n_total_samp]
    epochs = []
    start = 0
    while start + n_samples_epoch <= n_total_samp:
        epochs.append(data[:, start:start + n_samples_epoch])  # (n_ch, n_times)
        start += n_samples_epoch
    if not epochs:
        return np.empty((0, n_ch, n_samples_epoch)), list(raw.ch_names)
    return np.stack(epochs, axis=0), list(raw.ch_names)


def _process_ECMAD_file(args):
    """处理单个文件：缓存命中则跳过，否则做 Wiener 分解并导出。"""
    file_path_str, cfg, epoch_root_str, out_root_str, mode, force, source_mode, name_tag = args
    file_path = Path(file_path_str)
    out_path = Path(out_root_str) / file_path.relative_to(Path(epoch_root_str))
    base_stem = _stem_without_raw_suffix(out_path)
    # other 模式：在原有文件名后追加 "_g<phase_gate>"，输出到 out_root（不建 sweep 子目录）
    if source_mode == "other" and name_tag:
        base_stem = f"{base_stem}_{name_tag}"

    # ---- 按文件解析 native sfreq 并注入运行时 cfg ----
    # 滤波/重采样已移除：sfreq 即原始文件 native 采样率；npz 缓存 epoch 可由
    # n_times / epoch_length_sec 反推其创建时的 sfreq。
    epochs = None
    ch_names = None
    subject_id = None
    meta_data = None
    if source_mode == "npz":
        try:
            with np.load(file_path, allow_pickle=True) as npz_data:
                epochs = npz_data["epochs"]
                ch_names = list(npz_data["ch_names"])
                subject_id = str(npz_data["subject_id"])
                meta_data = {k: npz_data[k] for k in npz_data.files if k != "epochs"}
            n_times = int(epochs.shape[-1])
            epoch_len_sec = float(cfg["preprocessing"]["epoch_length_sec"])
            if epoch_len_sec <= 0:
                raise ValueError("preprocessing.epoch_length_sec must be > 0")
            sfreq = n_times / epoch_len_sec
        except Exception as e:
            return (file_path.name, "skip", f"npz load failed: {e}")
    else:
        try:
            sfreq = _peek_raw_sfreq(file_path)
        except Exception as e:
            return (file_path.name, "skip", f"sfreq probe failed: {e}")
    cfg = _runtime_cfg(cfg, sfreq)

    expected_fingerprint = make_wiener_cache_fingerprint(cfg, mode)

    # 缓存校验：检查 EDF 文件 + 元数据 NPZ
    edf_specific = out_path.with_name(f"{base_stem}_specific.edf")
    edf_coherent = out_path.with_name(f"{base_stem}_coherent.edf")
    npz_meta = out_path.with_name(f"{base_stem}_meta.npz")
    if edf_specific.exists() and edf_coherent.exists() and npz_meta.exists() and not force:
        with np.load(npz_meta, allow_pickle=True) as data:
            sv = data["schema_version"] if "schema_version" in data.files else None
            if sv is None or int(sv) < ECMAD_CACHE_SCHEMA_VERSION:
                raise ValueError(
                    f"Old ECMAD cache schema (schema_version={sv}, expected "
                    f"{ECMAD_CACHE_SCHEMA_VERSION}). Re-run with --force."
                )
            cached_fingerprint = (
                str(data["ECMAD_config_fingerprint"])
                if "ECMAD_config_fingerprint" in data.files
                else ""
            )
        if cached_fingerprint != expected_fingerprint:
            raise ValueError(
                "ECMAD cache configuration mismatch. Re-run with --force."
            )
        return (file_path.name, "cached", None)

    # 导入分解函数（直接从各模块导入，__init__ 为空时不依赖包级暴露）
    from eeg_bg.decomposition.wiener import decompose_epoch
    from eeg_bg.decomposition.wiener_phasegated import decompose_epoch as decompose_epoch_phasegated
    from eeg_bg.decomposition.wiener_scalar import decompose_epoch as decompose_epoch_scalar
    from eeg_bg.decomposition.wiener_zerophase import decompose_epoch as decompose_epoch_zerophase

    _mode_dispatch = {
        "frequency": decompose_epoch,
        "phasegated": decompose_epoch_phasegated,
        "scalar": decompose_epoch_scalar,
        "zerophase": decompose_epoch_zerophase,
    }
    decompose = _mode_dispatch[mode]

    # ---- 载入数据 ----
    if source_mode != "npz":  # raw / other 模式：EDF/BDF/FIF/BrainVision/EEGLAB（已预处理文件也属此类）
        try:
            raw = _load_raw_eeg(file_path)
            epochs, ch_names = _raw_to_epochs(raw, cfg)
            subject_id = _stem_without_raw_suffix(file_path)
            meta_data = {
                "subject_id": subject_id,
                "ch_names": np.array(ch_names, dtype=object),
                "split": "raw_import",
                "original_file": str(file_path),
                "label": 0,
            }
        except Exception as e:
            return (file_path.name, "skip", f"raw file load failed: {e}")

    if epochs.shape[0] == 0:
        return (file_path.name, "skip", "no valid epochs")

    # ---- 跨 epoch 边界平滑（overlap-save + 交叉淡化，与 ECMAD3 一致）----
    # 对每个 epoch 构造扩展窗 = [前一 epoch 尾部 half] + [当前 epoch] +
    # [后一 epoch 头部 half]，在扩展窗上做 Wiener 分解，使边界两侧的 Welch
    # 窗共同计算（消除 FFT 边缘效应）。再对相邻 epoch 共享的重叠 half 区做
    # 升余弦（Hann）交叉淡化，使不同 epoch 各自估计的滤波器在边界处连续过渡。
    nperseg = int(cfg["wiener"]["nperseg"])
    n_epochs = len(epochs)
    n_times = epochs[0].shape[1]
    half = min(nperseg // 2, n_times)

    results = []
    coh_blocks = []  # coh_blocks[i] 覆盖 [i*n_times, (i+1)*n_times + half]
    for i, epoch in enumerate(epochs):
        cfg["wiener"].pop("_smooth_lead_in", None)
        cfg["wiener"].pop("_smooth_lead_out", None)

        parts = []
        if i > 0 and half > 0:
            parts.append(epochs[i - 1][:, -half:])   # 前一 epoch 尾部 half
        parts.append(epoch)
        if i < n_epochs - 1 and half > 0:
            parts.append(epochs[i + 1][:, :half])    # 后一 epoch 头部 half
        ext = np.concatenate(parts, axis=1) if len(parts) > 1 else epoch
        lead_len = half if (i > 0 and half > 0) else 0

        # epochs 统一为 (n_ch, n_times)，与 decompose_epoch 期望一致
        r = decompose(ext, ch_names, cfg, subject_id=subject_id, epoch_idx=i)
        out_len = n_times + (half if i < n_epochs - 1 else 0)
        coh_blocks.append(r.coherent[:, lead_len:lead_len + out_len])

        results.append(
            {"candidate_keys": r.candidate_keys,
             "candidate_status": r.candidate_status,
             "candidate_coherence": r.candidate_coherence,
             "candidate_max_abs_h": r.candidate_max_abs_h,
             "phase_gate_pass_fraction": r.phase_gate_pass_fraction,
             "candidate_fusion_weight": r.candidate_fusion_weight,
             "skipped_pairs": r.skipped_pairs,
             }
        )
    # 诊断数组构建逻辑
    _diag_keys = ["candidate_status", "candidate_coherence",
                  "candidate_max_abs_h", "phase_gate_pass_fraction",
                  "candidate_fusion_weight"]
    _diag_arrays: dict[str, np.ndarray] = {}
    for k in _diag_keys:
        arrs = [r[k] for r in results]
        if all(a is None for a in arrs):
            continue
        elif all(isinstance(a, np.ndarray) for a in arrs):
            _diag_arrays[k] = np.stack(arrs, axis=0)
        else:
            _diag_arrays[k] = np.array(arrs, dtype=object)
    skipped_arr = np.empty(len(results), dtype=object)
    for i, r in enumerate(results):
        skipped_arr[i] = list(r.get("skipped_pairs") or [])
    _first = results[0] if results else {}
    ck = _first.get("candidate_keys")
    _ck_arr = np.array(ck, dtype=object) if ck else np.array([], dtype=object)

    # ---- 组装整段 cohesive：边界重叠区升余弦（Hann）交叉淡化 ----
    total = n_epochs * n_times
    n_ch = epochs[0].shape[0]
    cont_raw = np.concatenate(epochs, axis=1)          # (n_ch, total)
    coherent_cont = np.zeros((n_ch, total))
    first_blk = coh_blocks[0]
    coherent_cont[:, :n_times] = first_blk[:, :n_times]
    for b in range(1, n_epochs):
        start = b * n_times
        prev_blk = coh_blocks[b - 1]                    # 覆盖 [(b-1)*nt, b*nt+half]
        cur_blk = coh_blocks[b]                         # 覆盖 [b*nt, (b+1)*nt(+half)]
        ov = min(half, total - start)
        if ov > 0:
            # 升余弦（Hann）权重：两端斜率均为 0，消除线性交叉淡化在边界处的导数断点
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov)))
            coherent_cont[:, start:start + ov] = (
                (1.0 - ramp) * prev_blk[:, n_times:n_times + ov]
                + ramp * cur_blk[:, :ov]
            )
        coherent_cont[:, start + ov:start + n_times] = cur_blk[:, ov:n_times]
    specific_cont = cont_raw - coherent_cont
    sfreq = cfg["preprocessing"]["target_sfreq"]

    # ---- 构建 mne.Info ----
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg", verbose=False)

    # ---- 导出 specific 分量 ----
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_specific = mne.io.RawArray(specific_cont, info, verbose=False)
    mne.export.export_raw(str(edf_specific), raw_specific, fmt="edf", overwrite=True, verbose=False)

    # ---- 导出 coherent 分量 ----
    raw_coherent = mne.io.RawArray(coherent_cont, info, verbose=False)
    mne.export.export_raw(str(edf_coherent), raw_coherent, fmt="edf", overwrite=True, verbose=False)

    # ---- 保留 NPZ 诊断数据（可选）----
    np.savez_compressed(
        npz_meta,
        schema_version=ECMAD_CACHE_SCHEMA_VERSION,
        ECMAD_config_fingerprint=expected_fingerprint,
        candidate_keys=_ck_arr,
        skipped_pairs=skipped_arr,
        **copy_cache_metadata(meta_data),
        **_diag_arrays,
    )
    return (file_path.name, "done", None)


# ============================================================
# Sweep: 参数自动化 —— 仅 phase_gate_threshold_rad
# ============================================================

def _listify(x):
    """把标量 / None / 列表归一化为 list；None 或 空 → None。"""
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        clean = [v for v in x if v is not None]
        return clean if clean else None
    return [x]


def _build_sweep_cfgs(cfg: dict,
                      sweep_enabled: bool,
                      cli_phase_gate: list | None,
                      cli_sweep_tag: str | None) -> list[tuple[str, dict]]:
    """返回 ``[(sweep_subdir_or_empty, cfg_variant), ...]``。

    - 不启用 sweep 时只返回 ``[("", cfg)]``。
    - 启用 sweep 时按 ``phase_gate_threshold_rad`` 列表展开；
      每个 cfg_variant 已把 ``phase_gate_threshold_rad`` 写入 ``cfg["wiener"]``；
      ``subdir`` 形如 ``sweep_g0.05``。
    """
    sweep_cfg = cfg.get("sweep", {}) or {}
    enabled = sweep_enabled or bool(sweep_cfg.get("enabled", False))

    if not enabled:
        return [("", deepcopy(cfg))]

    # CLI 覆盖 yaml
    pg_vals = _listify(cli_phase_gate) or _listify(sweep_cfg.get("phase_gate_threshold_rad"))

    if pg_vals is None or not pg_vals:
        print("⚠️ sweep 已启用但未提供 phase_gate_threshold_rad 列表，"
              "退化为单组参数运行。")
        return [("", deepcopy(cfg))]

    effective_tag = cli_sweep_tag or sweep_cfg.get("tag")
    if isinstance(effective_tag, str):
        effective_tag = effective_tag.strip() or None

    variants = []
    for pg in pg_vals:
        pg_val = float(pg)
        variant_cfg = deepcopy(cfg)
        variant_cfg.setdefault("wiener", {})["phase_gate_threshold_rad"] = pg_val

        auto_tag = f"g{pg_val:g}"
        if effective_tag:
            # 列表长度为 1 时直接用用户 tag；否则 tag + auto_tag 保持唯一
            if len(pg_vals) == 1:
                subdir = f"sweep_{effective_tag}"
            else:
                subdir = f"sweep_{effective_tag}_{auto_tag}"
        else:
            subdir = f"sweep_{auto_tag}"
        variants.append((subdir, variant_cfg))

    return variants


# ============================================================
# 主流程
# ============================================================
def main(config_path: str, mode: str = "frequency", force: bool = False,
         max_workers: int | None = None, source_mode: str = "raw",
         raw_dir: str = None, input_file: str = None,
         sweep: bool = False,
         cli_phase_gate: list | None = None,
         cli_sweep_tag: str | None = None) -> None:
    config_path_obj = Path(config_path).resolve()
    cfg = load_config(config_path_obj)

    # 解析路径（工程框架标准：相对路径相对于项目根目录解析）
    project_root = config_path_obj.parent.parent
    cache_dir = Path(cfg["paths"]["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = project_root / cache_dir

    base_out_root = cache_dir / f"ECMAD_{mode}"

    # 构建 sweep 参数变体
    sweep_variants = _build_sweep_cfgs(
        cfg, sweep, cli_phase_gate, cli_sweep_tag)

    if len(sweep_variants) > 1:
        print(f"🔁 SWEEP 模式: 共 {len(sweep_variants)} 组参数（仅 phase_gate_threshold_rad）")
        for subdir, v in sweep_variants:
            g = v["wiener"]["phase_gate_threshold_rad"]
            print(f"   {subdir}/  →  phase_gate={g:g} rad")

    # ---- 扫描文件（只扫一次，sweep 不改变输入集合） ----
    source_mode_effective = source_mode
    search_patterns = []
    if input_file:
        raw_input = Path(input_file)
        if raw_input.is_absolute() or raw_input.exists():
            input_path = raw_input.resolve()
        else:
            input_path = (project_root / raw_input).resolve()
        if not input_path.exists():
            print(f"⚠️ 输入文件不存在: {input_path}")
            return
        if _raw_suffix(input_path):
            source_mode_effective = "other" if source_mode == "other" else "raw"
        elif input_path.suffix.lower() == ".npz":
            source_mode_effective = "npz"
        else:
            print(f"⚠️ 不支持的输入文件类型: {input_path.name}")
            return
        epoch_root = input_path.parent
        scan_paths = [input_path]
    elif source_mode == "npz":
        epoch_root = cache_dir / "epochs"
        scan_root = epoch_root
        search_patterns = ["*.npz"]
        scan_paths = list(dict.fromkeys(
            p for pat in search_patterns for p in scan_root.rglob(pat)
        ))
        scan_paths.sort(key=lambda p: str(p))
    elif source_mode in ("raw", "other"):
        scan_root = Path(raw_dir) if raw_dir else Path(cfg["paths"]["data_root"])
        if not scan_root.is_absolute():
            scan_root = project_root / scan_root
        epoch_root = scan_root
        search_patterns = ["*.edf", "*.bdf", "*.fif", "*.fif.gz", "*.vhdr", "*.set"]
        scan_paths = list(dict.fromkeys(
            p for pat in search_patterns for p in scan_root.rglob(pat)
        ))
        scan_paths.sort(key=lambda p: str(p))
    else:
        raise ValueError(f"source_mode must be npz/raw/other, got {source_mode}")

    if not scan_paths:
        if not input_file:
            print(f"⚠️ 在 {scan_root} 下未找到任何匹配文件 ({', '.join(search_patterns)})")
        return

    print(f"\n📂 找到 {len(scan_paths)} 个文件:")
    for p in scan_paths[:10]:
        print(f"   {p}")
    if len(scan_paths) > 10:
        print(f"   ... 等共 {len(scan_paths)} 个")

    # ---- 对每组 sweep 变体执行批处理（变体是外层循环；文件并行是内层） ----
    total_vars = len(sweep_variants)
    for vi, (subdir, variant_cfg) in enumerate(sweep_variants, 1):
        if source_mode_effective == "other":
            # other 模式：不建 sweep 子目录，改用文件名 _g<phase_gate> 区分
            pg = variant_cfg["wiener"].get("phase_gate_threshold_rad", None)
            name_tag = f"g{pg:g}" if pg is not None else "g"
            out_root = base_out_root
        else:
            name_tag = None
            out_root = base_out_root / subdir if subdir else base_out_root
        out_root.mkdir(parents=True, exist_ok=True)

        if len(sweep_variants) > 1:
            print(f"\n━━━ SWEEP [{vi}/{total_vars}] {subdir} → {out_root} ━━━")

        args_list = [
            (str(p), variant_cfg, str(epoch_root), str(out_root),
             mode, force, source_mode_effective, name_tag)
            for p in scan_paths
        ]
        n_workers = max_workers or os.cpu_count()

        if len(args_list) == 1:
            for a in args_list:
                fname, status, msg = _process_ECMAD_file(a)
                if status == "skip":
                    print(f"  SKIP {fname}: {msg}")
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_process_ECMAD_file, args): args
                           for args in args_list}
                desc = "ECMAD" if len(sweep_variants) == 1 else f"ECMAD {subdir}"
                with tqdm(total=len(futures), desc=desc) as pbar:
                    for future in as_completed(futures):
                        fname, status, msg = future.result()
                        if status == "skip":
                            tqdm.write(f"  SKIP {fname}: {msg}")
                        pbar.update(1)

    print("\nECMAD decomposition finished.")
    if len(sweep_variants) > 1:
        print(f"共完成 {len(sweep_variants)} 组参数 × {len(scan_paths)} 个文件 = "
              f"{len(sweep_variants)*len(scan_paths)} 次 ECMAD 分解")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ECMAD decomposition on cached epochs / raw EEG")
    parser.add_argument("--config", default="configs/ECMAD.yaml")
    parser.add_argument(
        "--mode", "--method",
        dest="mode",
        choices=["frequency", "phasegated", "scalar", "zerophase"],
        default="phasegated",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel worker processes (default: os.cpu_count())",
    )
    parser.add_argument(
        "--source-mode",
        choices=["npz", "raw", "other"],
        default="raw",
        help="Data source: npz(epoch cache) / raw(EDF/BDF/FIF/BrainVision/EEGLAB) "
             "/ other(已预处理文件，输出文件名加 _g<phase_gate> 后缀)"
    )
    parser.add_argument(
        "-i", "--input",
        type=str, default=None,
        help="单个输入文件路径（EDF/BDF/FIF/BrainVision/EEGLAB/NPZ）；指定后跳过目录扫描"
    )
    parser.add_argument(
        "--raw-dir", type=str, default=None,
        help="Custom raw file directory for raw mode; fallback to cfg data_root"
    )

    # ---- Sweep / 参数自动化 ----
    parser.add_argument(
        "--sweep", action="store_true",
        help="启用 sweep 模式（按 yaml sweep 区或 CLI 列表跑多组 phase_gate_threshold_rad）"
    )
    parser.add_argument(
        "--phase-gate", nargs="+", type=float, default=None,
        help="Sweep: phase_gate_threshold_rad 多值（rad），例: 0.05 0.1 0.392"
    )
    parser.add_argument(
        "--sweep-tag", type=str, default=None,
        help="Sweep 输出目录的自定义后缀（默认按 phase_gate 值自动命名，如 g0.05）"
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(args.config, args.mode, args.force, args.workers, args.source_mode,
         args.raw_dir, args.input,
         args.sweep, args.phase_gate, args.sweep_tag)
