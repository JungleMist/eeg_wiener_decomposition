"""Immutable experimental definitions and channel/data integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from eeg_bg.decomposition.wiener import (
    CANDIDATE_BELOW_COHERENCE as BELOW, CANDIDATE_COHERENT_GATE_CLOSED as CLOSED,
    CANDIDATE_PROCESSED as OK, resolve_channel_groups,
)
from eeg_bg.features.connectivity import build_connectivity_names
from eeg_bg.features.extraction import build_feature_names

CH = tuple("Fp1 Fp2 F7 F3 Fz F4 F8 FC3 T7 C3 Cz CP3 FC4 T8 C4 CPz CP4 P3 P4 Pz O1 O2".split())
GROUPS = (CH[:7], CH[7:12], CH[12:17], CH[17:])
PAIRS = tuple((a, b) for a, b in (
    ("Fp1","Fp2"), ("F3","F4"), ("F7","F8"), ("FC3","FC4"), ("C3","C4"),
    ("T7","T8"), ("CP3","CP4"), ("P3","P4"), ("O1","O2")))
NAMES = tuple(build_feature_names(CH, PAIRS) + build_connectivity_names(PAIRS))
TEMPLATE = tuple(("Fp1 Fp2 F7 F3 Fz F4 F8 FT7 FC3 FCz FC4 FT8 T7 C3 Cz C4 T8 "
                  "TP7 CP3 CPz CP4 TP8 P7 P3 Pz P4 P8 O1 Oz O2").split())
AUX = ("VPVA", "VNVB", "HPHL", "HNHR")
PHASES = {"g002": .02, "g005": .05, "g01": .1, "g1": 1.}
BANKS = {"ic": ("ic_u","ic_r"), "zero": ("zero_u","zero_r"),
         **{k: (k+"_s", k+"_c") for k in PHASES}}
ALL = ("raw",) + tuple(b for pair in BANKS.values() for b in pair)
SEED, HZ, DUR, STEP = 42, 125, 120, 500
NS = HZ * DUR
SOURCE = "7f4f27dbf79c0909a0993f680209cf24c32f7791"
PINS = {
    "weights/checkpoint.pth.tar": "591d2a7819c4ddcd6280198645aae59c80e40c280a4ec7ac368068c33c2de75e",
    "weights/cumbersome_model2.py": "be5a7a9350f36f06d35f76d8ab1d84d535d2a85441d584413785bb1044c427b0",
    "inputs/splits.csv": "0be811d3e4ac98dd9d1edfea7bcd8fb3ffbe4e5fd0ad2f9c251107ed85c93631",
    "inputs/expected.csv": "6c15eef4c986cf081895bbf5eb6e0e761013eed588012bc630ff6e777233b556",
}
DIRS = {("ec",0):"TDbrain_EC/Control_EC/raw", ("ec",1):"TDbrain_EC/MDD_EC/Raw",
        ("eo",0):"MDD_EO_processed/HEALTHY/raw", ("eo",1):"MDD_EO_processed/MDD/raw"}
WELCH = {"nperseg": 500, "freq_band": [0.5, 40.0]}
WIN = 20
ECMAD = {"preprocessing": {"target_sfreq": HZ, "epoch_length_sec": WIN},
         "channels":{"channel_groups":[list(g) for g in GROUPS],"passthrough":[]},
         "wiener": {**WELCH, "mode":"phasegated", "coherence_threshold":.15,
                    "coherent_gate_enabled":False, "coherent_gate_threshold_uv":100,
                    "protected_band_hz":None, "filter_magnitude_threshold":50.,
                    "overlap_policy":"coherence_weighted"}}


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def as_json(path, obj):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix+".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(dest)


def order_check(names, expected=CH):
    actual = tuple(names)
    require(len(set(s.casefold() for s in actual)) == len(actual), "Duplicate channel")
    if actual != tuple(expected):
        i = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),
                 min(len(actual),len(expected)))
        raise ValueError(f"Layout mismatch at {i+1}: {actual[i:i+1]} vs {expected[i:i+1]}")


def map_channels(source: Iterable[str], requested=CH):
    """Only explicit one-to-one mapping. An absent electrode is never padded."""
    source = tuple(s.casefold() for s in source)
    require(len(set(source))==len(source), "Duplicate source electrodes")
    indices = []
    for name in requested:
        require(source.count(name.casefold())==1, f"Missing electrode {name}")
        indices.append(source.index(name.casefold()))
    require(len(set(indices))==len(requested), "Duplicate mapped indices")
    order_check(tuple(source[i] for i in indices), tuple(s.casefold() for s in requested))
    return indices


def group_check(ch_names=CH, groups=GROUPS, passthrough=()):
    require(len(ch_names)==len(set(c.lower() for c in ch_names)), "Channel alias collision")
    require(set(passthrough)<=set(ch_names), "Unknown passthrough")
    resolved = resolve_channel_groups(list(ch_names), groups)
    active = set()
    checked = {}
    for g, idx in resolved:
        require(len(g)>=2 and len(set(idx))==len(g), f"Insufficient or duplicate references {g}")
        order_check([ch_names[i] for i in idx], g)
        checked["-".join(g)] = list(idx)
        active.update(g)
    require(len(checked)==len(groups), "Duplicate group")
    require(active.isdisjoint(passthrough) and active|set(passthrough)==set(ch_names),
            "Unaccounted or overlapping passthrough")
    return {"groups":checked, "resolved":len(checked), "planned":len(groups),
            "targets":len(active), "present":len(ch_names), "passthrough":list(passthrough)}


def diagnostic_check(diag):
    names = ["-".join(g) for g in GROUPS]
    keys = ["-".join(g)+"::"+ch for g in GROUPS for ch in g]
    windows = diag["window_diagnostics"]
    hop = WIN*HZ//2
    require([d["start_sample"] for d in windows]==list(range(-hop,NS,hop)),
            "Incomplete OLA windows")
    for d in windows:
        w=d["window_index"]
        require(d["group_gate_keys"]==names and d["candidate_keys"]==keys,
                f"Unresolved candidate layout window={w}")
        for field in ("candidate_coherence","candidate_max_abs_h","phase_gate_pass_fraction",
                      "candidate_fusion_weight","group_max_bin_rms_uv"):
            size = len(GROUPS) if field.startswith("group_") else len(CH)
            require(len(d[field])==size and np.isfinite(d[field]).all(), f"Bad {field} window={w}")
        require(len(d["group_coherent_gate_open"])==len(GROUPS), "Missing group gate")
        for i,st in enumerate(d["candidate_status"]):
            require(st in (OK,BELOW,CLOSED), f"Numerical/unresolved status={st} {keys[i]} window={w}")
            if st==CLOSED:
                require(ECMAD["wiener"]["coherent_gate_enabled"] and
                        not d["group_coherent_gate_open"][names.index(keys[i].split("::")[0])],
                        "Unexplained closed gate")
            if st==BELOW:
                require(d["candidate_coherence"][i]<ECMAD["wiener"]["coherence_threshold"],
                        "Contradictory coherence status")
        require(len(d["candidate_status"])==len(keys), "Missing candidate status")
    return np.array([[d["candidate_status"], d["phase_gate_pass_fraction"],
                      d["candidate_coherence"],d["candidate_max_abs_h"],
                      d["candidate_fusion_weight"]] for d in windows], dtype=np.float64)


def wave_check(x, bank, names=CH, diag=None, present=None, passthrough=()):
    """Preserve exact per-channel, per-window counts before any feature transform."""
    order_check(names)
    require(x.shape==(len(CH),NS), f"{bank}: unexpected shape {x.shape}")
    require(np.isfinite(x).all(), f"{bank}: nonfinite EEG")
    actual = np.ones(len(CH),dtype=bool) if present is None else np.asarray(present, bool)
    require(actual.shape==(len(CH),) and actual.any(), "No observed electrodes")
    y=x.reshape(len(CH),-1,STEP)
    nonflat=np.ptp(y,axis=-1)>0
    typ=np.where(nonflat,0,np.where(y[:,:,0]==0,1,2)).astype(np.uint8)
    require(not np.any(x[~actual]), "Missing electrode is not zero-filled")
    require(nonflat[actual].any(), f"{bank}: no usable signals")
    for c,w in np.argwhere((~nonflat)&actual[:,None]):
        if CH[c] in passthrough and typ[c,w]==1:
            continue
        if diag is not None and typ[c,w]==1:
            covered = [d for d in diag["window_diagnostics"]
                       if d["start_sample"]<(w+1)*STEP and d["start_sample"]+WIN*HZ>w*STEP]
            if covered and all(d["candidate_status"][c] in (BELOW,CLOSED)
                               or (d["candidate_status"][c]==OK and
                                   d["phase_gate_pass_fraction"][c]==0) for d in covered):
                continue
        raise ValueError(f"{bank}: unexplained constant window={w} electrode={CH[c]}")
    return typ


def cohort(root, data):
    """Check every historical split and duplicate/session identities before pairing."""
    for f,h in PINS.items():
        require(sha(root/f)==h, f"Changed input {f}")
    df=pd.read_csv(root/"inputs/expected.csv")
    sp=pd.read_csv(root/"inputs/splits.csv")
    require(not df.duplicated(["pid","session","state"]).any(), "Duplicate state/visit")
    require(not sp.duplicated(["participant_id","fold"]).any(), "Duplicate fold")
    require(df.groupby("pid").diagnosis.nunique().eq(1).all(), "Diagnosis mismatch")
    require(df.groupby("pid").fold.nunique().eq(1).all(), "Fold mismatch")
    require((df.groupby(["pid","state"]).n.transform("size")==df.n).all(), "Missing visits")
    for fold in range(1,11):
        sf=sp[sp.fold.eq(fold)].set_index("participant_id")
        require(set(sf.index)==set(df.pid),"Split identity mismatch")
        role=np.where(df.fold.eq(0),"test",np.where(df.fold.eq(fold),"validation","train"))
        require((sf.loc[df.pid,"split"].to_numpy()==role).all() and
                (sf.loc[df.pid,"label"].to_numpy()==df.diagnosis.to_numpy()).all(),
                f"Historical split disagreement {fold}")
    df["path"]=[str(data/DIRS[(r.state,r.diagnosis)]/r.file) for r in df.itertuples()]
    for loc in DIRS.values():
        actual={str(p) for p in (data/loc).glob("*.edf")}
        require(actual==set(df.loc[df.path.str.startswith(str(data/loc)+"/"),"path"]),
                f"Source file membership changed {loc}")
    df["pair"]=df.pid+"_"+df.session
    df["id"]=df.pair+"_"+df.state
    require((df.file==df.pair+"_task-rest"+df.state.str.upper()+"_eeg.edf").all(),"ID mismatch")
    df["paired"]=df.groupby("pair").state.transform("nunique").eq(2)
    require(len(df)==1064 and df.paired.sum()==1060 and df[df.paired].pid.nunique()==489,
            "Unexpected cohort size")
    pairs=df[df.paired].sort_values(["pid","session","state"]).reset_index(drop=True)
    require(pairs[pairs.fold.eq(0)].pid.nunique()==98, "Holdout mismatch")
    return df, pairs
