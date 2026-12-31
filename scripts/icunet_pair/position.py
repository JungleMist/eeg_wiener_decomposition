"""Exploratory fixed-length check. Compare [0,80) and [40,120) to [20,100)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .boundary import fits
from .design import PRIMARY
from .features import profile
from .middle import BIX, read_middle
from .protocol import CH, ALL, STEP, HZ, NAMES, require, group_check, order_check, sha, as_json
from .quality import check_quality
from .separate import check_audit, load_checked
from .train import digest

START = {"first80": 0, "all80": 20, "last80": 40}
EXTRA = ("first80", "last80")


def cut(bank, name):
    offset = START[name] * HZ
    x = bank[:, :, offset:offset + 80 * HZ]
    require(x.shape == (len(PRIMARY), len(CH), 80 * HZ)
            and np.isfinite(x).all(), "Bad 80 s waveform")
    mask = np.ptp(x.reshape(len(PRIMARY), len(CH), 20, STEP), axis=3) == 0
    require(not mask.any(), "Unexpected flat primary channel in " + name)
    return x, mask


def extract(item):
    root, signature, info, rec, expected = item
    f = root / "outputs/waves" / (rec["id"] + ".npz")
    require(sha(f) == expected, "Changed paired signals")
    group_check()
    z, _, _ = load_checked(f, rec, signature, info)
    order_check(z["ch"])
    require(tuple(z["banks"][BIX]) == PRIMARY and tuple(z["banks"]) == ALL,
            "Wrong component or order")
    x = z["signals"][BIX]
    _, mask = cut(x, "all80")
    features, masks = [], []
    for k in EXTRA:
        sl, flat = cut(x, k)
        masks.append(flat)
        features.append(np.stack([profile(y) for y in sl]))
    return np.stack(features), np.stack(masks), mask


def coverage(df, masks):
    records = []
    for (state, fold), part in df.groupby(["state", "fold"]):
        for h, key in enumerate(EXTRA):
            for j, bank in enumerate(PRIMARY):
                active = ~masks[part.index.to_numpy(), h, j]
                records.append(dict(state=state, fold=fold, subset=key, condition=bank,
                    people=part.pid.nunique(), records=len(part), windows=len(part)*20,
                    actual=len(CH), expected=active.size, nonflat=active.sum(),
                    worst=active.sum(1).min(), fully_flat=(~active.any((1,2))).sum(),
                    **dict(zip(CH, active.sum((0,2))))))
    table = pd.DataFrame(records)
    require(table.expected.sum() == 4664000 and (table.nonflat == table.expected).all()
            and (table.worst == 22).all(), "Equal-duration coverage failure")
    return table


def verified(root, df, center):
    d = root / "outputs/position"
    q = json.loads((d/"receipt.json").read_text())
    require(q["source"] == sha(__file__) and q["pack"] == center["pack"]
            and q["wave"] == center["wave"] and q["center"] == center["result"]
            and q["inputs"] == sha(d/"banks.npz") and q["coverage"] == sha(d/"coverage.csv"),
            "Equal-duration input provenance mismatch")
    with np.load(d/"banks.npz", allow_pickle=False) as z:
        order_check(z["ch"])
        require(tuple(z["banks"]) == PRIMARY and tuple(z["names"]) == NAMES
                and tuple(z["labels"]) == EXTRA and np.array_equal(z["ids"], df.id)
                and not z["flat"].any(), "Wrong 80 s features")
        x = z["X"]
        require(x.shape == (1060, 2, 5, 333) and np.isfinite(x).all(), "Bad 80 s tensor")
        pd.testing.assert_frame_equal(coverage(df, z["flat"]), pd.read_csv(d/"coverage.csv"),
                                      check_dtype=False, check_exact=True)
    return x, q


def prepare(root, workers):
    started = time.monotonic()
    quality = check_quality(root, True)
    df, a, _, _, _, center = read_middle(root)
    rows, info, sig, _ = check_audit(root)
    out = root / "outputs"
    waves = json.loads((out/"audit/waves.json").read_text())
    require(waves["digest"] == sig == center["wave"] == quality["digest"]
            and center["pack"] == quality["pack_sha"] and np.array_equal(df.id, rows.id)
            and quality["groups"] == 220480 and quality["processed"] == 1212640
            and quality["all_flat"] == 0, "Unknown sources or execution coverage")
    d = out / "position"
    d.mkdir(exist_ok=True)
    if not (d/"receipt.json").is_file():
        items = [(root, sig, info, rec, waves["files"][rec["id"]])
                 for rec in df.to_dict("records")]
        outputs = []
        print("START same-duration checks", len(items), flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(extract, items, chunksize=2), 1):
                outputs.append(row)
                if i == 1 or i % 50 == 0 or i == len(items):
                    print("EXTRACTED", i, len(items), round(time.monotonic()-started, 1), flush=True)
        x, flat, central = [np.stack(rows) for rows in zip(*outputs)]
        require(not central.any() and central.size == center["nonflat"], "Central audit changed")
        coverage(df, flat).to_csv(d/"coverage.csv", index=False)
        np.savez(d/"banks.tmp.npz", X=x, flat=flat, ch=CH, names=NAMES, banks=PRIMARY,
                 ids=df.id.to_numpy(str), labels=EXTRA)
        (d/"banks.tmp.npz").replace(d/"banks.npz")
        as_json(d/"receipt.json", dict(source=sha(__file__), pack=center["pack"], wave=sig,
                center=center["result"], inputs=sha(d/"banks.npz"), coverage=sha(d/"coverage.csv"),
                seconds=time.monotonic()-started, total=flat.size, nonflat=int((~flat).sum())))
    x, q = verified(root, df, center)
    print("SEALED same-duration data", x.shape, q["nonflat"], flush=True)
    return df, a, x, q


def run(root, workers, stage):
    df, a, x, q = prepare(root, workers)
    if stage == "prepare":
        return
    dest = root / "outputs/position"
    for i, name in enumerate(EXTRA):
        xx = np.zeros_like(a["X"])
        xx[:, BIX] = x[:, i]
        contract = dict(**digest(q["pack"]), group=name, inputs=q["inputs"], script=sha(__file__))
        r = fits(df, xx, dest/name, contract, workers)
        require(r["fits"] == 231 and r["max_error"] < 1e-4, "Missing temporal fits")
    print("SEALED matched controls", 2*231, flush=True)


if __name__ == "__main__":
    import fcntl
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--stage", choices=["prepare", "all"], default="all")
    args = cli.parse_args()
    with (args.root/"outputs/position.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.workers, args.stage)
