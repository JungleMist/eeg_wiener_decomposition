"""Post-hoc robustness of the Oz anchor to trimming both the model and the reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alignment import samples
from .attribution import OCC, POST, signed_units
from .boundary import Group, LABELS
from .design import PRIMARY, DETAILED, parts
from .middle import read_middle, BORDER
from .protocol import ALL, CH, as_json, group_check, require, sha
from .statistics import safe_corr, est
from .study import trajectory_corr, write_tables
from .train import path, digest, completed
from .verify_results import check_artifacts


def rank_estimate(name, obs, boot):
    valid = np.isfinite(boot)
    if not np.isfinite(obs) or valid.mean() < .98:
        # A group of unused alpha columns can have identically zero SHAP.
        return {name: np.nan, name + "_lo": np.nan, name + "_hi": np.nan,
                name + "_valid": int(valid.sum())}
    return {**est(name, obs, boot[valid]), name + "_valid": int(valid.sum())}


def trim_reference(a, keep, middle):
    """Select the same paired rows and the same 4 s periods as the prediction arm."""
    window = slice(BORDER, -BORDER) if middle else slice(None)
    oz = a["oz"][keep, window, 2]
    occ = a["occ"][keep, :, window]
    require(oz.shape == (int(keep.sum()), 20 if middle else 30)
            and occ.shape == (len(oz), len(ALL), oz.shape[1])
            and np.isfinite(oz).all() and np.isfinite(occ).all(),
            "Misaligned temporal anchor")
    return oz, occ


def analyze(pop, subjects, folder, contract, subset, oz, occ, reference, results, diffs):
    anchor = pop.alpha(oz.mean(axis=1))
    common = dict(**pop.metadata, subset=subset)
    compare = {}
    for c in DETAILED:
        for f in pop.folds:
            key = (f, "state", c, "full")
            d = completed(path(folder, key), contract)
            require(d and d["job"] == list(key), "Unsealed state model")
        z = pop.read(folder, subjects, "state", c)
        signed = signed_units(pop, z, "state")[0]
        v = signed[:, np.tile(OCC, len(parts(c)))].sum(1)
        post = signed[:, np.tile(POST, len(parts(c)))].sum(1)
        row = reference.loc[(pop.split, subset, c)]
        require(abs(v.mean() - row.signed_occ) < 1e-8 and abs(post.mean() - row.signed_post) < 1e-8,
                "Misaligned SHAP contrast")
        out = dict(**common, condition=c, oz_db=anchor.mean(), signed_occ=v.mean(),
                   signed_post=post.mean(), pos=(v > 0).sum(), tied=(v == 0).sum())
        endpoints = {"occ_oz": v, "post_oz": post}
        if c in PRIMARY:
            track = occ[:, ALL.index(c)]
            direct = pop.alpha(track.mean(1))
            require(abs(row.db - direct.mean()) < 1e-8, "Different signal period")
            tr = trajectory_corr(track, oz)
            endpoints["db_oz"] = direct
            out.update(db=direct.mean(), track_ec=pop.avg(tr[pop.ec]).mean(),
                       track_eo=pop.avg(tr[pop.eo]).mean())
        for name, y in endpoints.items():
            obs = safe_corr(y, anchor)
            draws = samples(pop.boot.w, y, anchor)
            out.update(rank_estimate(name, obs, draws))
            compare[c, name] = obs, draws
        results.append(out)
    for left, right, metrics in (("g01", "ic", ("occ_oz", "post_oz")),
                                 ("g01_s", "ic_u", ("occ_oz", "db_oz")),
                                 ("g01_c", "ic_r", ("occ_oz", "db_oz"))):
        for name in metrics:
            a, x = compare[left, name]
            b, y = compare[right, name]
            diffs.append(dict(**common, left=left, right=right, endpoint=name,
                              **rank_estimate("difference", a - b, x - y)))


def main(root):
    df, a, _, valid, _, center = read_middle(root)
    dest = root / "outputs"
    tag = "boundary_summary"
    audit = check_artifacts(dest / tag, "boundary.json", "hashes")
    other = check_artifacts(dest / "alignment", "alignment.json", "hashes")
    qc = json.loads((dest / "quality/quality.json").read_text())
    require(center == audit["centering"] and other["pack"] == audit["pack"] == qc["pack_sha"]
            and qc["groups"] == 220480 and qc["processed"] == 1212640 and not qc["all_flat"],
            "Inconsistent waveform audit")
    group_check()
    coverage = pd.read_csv(dest / tag / "central_coverage.csv")
    require(coverage.expected.sum() == 2332000 and (coverage.nonflat == coverage.expected).all()
            and (coverage.worst == len(CH)).all()
            and (coverage[list(CH)].to_numpy() == coverage.windows.to_numpy()[:, None]).all(),
            "Unusable central waveforms")
    ref = pd.read_csv(dest / tag / "temporal.csv").query("task=='state'").set_index(
        ["split", "subset", "condition"])
    data, diffs = [], []
    for subset in LABELS:
        limited = subset.startswith("limited")
        keep = valid if limited else np.ones(len(df), dtype=bool)
        subjects = df[keep].reset_index(drop=True)
        oz, occ = trim_reference(a, keep, subset.endswith("80"))
        folder = dest / "models" if subset == "all120" else dest / "middle" / subset
        contract = digest(center["pack"])
        if subset != "all120":
            updated = audit["stages"][subset]["contract"]
            require(all(updated[k] == val for k, val in contract.items()) and
                    updated["central"] == center["result"] and updated["group"] == subset,
                    "Different learner for temporal check")
            contract = updated
        for split in ("dev", "test"):
            pop = Group(subjects, split, limited)
            analyze(pop, subjects, folder, contract, subset, oz, occ, ref, data, diffs)
        print("AUDITED matching Oz durations", subset, len(data), flush=True)
    primary = pd.DataFrame(data).query("subset=='all120'").set_index(["split", "condition"])
    old = pd.read_csv(dest / "alignment/alignment.csv").set_index(["split", "condition"])
    for col in ("occ_oz", "post_oz", "db_oz"):
        require(np.allclose(primary[col], old.loc[primary.index, col],
                            rtol=0, atol=1e-9, equal_nan=True), "Original alignment changed")
    folder = dest / "temporal_alignment"
    write_tables(folder, {"by_duration": data, "between": diffs})
    as_json(folder / "receipt.json", dict(pack=audit["pack"], code=sha(__file__),
            reference=sha(dest / tag / "boundary.json"), alignment=sha(dest / "alignment/alignment.json"),
            state_models=11 * len(DETAILED) * len(LABELS),
            hashes={p.name: sha(p) for p in folder.glob("*.csv")}))
    print("SEALED time-matched reference", len(data), len(diffs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    main(cli.parse_args().root)
