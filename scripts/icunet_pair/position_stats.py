"""Time-matched, paired contrasts. No parameter selection or refitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import position
from .alignment import samples
from .attribution import GROUPS, OCC, POST, positive_prob, signed_units, contrast_stats
from .design import TASKS, DETAILED, PRIMARY, parts
from .middle import read_middle
from .position import START, EXTRA, verified
from .protocol import ALL, as_json, require, sha
from .statistics import safe_corr, est
from .study import write_tables, Population
from .temporal_alignment import rank_estimate
from .train import digest, completed, path
from .verify_results import check_artifacts


def dominance(pop, data, name):
    """Measure concentration on the linear scale, retaining any negative values."""
    q = data[:, ALL.index("raw")].mean(axis=-1)
    x = pop.average_delta(q)
    ix = int(np.argmax(np.abs(x)))
    mass = abs(x).sum()
    require(mass > 0, "No changes on the linear scale")
    return dict(**pop.metadata, subset=name, mean=x.mean(), median=np.median(x),
                largest_abs=abs(x[ix]), largest_abs_fraction=abs(x[ix])/mass,
                largest_signed_fraction=x[ix]/x.sum() if x.sum() != 0 else np.nan,
                without_largest=np.delete(x, ix).mean(), db=pop.alpha(q).mean(),
                db_without_largest=np.delete(pop.alpha(q), ix).mean())


def parameters(out, q, audit):
    contracts = {}
    for label in EXTRA:
        folder = out/"position"/label
        stage = json.loads((folder/"sealed.json").read_text())
        contract = dict(**digest(q["pack"]), group=label, inputs=q["inputs"], script=sha(position.__file__))
        require(stage["contract"] == contract and stage["fits"] == 231 and stage["max_error"] < 1e-4,
                "Mismatched fitted models")
        contracts[label] = (folder, contract)
    contracts["all80"] = (out/"middle/all80", audit["stages"]["all80"]["contract"])
    return contracts


def obtain(pop, df, c, task, tag, contracts, anchor, data):
    folder, contract = contracts[tag]
    for f in pop.folds:
        key = (f, task, c, "full")
        m = completed(path(folder, key), contract)
        require(m and m["job"] == list(key) and m["threads"] == 1 and m["rounds"] == 100,
                "Unverified position model")
    z = pop.read(folder, df, task, c)
    p = positive_prob(pop, z, task)
    met, loss, auc = pop.boot.metrics(p)
    target = np.tile([1, 0], pop.n) if task == "state" else pop.y
    require(abs(roc_auc_score(target, p.ravel()) - met["auc"]) < 1e-10,
            "Independent AUROC discordance")
    signed, mag = signed_units(pop, z, task)
    n = len(parts(c))
    occ = signed[:, np.tile(OCC, n)].sum(1)
    post = signed[:, np.tile(POST, n)].sum(1)
    fp = signed[:, np.tile(GROUPS["fp_delta"], n)].sum(1)
    row = dict(**pop.metadata, task=task, condition=c, subset=tag,
               n_mdd=int(pop.y.sum()), start=START[tag], **met,
               **contrast_stats(pop, task, occ, "signed_occ"),
               **contrast_stats(pop, task, post, "signed_post"),
               **contrast_stats(pop, task, fp, "signed_fp_delta"),
               share_first=mag[:, :333].sum()/mag.sum(),
               share_activity=mag[:, np.tile(GROUPS["activity"], n)].sum()/mag.sum(),
               share_all_fp=mag[:, np.tile(GROUPS["fp_all"], n)].sum()/mag.sum())
    if task == "state":
        if c in PRIMARY:
            d = pop.alpha(data[:, ALL.index(c)].mean(-1))
            row.update(pop.boot.mean("db", d), db_oz=safe_corr(d, anchor))
        r = safe_corr(occ, anchor)
        b = samples(pop.boot.w, occ, anchor)
        row.update(oz_db=anchor.mean(), **rank_estimate("occ_oz", r, b))
    else:
        r, b = None, None
        row["cross_auc"] = pop.boot.auc(pop.avg(z["px"]))[0]
    return row, (loss, auc, occ, r, b, met["auc"])


def compare(pop, u, v):
    a, b, s, x, i, left_auc = u
    c, d, t, y, j, right_auc = v
    r = dict(**est("delta_auc", left_auc - right_auc, b - d), **pop.boot.mean("delta_loss", a - c))
    if x is not None:
        r.update(pop.boot.mean("delta_signed_occ", s - t))
        r.update(rank_estimate("delta_rho", x - y, i - j))
    return r


def run(root):
    df, a, _, _, _, center = read_middle(root)
    out = root / "outputs"
    _, q = verified(root, df, center)
    qc = json.loads((out/"quality/quality.json").read_text())
    old = check_artifacts(out/"boundary_summary", "boundary.json", "hashes")
    prior = check_artifacts(out/"temporal_alignment", "receipt.json", "hashes")
    require(used_same_inputs(qc, q, old, prior), "Source or coverage changed")
    contracts = parameters(out, q, old)
    ref = pd.read_csv(out/"boundary_summary/temporal.csv").query("subset=='all80'").set_index(
        ["split", "task", "condition"])
    ref_oz = pd.read_csv(out/"temporal_alignment/by_duration.csv").query(
        "subset=='all80'").set_index(["split", "condition"])
    measured, contrast, extreme = [], [], []
    for split in ("dev", "test"):
        pop = Population(df, split)
        extreme.append(dominance(pop, a["occ"], "all120"))
        results = {}
        for tag, sec in START.items():
            windows = slice(sec//4, sec//4+20)
            anchor = pop.alpha(a["oz"][:, windows, 2].mean(-1))
            data = a["occ"][:, :, windows]
            extreme.append(dominance(pop, data, tag))
            for t in TASKS:
                for c in DETAILED:
                    row, res = obtain(pop, df, c, t, tag, contracts, anchor, data)
                    if tag == "all80":
                        prev = ref.loc[split, t, c]
                        require(all(abs(row[k]-prev[k]) < 1e-8 for k in
                                ("auc", "loss", "signed_occ", "share_first")), "Central replay mismatch")
                        if t == "state":
                            require(abs(row["occ_oz"]-ref_oz.loc[(split,c),"occ_oz"]) < 1e-8,
                                    "Different matched Oz")
                    results[tag,t,c] = (row, res)
                    measured.append(row)
            print("VERIFIED", split, tag, len(measured), flush=True)
        for t in TASKS:
            for c in DETAILED:
                for left, right in (("first80","all80"), ("last80","all80"), ("last80","first80")):
                    _, a1 = results[left,t,c]
                    _, a2 = results[right,t,c]
                    z = compare(pop, a1, a2)
                    contrast.append(dict(**pop.metadata, task=t, left=left, right=right,
                                         first=c, second=c, **z))
            for k in START:
                _, a1 = results[k,t,"g01"]
                _, a2 = results[k,t,"ic"]
                z = compare(pop, a1, a2)
                contrast.append(dict(**pop.metadata, task=t, left=k, right=k, first="g01", second="ic", **z))
    folder = out/"position_summary"
    write_tables(folder, dict(position=measured, position_contrasts=contrast, concentration=extreme))
    shutil.copyfile(out/"position/coverage.csv", folder/"coverage.csv")
    as_json(folder/"receipt.json", dict(pack=q["pack"], inputs=q, code=sha(__file__), extra_fits=462,
            models_verified=693, reference=sha(out/"boundary_summary/boundary.json"),
            hashes={f.name:sha(f) for f in folder.glob("*.csv")}))
    print("SEALED position checks", len(measured), len(contrast), flush=True)


def used_same_inputs(qc, q, old, prior):
    return (qc["pack_sha"] == q["pack"] == old["pack"] == prior["pack"]
            and qc["groups"] == 220480 and qc["processed"] == 1212640 and not qc["all_flat"]
            and q["nonflat"] == q["total"] == 4664000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    run(cli.parse_args().root)
