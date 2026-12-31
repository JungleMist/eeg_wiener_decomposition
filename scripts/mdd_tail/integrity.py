"""Independent consistency checks on completed localization and archived channel ledgers.

No EEG inference, training, recalibration or changes to the archived outputs. Rebuild
sample-wise hit maps from run lengths to check the public counts and private lookup.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.icunet_pair.protocol import CH, as_json, group_check, map_channels, order_check, require, sha
from scripts.icunet_pair.study import write_tables
from .inventory import parser

FS = 250
PRIMARY = ("g0.02", "g0.05", "g0.1", "g1")


def verified(root: Path, hashes: dict[str, str]):
    for name, expected in hashes.items():
        require(sha(root / name) == expected, f"Updated input {name}")


def runs_to_events(events, leads, runs):
    """Check event counts without using the original threshold detector."""
    require(len(events) == events.id.nunique() and set(runs.id) <= set(events.id)
            and not leads.duplicated(["id", "channel"]).any(), "Ambiguous event key")
    index = {name: j for j, name in enumerate(CH)}
    groups = dict(list(runs.groupby("id", sort=False)))
    values = leads[leads.model].set_index(["id", "channel"])
    ordered = pd.MultiIndex.from_product([events.id, CH])
    require(len(ordered) == len(values) and ordered.isin(values.index).all(), "Incomplete channel times")
    ordered_values = values.loc[ordered]
    sample_count = 0
    for i, ev in enumerate(events.to_dict("records")):
        sl = slice(i * len(CH), (i + 1) * len(CH))
        columns = ordered_values.iloc[sl]
        order_check(columns.index.get_level_values(1))
        start = 112 * FS
        stop = int(ev["seconds"] * FS)
        require(stop in (30000, 30250), "Not a valid end time")
        mask = np.zeros((22, stop - start), dtype=bool)
        for interval in groups.get(ev["id"], runs.iloc[:0]).itertuples():
            a, b, j = interval.first_sample, interval.stop_exclusive, index[interval.channel]
            pk = round(FS * interval.peak_s)
            require(start <= a <= pk < b <= stop and a / FS == interval.start_s
                    and b / FS == interval.end_exclusive_s and pk / FS == interval.peak_s
                    and interval.duration_ms == 4 * (b-a) and abs(interval.peak_uv) > 200,
                    "Invalid half-open interval")
            require(not mask[j, max(0,a-start-1):b-start+1].any(), "Duplicate or adjacent excursions")
            mask[j, a-start:b-start] = True
        sample_count += mask.size
        if ev["id"] in groups:
            g = groups[ev["id"]]
            pk = np.rint(FS * g.peak_s.to_numpy()).astype(int) - start
            require(np.array_equal(mask.sum(0)[pk], g.n_over200_at_peak), "Bad interval simultaneity")
        for key, end in (("cut", 120 * FS), ("eof", stop)):
            begin = end - 4 * FS
            tag = key + "_"
            x = mask[:, begin-start:end-start]
            count = x.sum(axis=0)
            peak = ev[tag+"peak_sample"]
            name = ev[tag+"peak_channel"]
            p = index[name]
            position = peak - begin
            require(0 <= position < 4*FS and peak / FS == ev[tag+"peak_s"]
                    and columns.iloc[p][tag+"peak_s"] == peak/FS
                    and columns.iloc[p][tag+"uv"] == ev[tag+"peak_uv"]
                    and columns[tag+"uv"].abs().max() == abs(columns.iloc[p][tag+"uv"]),
                    "Inconsistent peak time, lead or magnitude")
            require(np.array_equal(x.sum(axis=1), columns[tag+"n200"])
                    and ev[tag+"max_n"] == count.max() == ev[tag+"max_n_gt200"]
                    and ev[tag+"peak_n"] == count[position] and x.any(1).sum() == ev[tag+"n_any"]
                    and bool(x[p, position]) == (abs(ev[tag+"peak_uv"]) > 200),
                    "Inconsistent counts")
            first = np.flatnonzero(count)
            first_broad = np.flatnonzero(
                np.lib.stride_tricks.sliding_window_view(count >= 11, 5).all(axis=1))
            for indices, field in ((first, "first"), (first_broad, "broad20_first")):
                s = ev[tag+field+"_s"]
                hit = ev[tag+field+"_leads"]
                if not len(indices):
                    require(pd.isna(s) and pd.isna(hit), "Unexpected threshold time")
                    continue
                k = indices[0]
                require(s == (begin + k) / FS and hit.split() == list(np.array(CH)[x[:, k]]),
                        "Incorrect first lead set")
            if len(first):
                require(ev[tag+"first_sample"] == begin + first[0], "Incorrect first sample")
            else:
                require(pd.isna(ev[tag+"first_sample"]), "Nonempty onset in empty window")
    return sample_count


def coverage_record(df, prefix, **meta):
    by_ch = np.vstack([np.fromstring(x, sep=" ", dtype=int) for x in df[prefix+"by_channel"]])
    by_time = [np.fromstring(x, sep=" ", dtype=int) for x in df[prefix+"by_window"]]
    windows = np.array([len(x) for x in by_time])
    valid = df[prefix+"valid"].to_numpy()
    total = df[prefix+"total"].to_numpy()
    all_time = np.concatenate(by_time)
    require(by_ch.shape == (len(df), len(CH)) and all_time.min() >= 0 and all_time.max() <= len(CH)
            and (by_ch >= 0).all() and (by_ch <= windows[:, None]).all()
            and np.array_equal(total, windows * len(CH)) and np.array_equal(by_ch.sum(1), valid)
            and np.array_equal([a.sum() for a in by_time], valid)
            and np.array_equal([a.min() for a in by_time], df[prefix+"min_nonflat"])
            and np.array_equal((by_ch == 0).sum(1), df[prefix+"whole_flat"])
            and np.array_equal(valid + df[prefix+"flat_zero"] + df[prefix+"flat_constant"], total),
            "Inconsistent archive time/channel inventory")
    affected = (by_ch == 0).any(1)
    return dict(**meta, records=len(df), subjects=df.pid.nunique(), windows=windows.sum(),
                valid=valid.sum(), total=total.sum(), zero=df[prefix+"flat_zero"].sum(),
                constant=df[prefix+"flat_constant"].sum(), lowest=all_time.min(),
                channel_records_flat=(by_ch == 0).sum(), records_with_flat=affected.sum(),
                subjects_with_flat=df.loc[affected,"pid"].nunique(),
                all_flat_records=(valid == 0).sum(), all_flat_subjects=df.loc[valid == 0,"pid"].nunique(),
                **dict(zip(CH, by_ch.sum(0))),
                **{f"windows_with_{k}": int(v) for k,v in enumerate(np.bincount(all_time, minlength=23))})


def audit(root):
    private = root / "private"
    load = lambda name: json.loads((root/(name+".json")).read_text())
    read = lambda name: pd.read_csv(private/(name+".csv"))
    m, h, r, l = map(load, ("preflight", "archive", "replay", "localization/events"))
    layout = group_check()
    require(layout == m["gate_configuration"] and m["sha_manifest"] == sha(private/"preflight.csv")
            and m["match_bdf_pids"] == 0 and m["nonoverlap_bdf"] == 601, "Preflight mismatch")
    order_check(m["layout"])
    verified(private, load("localization"))
    verified(private, {n+".csv": digest for n, digest in h["files"].items()})
    verified(private, {"archive.csv": r["history"], "replay.csv": r["audit"],
                       "flat_classified.csv": r["flat"], "recordings.csv": l["source"],
                       "events.csv": l["events"], "excursions.csv": l["detail"]})
    verified(root, {"localization/thresholds.csv": l["thresholds"]})
    pre, archive, flat = map(read, ("preflight","archive","flat_classified"))
    for a,b in pre[["names","indices"]].drop_duplicates().itertuples(index=False):
        require(np.array_equal(map_channels(a.split()), np.fromstring(b, dtype=int, sep=" ")),
                "Lead mapping changed")
    require(pre.present.eq(22).all() and pre.missing.eq(0).all() and pre.padded.eq(0).all()
            and pre.targets.eq(22).all() and pre.planned.eq(4).all() and pre.resolved.eq(4).all()
            and pre.valid.eq(pre.total).all(), "Unexpected source coverage")
    events, leads, runs = map(read, ("events","channels","excursions"))
    base = pre.query("source == 'edf'").set_index("id")
    require(base.index.is_unique and len(events) == l["n"] == len(base) == 1064
            and events.pid.nunique() == 493 and events.strong.sum() == 1056
            and len(runs) == l["intervals"] == 57227 and len(leads) == 30868
            and np.array_equal(events.sha, base.loc[events.id, "sha"])
            and np.array_equal(events.fold, base.loc[events.id, "fold"])
            and np.array_equal(events.jump_sample_right / FS, events.jump_s),
            "Localization cohort mismatch")
    cells = runs_to_events(events, leads, runs)
    primary = archive[archive.phase.isin(PRIMARY)]
    require(len(primary) == r["n"] == 4256 and not primary.duplicated(["id","phase"]).any()
            and all(set(d.id) == set(base.index) for _,d in primary.groupby("phase"))
            and np.array_equal(primary.raw_sha, base.loc[primary.id,"sha"])
            and primary.groups.eq(primary.expected_groups).all() and primary.groups.sum() == r["groups"]
            and primary.model_channels.eq(22).all() and primary.pre_gate.eq(22).all()
            and primary.failed.sum() == primary.missing.sum() == primary.nonfinite.sum() == 0
            and primary.processed.sum() + primary.unstable.sum() == r["status_matched"]
            and max(r["s_error"],r["c_error"]) <= .500001, "Archive scope or diagnostics drift")
    require(not flat.duplicated(["id","phase","channel","index4"]).any()
            and flat.channel.isin(CH).all() and flat.index4.between(0,29).all()
            and r["phase_flat"] == flat.reason.value_counts().to_dict()
            and len(flat) == (primary.coh_total - primary.coh_valid).sum(), "Unexplained constants")
    tallies = flat.groupby(["id","phase","channel"]).size().unstack(fill_value=0).reindex(
        index=pd.MultiIndex.from_frame(primary[["id","phase"]]),columns=CH,fill_value=0).to_numpy()
    require(np.array_equal(tallies, 30-np.array([np.fromstring(x,sep=" ",dtype=int)
                                                 for x in primary.coh_by_channel])),
            "Missing cause of a lost channel")
    records = []
    for (source, state, fold), d in pre.fillna({"fold":-1}).groupby(["source","state","fold"]):
        records.append(coverage_record(d,"",source=source,state=state,fold=int(fold),phase="input",
                                       band="raw",primary=source=="edf"))
    for (state, fold, phase), d in archive.groupby(["state","fold","phase"]):
        for tag in ("spec","coh"):
            records.append(coverage_record(d,tag+"_",source="edf",state=state,fold=int(fold),
                                           phase=phase,band=tag,primary=phase in PRIMARY))
    population = primary[primary.coh_whole_flat.gt(0)]
    return pd.DataFrame(records), dict(events=len(events), leads=len(leads), intervals=len(runs),
        verified_tail_cells=cells, layout=layout, shared_phases=list(PRIMARY), checks=sha(__file__),
        affected_records=population.id.nunique(), affected_people=population.pid.nunique(),
        source={key:sha(root/(key+".json")) for key in
                ("preflight","archive","replay","localization/events","localization")})


def run(args):
    root=args.out
    table, proof=audit(root)
    directory=root/"integrity"
    directory.mkdir(parents=True,exist_ok=True)
    write_tables(directory, {"coverage":table})
    as_json(directory/"receipt.json",{**proof,"hashes":{"coverage.csv":sha(directory/"coverage.csv")}})
    print("VERIFIED",len(table),{k:v for k,v in proof.items() if isinstance(v,int)})


if __name__=="__main__":
    run(parser().parse_args())
