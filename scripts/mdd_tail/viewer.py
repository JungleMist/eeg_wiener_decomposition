"""Render an entirely offline private trace viewer. Each file contains original codes, not names."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import base64
import json
import os
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,sha,require,as_json
from scripts.icunet_pair.source import ensure_cpu
from .steps import locked_fit,fit_criteria,FS
from .native import read,source_check
from .inventory import checked_files,parser


def b64(x):
    return base64.b64encode(x.tobytes(order="C")).decode("ascii")


def traces(job):
    seq,row,path=job
    r=read(row["path"],state=row["state"],expect=row["sha"])
    source_check(r)
    f,coef,unit,pred=locked_fit(r.x)
    idx=r.picks
    values=r.digital[idx,112*FS:].astype("<i2")
    # Check all exported codes against measured microvolts, not a rounded summary.
    x=values*r.step[idx,None]+r.location[idx,None]
    require(np.array_equal(x,r.x[:,112*FS:]),"Trace conversion lost precision")
    cut=x[:,4*FS:8*FS]
    peak=int(abs(cut).max(1).argmax())
    strong=fit_criteria(f)
    require(strong==row["strong"] and f["lag_500"]==row["lag_500"] and
            abs(abs(cut).max()-row["cut_max_uv"])<.00001,"Trace source disagrees with summary")
    file=path/"signals"/f"{seq:04d}.js"
    data=dict(index=seq,code=b64(values),gain=r.step[idx].tolist(),offset=r.location[idx].tolist(),
              seconds=r.secs,jump=int(f["jump_sample_right"])-112*FS,coef=coef.tolist() if strong else [],
              template=b64(unit.astype("<f4")) if strong else "",lag=int(f["lag_500"]),peak=peak)
    file.write_text("window.showTrace("+json.dumps(data,separators=(",",":"))+")\n")
    return sha(file)


def run(args):
    ensure_cpu()
    df,_=checked_files(args)
    p=args.out/"private"
    require(sha(p/"recordings.csv")==json.loads((args.out/"localization.json").read_text())["recordings.csv"],
            "Changed recording manifest")
    s=pd.read_csv(p/"recordings.csv")
    s=s.merge(df[["id","path"]],on="id",validate="one_to_one")
    s=s.sort_values(["pid","session","state"]).reset_index(drop=True)
    folder=p/"signals"
    folder.mkdir(exist_ok=True)
    rows=[]
    items=[]
    for i,r in enumerate(s.to_dict("records")):
        rows.append([r["pid"],r["session"],r["state"],int(r["diagnosis"]),int(r["seconds"]),
                     r["cut_peak_ch"],round(r["cut_max_uv"],3),bool(r["strong"]),
                     round(r["explained_before"],6),int(r["fold"]),r["jump_s"]])
        items.append((i,r,p))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        keys=list(pool.map(traces,items,chunksize=5))
    example=s[(s.state=="ec")&(s.diagnosis==1)&s.strong&(s.seconds==121)]
    first=int(((example.cut_max_uv-7050).abs()+50000*(example.jump_s-120.016).abs()).idxmin())
    (p/"catalog.js").write_text("window.catalog="+json.dumps(dict(rows=rows,channels=CH,start=first),
                                    ensure_ascii=False,separators=(",",":"))+"\n")
    as_json(p/"signals.json",dict(catalog=sha(p/"catalog.js"),keys=keys,source=sha(p/"recordings.csv")))
    install(p)
    print("VERIFIED",len(rows),"250Hz × 22 EEG traces")


def event_index(p):
    """Keep the ledger's original physical row order, which differs from the viewer."""
    receipt=json.loads((p.parent/"localization/events.json").read_text())
    measured=json.loads((p/"signals.json").read_text())
    require(sha(p/"events.csv")==receipt["events"] and receipt["source"]==measured["source"]
            and sha(p/"catalog.js")==measured["catalog"],"Stale ledger or catalog")
    events=pd.read_csv(p/"events.csv",dtype={"pid":str,"session":str})
    catalog=json.loads((p/"catalog.js").read_text().removeprefix("window.catalog="))
    order={(r.pid,r.session,r.state):i+2 for i,r in enumerate(events.itertuples())}
    require(len(events)==len(catalog["rows"])==len(order) and
            len((p/"events.csv").read_text().splitlines())==len(events)+1,"Ambiguous event rows")
    lines=[]
    for row in catalog["rows"]:
        line=order[tuple(row[:3])]
        r=events.iloc[line-2]
        require(r.cut_peak_channel==row[5] and abs(abs(r.cut_peak_uv)-row[6])<.000501
                and r.strong==row[7] and r.diagnosis==row[3] and r.seconds==row[4]
                and abs(r.jump_s-row[10])<1.e-7,"Incorrect event-to-trace mapping")
        lines.append(line)
    require(sorted(lines)==list(range(2,len(events)+2)),"Repeated event row")
    return "window.eventLines="+json.dumps(lines,separators=(",",":"))+"\n"


def marker_index(p):
    """Index the early and post-subtraction peaks in verified event-table order."""
    rec=json.loads((p.parent/"residuals/receipt.json").read_text())
    require(sha(p/"residual_peaks.csv")==rec["private"]["residual_peaks.csv"] and
            sha(p/"localization.npz")==rec["source"],"Changed residual evidence")
    events=pd.read_csv(p/"events.csv")
    a=pd.read_csv(p/"residual_peaks.csv").set_index(["window","id"])
    require(a.index.is_unique and events.id.is_unique,"Ambiguous peak rows")
    early,sub=[a.loc[k].loc[events.id] for k in ("interior","cut_sub")]
    b=pd.read_csv(p/"recordings.csv").set_index("id").loc[events.id]
    require(np.allclose(abs(early.peak_uv),events.early_max_uv,atol=1.e-6,rtol=1.e-10) and
            np.allclose(abs(sub.peak_uv),b.cut_after_uv,atol=1.e-6,rtol=1.e-10) and
            (early.time>=0).all() and (early.time<100).all() and
            (sub.time>=116).all() and (sub.time<120).all() and
            np.array_equal(sub.strong,events.strong),"Peak details no longer agree")
    def mark(r):
        return [CH.index(r.lead),round(r.time*FS),float(r.peak_uv)]
    markers=[[mark(i),mark(j) if j.strong else None] for i,j in zip(early.itertuples(),sub.itertuples())]
    return "window.peakMarkers="+json.dumps(markers,separators=(",",":"),allow_nan=False)+"\n"


def install(p):
    here=Path(__file__).parent/"web"
    (p/"event_index.js").write_text(event_index(p))
    os.chmod(p/"event_index.js",0o600)
    (p/"markers.js").write_text(marker_index(p))
    os.chmod(p/"markers.js",0o600)
    for name in ("index.html","viewer.js","screen.css"):
        shutil.copyfile(here/name,p/name)
        os.chmod(p/name,0o600)


if __name__=="__main__":
    p=parser();p.add_argument("--assets-only",action="store_true")
    args=p.parse_args()
    if args.assets_only:install(args.out/"private")
    else:run(args)
