"""Check identical source, timing and diagnostic decisions without transferring research IDs."""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,sha,require,as_json,order_check,group_check
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from . import native,steps,locate

OBSERVED=("id","sha","state","diagnosis","fold","paired","seconds","jump_sample_right",
          "lag_500","strong","jump_ch","cut_peak_ch","cut_peak_s","cut_first_s","cut_first11_s",
          "cut_simultaneous","cut_affected","eof_peak_ch","eof_peak_s","eof_first_s","eof_first11_s",
          "eof_simultaneous","eof_affected","step_s","onset_model_s","n_saturations")
NUMERIC=("cut_max_uv","eof_max_uv","pen_max_uv","early_max_uv","uv_per_count","jump_diff_maxch_uv",
         "cut_after_uv","core_score","explained_before","maxdc_uv","candidate_s")
CHANNELS=("id","channel","model","role","n_rail","cut_peak_s","cut_first_s","cut_n200","eof_peak_s",
          "eof_first_s","eof_n200","max_slope_s")


def digest(frame,cols,fmt="%.6f"):
    return sha256(frame.loc[:,list(cols)].to_csv(index=False,float_format=fmt).encode()).hexdigest()


def assemble(args):
    ensure_cpu()
    m,_=checked_files(args)
    d=args.out/"private"
    src=json.loads((args.out/"localization.json").read_text())
    require(all(sha(d/k)==h for k,h in src.items()),"Localization hash drift")
    r=pd.read_csv(d/"recordings.csv")
    c=pd.read_csv(d/"channels.csv")
    require(np.array_equal(m.id,r.id) and np.array_equal(m.sha,r.sha)
            and np.array_equal(c.id.unique(),m.id) and c.model.sum()==1064*22,"Manifest mismatch")
    with np.load(d/"localization.npz",allow_pickle=False) as f:
        order_check(f["ch"])
        require(np.array_equal(f["ids"],m.id) and f["epoch_max"].shape==(len(r),30)
               and f["peak100ms"].shape==(1064,22,80),"Wrong time base")
        t=f["peak100ms"].max(1).reshape(len(r),2,40).max(2)
        require(np.allclose(t,r[["pen_max_uv","cut_max_uv"]],rtol=1e-7),"Invalid peak maps")
    controls=pd.read_csv(d/"preflight.csv")
    require(controls.valid.eq(controls.total).all() and controls.resolved.eq(4).all()
            and controls.targets.eq(22).all(),"Invalid physical signal")
    result=dict(source=src["preflight.csv"],groups=group_check(),n=len(r),decisions=digest(r,OBSERVED),
                channels=digest(c,CHANNELS),n_channel=len(c),code={mod.__name__:sha(mod.__file__)
                for mod in (native,steps,locate)},verification=sha(__file__),
                rounded={name:digest(r,[name],"%.7g") for name in NUMERIC},
                summary={col:[int(r[col].notna().sum()),float(r[col].median())] for col in NUMERIC},
                source_files=src)
    return result


def run(args):
    result=assemble(args)
    name="crosscheck/remote.json" if args.server else "crosscheck/local.json"
    as_json(args.out/name,result)
    if not args.server:
        other=json.loads((args.out/"crosscheck/remote.json").read_text())
        for k,v in result.items():
            if k not in ("rounded","source_files","summary"):
                require(v==other[k],"Mismatch between platforms: "+k)
        diff=[k for k in NUMERIC if result["rounded"][k]!=other["rounded"][k]]
        require(all(np.allclose(result["summary"][k],other["summary"][k],rtol=1.e-7)
                    for k in NUMERIC),"Non-equivalent statistics")
        as_json(args.out/"crosscheck/equivalence.json",dict(n=result["n"],decisions=OBSERVED,
             channel_entries=len(CHANNELS),channel_fields=CHANNELS,rounded_columns=NUMERIC,
             rounding_disagreements=diff,preflight=result["source"],platform_hashes_equal=(
                result["source_files"]==other["source_files"])))
        print("Fields differing at seven significant digits",diff)
    print("VERIFIED",result["n"],result["decisions"],result["n_channel"])


if __name__=="__main__":
    run(parser().parse_args())
