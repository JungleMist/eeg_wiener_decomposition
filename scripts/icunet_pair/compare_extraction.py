"""Compare two separately extracted packs and independent period spectra without refitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from . import periods
from .features import read_pack
from .periods import read_corrected,fingerprint
from .protocol import require,as_json,sha


def main(root):
    df,a,h=read_pack(root)
    _,b,_=read_corrected(root)
    new=root/"recheck"
    q=json.loads((new/"outputs/features/complete.json").read_text())
    src=new/"src/scripts/icunet_pair/features.py"
    old=json.loads((root/"outputs/features/complete.json").read_text())
    require(q["pack_sha"]==sha(new/"outputs/features/pack.npz") and q["code_sha"]==sha(src)
            and q["code_sha"]=="c6a617452dfc16f7020a22ba2475a71f47b51976adb348b70da501bfb62bede7",
            "Changed rechecked code or pack")
    for k in ("digest","source_sha","modules","dimensions","names","banks","ok200","n4"):
        require(q[k]==old[k],"Reprocessed pack provenance mismatch "+k)
    quality=json.loads((new/"outputs/quality/quality.json").read_text())
    require(quality["pack_sha"]==q["pack_sha"],"Recheck lacks quality pass")
    checked={}
    with np.load(new/"outputs/features/pack.npz",allow_pickle=False) as z:
        require(set(z.files)==set(a),"Reprocessing changed feature keys")
        for key in z.files:
            fresh=z[key]
            if key=="occ":
                require(fresh.shape==(len(df),13,30) and np.allclose(fresh,b["occ"],atol=1e-10,rtol=1e-9),
                        "Corrected extractor and independent Welch disagree")
                max_diff=float(np.max(abs(fresh-b["occ"])))
                continue
            require(fresh.dtype==a[key].dtype and fresh.shape==a[key].shape and
                    fingerprint(fresh)==fingerprint(a[key]),"Reprocessing mismatch "+key)
            checked[key]=fingerprint(fresh)
    report=dict(pack=h,variant="full_second_extraction",wave=q["digest"],code=sha(__file__),
        independent_code=sha(periods.__file__),rows=len(df),predictors={k:checked[k] for k in ("X","half")},
        all_unchanged=checked,seconds=q["seconds"],max_abs_occ_difference=max_diff,
        extractor=q["code_sha"],original_extractor=old["code_sha"],rechecked=q["pack_sha"])
    as_json(root/"outputs/physiology/replay.json",report)
    print("EXACT MATCH",report["rows"],len(checked),"fields","Welch discrepancy",max_diff,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    main(cli.parse_args().root)
