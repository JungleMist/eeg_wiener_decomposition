"""Verify the local receipts and the published aggregate-only report pack.

The verifier has no network or model-loading code. File selection is by explicit
allowlist and recorded digests, never by recursively adding the study directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
import pandas as pd

from scripts.icunet_pair.protocol import CH, require, order_check, group_check, sha, as_json
from . import integrity, render
from .inventory import DEFAULT

MODULE=Path(__file__).resolve().parent
PDF="MDD_EC_EO_ECMAD_brief.pdf"
BUNDLE="MDD_EC_EO_ECMAD_audit.zip"
STAGES=("evidence","fractional","ordering","spatial","timebase","residuals",
        "history","temporal","comparability","dependents","scope","integrity","technical_groups",
        "technical","injections","verified","paired_summary","periods","arch_summary","additional",
        "controls","robustness","stratified/saved","stratified/legacy","stratified/paired",
        "dose","independent","stratified/lattice","crossed")
AUXILIARY=("localization/events.json","localization/thresholds.csv","evidence/workbook.json",
        "evidence/workbook.csv","preflight.json","replay.json","crosscheck/equivalence.json",
        "figures/origin.json","evidence/modal_trace.csv")
DEFERRED={"dose","independent","stratified/lattice","crossed"}
PATTERN=re.compile(r"(?i)(?:/Users/|/home/|sub-\d{3,}|ses-\d+_|\.edf\b|\.bdf\b|(?:\b[\w.-]+)@[\w.-]+\.[a-z]+)")
PRIVATE={"pid","id","session","subject","subject_id","participant_id","patient_id",
         "participant","recording_id","patient","birthdate","path","filename","file","dob","raw_path"}


def safe_path(name):
    p=PurePosixPath(name)
    require(p.as_posix()==name and not p.is_absolute() and ".." not in p.parts
            and p.parts and not any(x.startswith(".") or x.lower()=="private" for x in p.parts)
            and "\\" not in name and ":" not in name and "\n" not in name,
            "Unsafe package path")
    require(p.suffix in (".pdf",".md",".html",".png",".csv",".json")
            or name=="SHA256SUMS","Unexpected package extension")


def safe_bytes(name,content):
    safe_path(name)
    require(len(content)>0,"Empty package member "+name)
    if name.endswith(".pdf"):
        require(name==PDF and content.startswith(b"%PDF-"),"Invalid PDF")
    elif name.endswith(".png"):
        require(name.startswith("figures/") and content.startswith(b"\x89PNG\r\n\x1a\n"),"Invalid chart")
    else:
        txt=content.decode("utf-8")
        require(PATTERN.search(txt) is None, "Identifier or absolute local path in "+name)
        if name.endswith(".csv"):
            header=txt.splitlines()[0].casefold().replace('"','').split(",")
            require(not PRIVATE.intersection(header) and len(header)==len(set(header)),
                    "Identifying or duplicate column in "+name)
        if name.endswith(".html"):
            require(not re.search(r'(?i)\b(?:src|poster)\s*=\s*["\'](?:https?:|file:|//)',txt),
                    "External visual or script reference")
        if name.endswith(".json"):
            json.loads(txt)


def json_file(p):
    return json.loads(p.read_text())


def masks(root):
    local=json_file(root/"private/mask_plan.json")
    common={k:local[k] for k in ("jobs","order","source","settings","preflight")}
    key=hashlib.sha256(json.dumps(common,sort_keys=True).encode()).hexdigest()
    # This matches the logged DERIVED line, not a file copied to the server.
    require(key=="cfa443922c1ce7d1786ea7a72b426c7958efdf704e74773a4d1c3b7aaec8b0b0",
            "Design differs from the originally checked 3090 trial")
    proof=root/"independent/mask_proof.csv"
    if proof.exists():
        df=pd.read_csv(root/"private/recordings.csv").query("state=='ec'").sort_values(["pid","session"])
        old=pd.read_csv(root/"private/mask_audit.csv",dtype={"windows":str})
        evidence=pd.read_csv(proof)
        require(set(evidence.method)=={"classifier","cluster","native"} and
                not old.duplicated(["id","method"]).any(),"Missing mask definition")
        for r in evidence.itertuples():
            v=old[old.method==r.method].set_index("id").loc[df.id]
            bit=np.array([list(z) for z in v.windows],dtype=np.uint8)
            digest=hashlib.sha256(np.packbits(bit,axis=None).tobytes()).hexdigest()
            require(bit.shape==(534,30) and (bit<=1).all() and bit.sum()==r.kept
                    and ((bit.sum(1)>=5).sum()==r.retained) and digest==r.sha,
                    f"Different 4 s mask for {r.method}")
    return key


def check_viewer(p,catalog):
    """Read back the packed integer samples in the same channel/sample order as the UI."""
    refs=pd.read_csv(p/"events.csv")
    rows=json.loads((p/"event_index.js").read_text().removeprefix("window.eventLines="))
    markers=json.loads((p/"markers.js").read_text().removeprefix("window.peakMarkers="))
    max_error=0.
    count=0
    for i,number in enumerate(rows):
        e=refs.iloc[number-2]
        r=catalog["rows"][i]
        code=(p/"signals"/f"{i:04d}.js").read_text().strip()
        d=json.loads(code.removeprefix("window.showTrace(").removesuffix(")"))
        require(d["index"]==i and d["seconds"]==e.seconds==r[4] and
                d["jump"]+28000==e.jump_sample_right,"Broken waveform association")
        z=np.frombuffer(base64.b64decode(d["code"],validate=True),"<i2").reshape(22,-1)
        a=z*np.asarray(d["gain"])[:,None]+np.asarray(d["offset"])[:,None]
        require(a.shape==(22,250*(e.seconds-112)) and np.isfinite(a).all(),"Wrong viewer sample count")
        cut=a[:,1000:2000]
        j,k=np.unravel_index(np.argmax(abs(cut)),cut.shape)
        require(j==d["peak"] and CH[j]==e.cut_peak_channel and e.cut_peak_sample==k+29000 and
                abs(cut[j,k]-e.cut_peak_uv)<1.e-5,"Displayed peak differs from event table")
        m=markers[number-2][1]
        require(bool(m)==bool(e.strong)==bool(d["template"]),"Residual was shown on unsupported data")
        if m:
            j,k,v=m
            u=np.frombuffer(base64.b64decode(d["template"],validate=True),"<f4")
            require(u.shape==(2000,) and len(d["coef"])==22,"Invalid template length")
            y=a.copy()
            y[:,-2000:]-=np.asarray(d["coef"])[:,None]*u
            actual=y[j,k-28000]
            max_error=max(max_error,abs(actual-v),abs(abs(y[:,1000:2000]).max()-abs(v)))
            require(max_error<.01,"Displayed residual differs by more than 0.01 uV")
            count+=1
    require(count==1056,"Incomplete residual series")
    return float(max_error)


def local_ledger(root):
    frame,proof=integrity.audit(root)
    pd.testing.assert_frame_equal(pd.read_csv(root/"integrity/coverage.csv"),frame,
                                  check_dtype=False,check_exact=True)
    summary=json_file(root/"integrity/receipt.json")
    require(all(summary[k]==v for k,v in proof.items()),"Inconsistent interval or coverage receipt")
    p=root/"private"
    v=json_file(p/"signals.json")
    require(v["source"]==sha(p/"recordings.csv") and v["catalog"]==sha(p/"catalog.js")
            and len(v["keys"])==1064 and all(sha(p/"signals"/f"{i:04d}.js")==code
                                         for i,code in enumerate(v["keys"])), "Trace file drift")
    catalog=json.loads((p/"catalog.js").read_text().removeprefix("window.catalog="))
    order_check(catalog["channels"])
    require(len(catalog["rows"])==1064 and 0<=catalog["start"]<1064,"Catalog mismatch")
    from .viewer import event_index,marker_index
    require((p/"event_index.js").read_text()==event_index(p),"Event lookup does not reproduce")
    require((p/"markers.js").read_text()==marker_index(p),"Measured peaks do not reproduce")
    proof["viewer_peak_error_uv"]=check_viewer(p,catalog)
    for asset in ("index.html","screen.css","viewer.js"):
        require(sha(p/asset)==sha(MODULE/"web"/asset),"Outdated viewer")
    return proof


def old_results(root,receipts):
    count=0
    for section in ("scope","history","stratified/saved"):
        files=receipts[section]["inputs"]
        integrity.verified(root.parent,files)
        count+=len(files)
    a=root.parent/"tdbrain_clustering"
    for name,code in receipts["technical_groups"]["inputs"].items():
        base=root if name in ("preflight.json","localization.json") else a/"features" if name=="fingerprint.json" else a
        require(sha(base/name)==code,"Changed clustering evidence "+name)
        count+=1
    return count


def participants(root):
    d=pd.read_csv(root/"private/recordings.csv")
    require(d.groupby("pid").fold.nunique().eq(1).all()
            and (d.groupby("state").size().to_dict()=={"ec":534,"eo":530})
            and sum(d.paired)==1060 and d[d.paired].pid.nunique()==489,"Subject counts drifted")
    o=d.assign(early=d.jump_s<120.1)
    for target in (d,d[d.strong]):
        times=np.unique(target.jump_sample_right.to_numpy(dtype=int))
        gaps=np.diff(times)
        largest=np.argmax(gaps)
        require(np.isclose(target.jump_s,target.jump_sample_right/250.,atol=1.e-8,rtol=0).all()
                and len(np.flatnonzero(gaps==gaps[largest]))==1 and
                tuple(times[largest:largest+2])==(30015,30106),
                "Measured delay split is not in the largest gap")
    require(o.groupby("pid").early.nunique().eq(1).all() and o[o.diagnosis==1].early.all()
            and o[o.early & (o.diagnosis==0)].pid.nunique()==20,
            "Unexpected timing overlap")
    q={}
    for state,g in d.groupby("state"):
        n=lambda k,t:int(g[k+"_max_uv"].gt(t).sum())
        q[state]=[n("cut",200),n("eof",200),n("eof",1000)]
    require(q=={"ec":[530,534,534],"eo":[522,527,527]},"Clinical window totals drifted")
    return q


def checked_tables(root,preliminary):
    items=set(AUXILIARY)
    receipts={}
    for stage in STAGES:
        if preliminary and stage in DEFERRED and not (root/stage/"receipt.json").exists():
            continue
        ref=stage+"/receipt.json"
        q=receipts[stage]=json_file(root/ref)
        items.add(ref)
        require(bool(q["hashes"]),"Empty receipt "+stage)
        for part,digest in q["hashes"].items():
            require(Path(part).name==part and part.endswith(".csv") and
                    sha(root/stage/part)==digest,"Damaged table "+stage+"/"+part)
            items.add(stage+"/"+part)
    for name,ref in (("evidence/workbook.csv","evidence/workbook.json"),
                     ("localization/thresholds.csv","localization/events.json")):
        key="table" if name.startswith("evidence") else "thresholds"
        require(sha(root/name)==json_file(root/ref)[key],"Changed table "+name)
    integrity.verified(root,json_file(root/"figures/origin.json")["hashes"])
    return items,receipts


def server_proofs(root,q):
    a=json_file(root/"crosscheck/equivalence.json")
    require(a["n"]==1064 and a["rounding_disagreements"]==[] and
            a["preflight"]==sha(root/"private/preflight.csv"),"Timing reconciliation failure")
    left,right=(json_file(root/"crosscheck"/(key+".json")) for key in ("local","remote"))
    require(all(left[k]==right[k] for k in ("source","groups","n","decisions","channels","n_channel",
               "code","verification","rounded")) and left["groups"]==group_check()
            and left["n_channel"]==30868,"Server vs local mismatch")
    def df(stage,key):
        return pd.read_csv(root/stage/(key+".csv"))
    require(q["paired_summary"]["fits"]==1617 and q["paired_summary"]["frozen"]==21
            and q["injections"]["frozen"]==21 and q["robustness"]["contrasts"]==20
            and q["robustness"]["max_error"]<1.e-6,"Incomplete frozen comparisons")
    for stage,key,n in (("arch_summary","checks",1040),("paired_summary","checks",168),
             ("technical","training",528),("injections","checks",63),("controls","checks",50),
             ("dose","checks",80),("independent","checks",740),("crossed","checks",40)):
        if stage not in q:
            continue
        t=df(stage,key)
        require(len(t)==n and t.device.eq("cpu").all(),"Wrong device or job count "+stage)
        if "rounds" in t:
            historical={"controls":25,"crossed":20}.get(stage,0)
            require(t["rounds"].isin([100,300]).all() and (t["rounds"]==300).sum()==historical,
                    "Estimator counts changed")
        if "threads" in t:
            require(t.threads.eq(1).all(),"Thread limit changed")
        if stage=="dose":
            require(t.exact.eq(2).all() and t.exposed.sum()==213*8*4*10 and
                    t.max_error.max()<1.e-4 and not t.duplicated(["state","fold","condition"]).any()
                    and q[stage]["lags"]==[16,80,160,320,450,578] and
                    q[stage]["group_checks"]==272640 and q[stage]["targets"]==1499520,
                    "Unverified time intervention")
            v=df(stage,"coverage")
            require(len(v)==96 and v.blank.eq(0).all() and v.present.eq(22).all()
                    and v.missing.eq(0).all() and v[list(CH)].sum(1).eq(v.nonflat).all()
                    and v.denominator.eq(22*30*v.n).all() and v.denominator.sum()==213*8*3*2*660,
                    "Time intervention channel mismatch")
            m=df(stage,"metrics").set_index(["state","condition","tag"])
            for r in df(stage,"sensitivity").itertuples():
                a,b=[m.loc[r.state,r.condition,k] for k in ("ms16","ms578")]
                require(abs(a.probability-b.probability-r.d_probability)<1.e-9 and
                        r.up_cross-r.down_cross==a.positive-b.positive and
                        abs(r.bank1+(0 if np.isnan(r.bank2) else r.bank2)-r.d_margin)<1.e-4,
                        "Timing contrasts or bank additivity disagree")
            power=df(stage,"power").set_index(["state","band","tag"])
            for r in df(stage,"power_shift").itertuples():
                a,b,fwd,rev=[power.loc[r.state,r.band,k] for k in
                           ("ms16","ms578","mdd_early_control_late","mdd_late_control_early")]
                require(abs(a["mean"]-b["mean"]-r.early_minus_late)<1.e-9 and
                        abs(a.control_mean-b.mdd_mean-rev.gap)<1.e-9 and
                        abs(b.control_mean-a.mdd_mean-fwd.gap)<1.e-9,"Timing stress test mismatch")
        if stage=="independent":
            require(t.error.max()<1.e-4 and not t.duplicated(
                    ["state","fold","arm","condition"]).any(),"Duplicate precision model")
            v=df(stage,"coverage")
            require(len(v)==22*9*3*6 and v.blank.eq(0).all()
                    and v[list(CH)].sum(1).add(v.count_flat).eq(v.denominator).all()
                    and v.denominator.eq(v.records*22*24).all()
                    and v.denominator.sum()==1064*9*3*6*22*24
                    and v[v.stage=="decimation"].count_flat.sum()==len(df(stage,"decimation")),
                    "Unverified voltage coverage")
            g=df(stage,"gates")
            require(len(g)==22*2*4 and g.planned.sum()==1064*2*4*10*4
                    and g.candidates.sum()==1064*2*4*10*22 and g.executed.eq(g.planned).all()
                    and g.candidates.eq(g.processed+g.below+g.retried).all(),
                    "Incomplete precision solver checks")
            v=df(stage,"resolution")
            require(v.n.sum()==8512 and v.visible.eq(v.n).all() and v.max_error.max()<.5001 and
                    v.outside.sum()==1 and v.different_banks.sum()==6,
                    "Unexpected representation change")
            m=df(stage,"metrics").set_index(["state","condition","split","arm"]).auc
            for r in df(stage,"contrasts").itertuples():
                x,y=[m.loc[r.state,r.condition,r.split,k] for k in (r.left,r.right)]
                require(abs(x-y-r.delta_auc)<1.e-9,"Incorrect representation effect")
        if stage=="crossed":
            verify_crossed(root,q[stage],t)
    for stage,count in (("paired",504),("legacy",416),("lattice",148)):
        tag="stratified/"+stage
        if tag in q:
            require(q[tag]["checks"]==count and q[tag]["max_abs_auc"]<1.e-9,
                    "AUROC mismatch "+tag)
    for tag,ref in (("additional","arch_summary"),("dose","arch_summary"),("robustness","controls")):
        if tag in q:
            require(q[tag]["legacy" if tag=="dose" else "input"]==sha(root/ref/"receipt.json"),
                    "Study dependency mismatch "+tag)
    for stage,key,total in (("controls","denominator",2785860),("paired_summary","expected",26934600),
                   ("injections","expected",1399200),("arch_summary","total",24016608)):
        t=df(stage,"coverage")
        if stage=="controls":
            t=t[t.stage=="model"]
        if stage=="arch_summary":
            t=t[t.level=="flat"]
        col="valid" if stage=="arch_summary" else "nonflat"
        require(t[key].sum()==total and t[list(CH)].sum(1).eq(t[col]).all()
                and (t[col]>0).all() and (t[col]<=t[key]).all(), "Invalid coverage "+stage)
    return masks(root)


def verify_crossed(root,q,t):
    """Rebuild joint and time contrasts from the checked four-cell predictions."""
    def frame(k):
        return pd.read_csv(root/"crossed"/(k+".csv"))
    require(q["subjects"]==488 and q["visits"]==529 and q["windows"]==15314 and
            q["summary_rows"]==28 and q["max_abs_auc"]<1.e-10 and
            not t.duplicated(["profile","fold","trained"]).any() and
            t.error.max()<1.e-4 and (t.trained_windows+t.evaluated_windows).eq(15314).all() and
            t["rounds"].eq(np.where(t.profile.eq("historical"),300,100)).all(),
            "Masked classifier contract drift")
    v=frame("coverage")
    require(len(v)==6*8*2 and v.blank.eq(0).all() and
            v.denominator.sum()==15314*22*8*2 and v[list(CH)].sum(1).eq(v.nonflat).all()
            and v.nonflat.add(v.zero).add(v.constant).eq(v.denominator).all()
            and v.nonflat.add(v.suppressed).add(v["rounded"]).eq(v.denominator).all() and
            v[v.stage=="model"].min_channels.eq(22).all(),"Masked branch coverage drift")
    g=frame("audit")
    require(len(g)==12 and g.retained.sum()==15314*2 and g.at_end.sum()==16 and
            g.executed.sum()==529*2*10*4 and g.target_count.sum()==529*2*10*22 and
            g.target_count.eq(g.retried+g.processed+g.below).all() and g.retried.sum()==1 and
            g.strong.sum()==2*528,"Masked solver trace drift")
    m=frame("metrics").set_index(["profile","split","trained","observed"])
    require(m.index.is_unique and len(m)==28 and
            np.max(abs(m.auc-(m.shared*m.early+m.other*m.late)/(m.early+m.late)))<1.e-9,
            "Masked mixture weights drift")
    keys=["profile","split","mode","effect"]
    timeline=frame("timeline")
    sums=timeline.groupby(keys).agg(total=("d_p","sum"),count=("used","sum"))
    f=frame("effects")
    groups=f.set_index(keys).sort_index()
    require(len(f)==40 and len(sums)==20 and len(timeline)==80 and groups.index.is_unique and
            timeline.groupby(keys)["start"].nunique().eq(4).all(),"Missing time comparison")
    for r in f.itertuples():
        u,z=[m.loc[r.profile,r.split,(k if r.mode=="refit" else "present_grid"),k]
             for k in (r.left,r.right)]
        require(abs(u.auc-z.auc-r.delta_auc)<1.e-9,"Masked AUROC contrast mismatch")
        if r.mode=="frozen":
            times=sums.loc[r.profile,r.split,r.mode,r.effect]
            require(abs(times.total-r.d_probability)<1.e-9 and times["count"]>0,
                    "Unaccounted time contribution")
    for r in frame("interactions").itertuples():
        a=groups.loc[r.profile,r.split,r.mode]
        for target,k in ((r.auc_interaction,"delta_auc"),(r.p_interaction,"d_probability")):
            require(abs(a.loc["timing_at_grid",k]-a.loc["timing_float",k]-target)<1.e-9 and
                    abs(a.loc["grid_with_timing",k]-a.loc["grid_without_timing",k]-target)<1.e-9,
                    "Nonreproducible factorial interaction")


def methodology(root,preliminary):
    proof=local_ledger(root)
    items,q=checked_tables(root,preliminary)
    historical=old_results(root,q)
    count=participants(root)
    design=server_proofs(root,q)
    stats=dict(ledgers=len(q),source_entries=historical,cut_eof200_eof1000=count,
               trace_files=1064,windows_design=design,excursions=proof["intervals"],
               sample_checks=proof["verified_tail_cells"],viewer_max_error_uv=proof["viewer_peak_error_uv"])
    return items,stats


def material(root,preliminary):
    items,stats=methodology(root,preliminary)
    r=json_file(root/"report.json")
    require(sha(render.__file__)==r["code"] and r["tables"]>15 and (preliminary or r["sections"]>=13),
            "Outdated report")
    integrity.verified(root,r["hashes"])
    integrity.verified(root/"notes",r["notes"])
    integrity.verified(MODULE/"web",r["assets"])
    same,review=render.reading((root/"report.md").read_text(),root)
    require(same==(root/"report.html").read_text() and all(review[k]==r[k] for k in review),
            "Markdown and web version no longer agree")
    items.update(r["hashes"])
    items.update("notes/"+k for k in r["notes"])
    items.add("report.json")
    require(all(k in items or k.startswith("https://") for k in r["links"]),
            "Local table link not in package")
    if not preliminary:
        items.add("brief.html")
    blob={}
    for k in sorted(items):
        safe_path(k)
        path=root/k
        require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),"Unsafe member")
        blob[k]=path.read_bytes()
    if not preliminary:
        blob[PDF]=(MODULE.parents[1]/"output/pdf"/PDF).read_bytes()
    for k,content in blob.items():
        safe_bytes(k,content)
    stats.update(csv=sum(x.endswith(".csv") for x in blob),charts=len(r["inline_figures"]),
                 sections=r["sections"],links=len(r["links"]))
    return blob,stats


def verify_zip(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),"Damaged archive")
        expected={line[66:]:line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        require(set(expected)==set(z.namelist())-{"SHA256SUMS"} and
                {"report.html","report.md","README.md",PDF}.issubset(expected),"Incomplete bundle")
        for p,h in expected.items():
            contents=z.read(p)
            safe_bytes(p,contents)
            require(hashlib.sha256(contents).hexdigest()==h,"Damaged package member "+p)
    return len(expected)


def main(args):
    if args.archive:
        print("VERIFIED MEMBERS",verify_zip(args.archive))
        return
    root=args.out
    blob,stats=material(root,args.preliminary)
    if args.preliminary:
        print("PRELIMINARY",stats)
        return
    blob["checks.json"]=(json.dumps(stats,ensure_ascii=False,indent=2)+"\n").encode()
    blob["README.md"]=(
        "# MDD_EC 与 MDD_EO 末端异常复核\n\n"
        "请先完整解压。快速浏览见 "+PDF+"。详细证据从 [离线报告](report.html) 进入，正文可以点击放大图。"
        "同级的 Markdown、图和汇总 CSV 可用于核对数字。外部文献链接需联网，正文和图表无需网络。"
        "各 CSV 以十进制存储，比例列乘以 100 才是百分比或百分点。以报告中的分母和单位为准。\n\n"
        "本包只供按原数据使用要求进行的内部复核。未含受试者键、逐人预测、训练特征或逐人信号。"
        "记录行号和个例仍可能与持有原始资料的人关联。定位页与逐导账表单独保留在原分析环境。"
        "代码和复现步骤见项目内 docs/mdd_tail_origin.md。\n\n"
        "解压后可在本目录运行 shasum -a 256 -c SHA256SUMS 检查完整性。"
        "每组结果保留相应校验文件，checks.json 记录本轮交付检查。\n").encode()
    blob["SHA256SUMS"]="".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                               for k,v in sorted(blob.items())).encode()
    dest=root/BUNDLE
    tmp=dest.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,contents in sorted(blob.items()):
            safe_bytes(k,contents)
            z.writestr(k,contents)
    n=verify_zip(tmp)
    tmp.replace(dest)
    src=[p for p in MODULE.glob("*.py")]+[p for p in (MODULE/"web").glob("*") if p.is_file()]
    src.extend([MODULE.parents[1]/"tests/test_scripts/test_mdd_tail.py",
                MODULE.parents[1]/"docs/mdd_tail_origin.md"])
    as_json(root/"delivery.json",dict(**stats,members=n+1,archive=sha(dest),pdf=sha(
        MODULE.parents[1]/"output/pdf"/PDF),sources={str(p.relative_to(MODULE.parents[1])):sha(p)
                                                  for p in sorted(src)}))
    print("SEALED",n+1,stats,sha(dest))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--out",type=Path,default=DEFAULT)
    cmd.add_argument("--preliminary",action="store_true")
    cmd.add_argument("--archive",type=Path)
    main(cmd.parse_args())
