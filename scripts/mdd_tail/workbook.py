"""Local-only provenance audit. Read only study, session, age and coded groups."""
from __future__ import annotations
import zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import require,as_json,sha
from scripts.icunet_pair.study import write_tables
from .historical import source
from .inventory import parser


def cohort(path):
    keep="ACDEKLM"
    with zipfile.ZipFile(path) as f:
        names=["".join(z.itertext()) for z in ET.fromstring(f.read("xl/sharedStrings.xml"))]
        rows=ET.fromstring(f.read("xl/worksheets/sheet1.xml")).find(".//{*}sheetData")
        items=[]
        for row in rows:
            v={}
            for cell in row:
                col=cell.get("r").rstrip("0123456789")
                value=cell.find("{*}v")
                if col not in tuple(keep) or value is None:continue
                v[col]=names[int(value.text)] if cell.get("t")=="s" else value.text
            items.append([v.get(k,"") for k in keep])
    df=pd.DataFrame(items[1:],columns=items[0])
    require(list(df.columns)==["TDBRAIN_ID","indication","formal_status","Dataset","age","gender","sessID"],
            "Workbook schema changed")
    df["session"]="ses-"+df.sessID.astype(str)
    return df


def run(args):
    r=source(args)
    w=cohort(args.workbook)
    data=r.merge(w,left_on=["pid","session"],right_on=["TDBRAIN_ID","session"],how="left",
                 validate="many_to_one")
    matched=data[data.TDBRAIN_ID.notna()].copy()
    require(matched.pid.nunique()==493 and matched.shape[0]==998 and
            np.array_equal(matched.diagnosis,matched.indication.eq("MDD").astype(int))
            and set(matched.indication)=={"HEALTHY","MDD"},"Manifest linkage changed")
    tab=[]
    for s,h in matched.groupby("state"):
        g=h.sort_values(["pid","session"]).drop_duplicates("pid")
        z=r[r.state==s]
        require(g.pid.nunique()==z.pid.nunique(),"Unrepresented participant")
        for k,v in g.groupby("diagnosis"):
            for time,sub in [("both",v),("early",v[v.jump_s<120.1]),("late",v[v.jump_s>=120.1])]:
                if not len(sub):continue
                age=pd.to_numeric(sub.age)
                tab.append(dict(state=s,diagnosis=k,timing=time,people=len(sub),
                      age_mean=age.mean(),age_median=age.median(),gender_1=(sub.gender=="1").sum(),
                      healthy_status=sub.formal_status.eq("HEALTHY").sum(),
                      mdd_status=sub.formal_status.eq("MDD").sum(),
                      unknown_status=sub.formal_status.eq("UNKNOWN").sum(),
                      dataset_mdd_rtms=sub.Dataset.eq("MDD-rTMS").sum()))
    dest=args.out/"evidence"
    write_tables(dest,dict(workbook=tab))
    as_json(dest/"workbook.json",dict(input=sha(args.workbook),code=sha(__file__),
               rows=len(r),matched_rows=len(matched),unmatched=len(r)-len(matched),
               unmatched_control_session2=int(((data.TDBRAIN_ID.isna())&(data.session=="ses-2")&
                                              data.diagnosis.eq(0)).sum()),
               table=sha(dest/"workbook.csv")))
    print(pd.DataFrame(tab).query("timing=='both'").round(1).to_string(index=False))


if __name__=="__main__":
    p=parser()
    p.add_argument("--workbook",type=Path,default=Path.home()/"Downloads/TDBRAIN_participants_V3.1.xlsx")
    run(p.parse_args())
