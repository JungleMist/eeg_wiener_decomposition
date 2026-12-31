"""Reproduce the known >50 solve before full preparation on this exact pinned cohort."""
from pathlib import Path
import argparse
from . import separate
from .protocol import as_json,require

EXAMPLE="09939a172863c3120429531ba8b06b43797bdae74cd82bc1edb40a4295d26ffd"


def check(root):
    df,info,digest,_=separate.check_audit(root)
    records=df[df.sha.eq(EXAMPLE)].to_dict("records")
    require(len(records)==1,"Expected numerical case unavailable")
    separate.initialize(root,info,digest,False)
    _,_,_,mask,err,_,_,adjust=separate.one(records[0])
    require((adjust[:,6]<=50).all() and any(p==1 and w==0 and c==6 and f==18 and a>68
            for p,w,c,f,a,b,d in adjust),"Known numerical case not exercised")
    as_json(root/"outputs/audit/numerical_test.json",
            dict(n=len(adjust),retry=adjust.tolist(),flat=int(mask.sum()),error=err))
    print("Recovered",len(adjust),"coefficients. Maximum after repair",float(adjust[:,6].max()))


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    args=cli.parse_args()
    with (args.root/"outputs/waves.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(args.root)
