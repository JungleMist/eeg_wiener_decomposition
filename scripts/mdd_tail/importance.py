"""SHAP masses with identical source and combination ordering across sensitivity arms."""
import numpy as np
from scripts.icunet_pair.attribution import GROUPS
from scripts.icunet_pair.design import COLUMNS
from scripts.icunet_pair.protocol import require,NAMES

MASKS={k:GROUPS[k] for k in ("occ_alpha","post_alpha","fp_all","activity","all_power","posterior_all")}
MASKS.update({"power_"+b:GROUPS["power_"+b] for b in ("delta","theta","alpha","beta","gamma")})
MASKS.update({k:np.array([f==k for _,f,_,_ in COLUMNS]) for k in ("coh","plv","asym")})
MASKS.update({"fp_theta":np.array([f=="power" and b=="theta" and ch[0] in ("Fp1","Fp2")
                                  for _,f,b,ch in COLUMNS])})


def masses(magnitudes,banks):
    """Input shape is subjects by features, with repeat visits averaged within subject."""
    m=np.asarray(magnitudes,float)
    require(m.ndim==2 and m.shape[1]==len(banks)*len(NAMES) and len(set(banks))==len(banks)
            and np.isfinite(m).all() and m.min()>=0 and m.sum()>0,"Unusable SHAP matrix")
    p=m.mean(0)
    v=p/p.sum()
    names=[b+"/"+n for b in banks for n in NAMES]
    first=np.argsort(-p,kind="stable")[:5]
    row={key:v[np.tile(mask,len(banks))].sum() for key,mask in MASKS.items()}
    require(all(mask.any() for mask in MASKS.values()),"SHAP feature family missing")
    row.update(mean_l1=p.sum(),first_bank=v[:333].sum(),top5_share=v[first].sum(),
               top=" | ".join(names[j] for j in first),top_share=v[first[0]])
    return row,p
