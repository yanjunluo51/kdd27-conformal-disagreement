import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Indicator LOMO vs magnitude-weighted LOMO under CRC on the firm panel (200 partitions, alpha=0.10)."""
import sys,json,itertools,statistics as st
sys.path.insert(0,ARTIFACT+'/scripts'); sys.dont_write_bytecode=True
import reproduce as R
A=0.10; M=4
def lomo_pair(tiers,T):
    ind=mag=0.0
    for m in range(M):
        c=st.median(tiers[:m]+tiers[m+1:]); ind+=tiers[m]!=c; mag+=abs(tiers[m]-c)/(T-1)
    s=sorted(tiers); tie=s[M//2-1]!=s[M//2]
    return ind/M, mag/M, tie
SUP={}
for T in range(2,9):
    pats=[lomo_pair(list(p),T) for p in itertools.product(range(1,T+1),repeat=M)]
    SUP[T]={'ind':sorted({i for i,_,t in pats if not t}),'mag':sorted({g for _,g,t in pats if not t})}
def crc(vals,grid,n):
    t=None
    for lam in grid:
        if n/(n+1)*sum(v for v in vals if v<=lam)/n+1/(n+1)<=A+1e-12: t=lam
    return t
out={}
for scheme in ('absolute','consistent_win'):
    for T in range(2,9):
        rows={'ind':[],'mag':[]}
        for rep in range(R.SPLITS):
            ref,cal,te=R.three_way_split(R.FIRMS,rep)
            ss,_=R._score_inductive_split(scheme,ref,cal,te)
            tc=R._tier_maps_from_reference(ss,'calibration',T); tt=R._tier_maps_from_reference(ss,'test',T)
            C={i:lomo_pair([tc[m][i] for m in R.MODELS],T) for i in cal}; E={i:lomo_pair([tt[m][i] for m in R.MODELS],T) for i in te}
            for k,idx in (('ind',0),('mag',1)):
                cv=[0.0 if C[i][2] else C[i][idx] for i in cal]   # ties: never selected -> contribute 0 at any grid level below 1
                cvals=[C[i][idx] if not C[i][2] else 99 for i in cal]
                t=crc([v for v in cvals],SUP[T][k],len(cal))
                sel=[i for i in te if not E[i][2] and t is not None and E[i][idx]<=t]
                rows[k].append(dict(cov=len(sel)/len(te),own=sum(E[i][idx] for i in sel)/len(te),
                                    ind_mass=sum(E[i][0] for i in sel)/len(te),ind_rate=(sum(E[i][0] for i in sel)/len(sel)) if sel else None))
        out[f'{scheme}|T{T}']={k:dict(cov=st.mean(r['cov'] for r in v),own_mass=st.mean(r['own'] for r in v),exceed=sum(r['own']>A for r in v),
                                     ind_mass=st.mean(r['ind_mass'] for r in v),ind_rate=st.mean([r['ind_rate'] for r in v if r['ind_rate'] is not None]))
                               for k,v in rows.items()}
json.dump(out,open(RESULTS+'/magnitude.json','w'),indent=1)
for k,v in out.items(): print(k,{kk:{a:round(b,3) for a,b in vv.items()} for kk,vv in v.items()})
