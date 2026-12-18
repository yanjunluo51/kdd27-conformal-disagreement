import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""RB2 8-model: CRC vs uncorrected mass vs naive (1-alpha) quantile; fresh random prompt splits by calibration size."""
import gzip,json,numpy as np
SRC=ARTIFACT+'/data/rewardbench2_panel8_pairwise_votes.json.gz'
P=json.load(gzip.open(SRC,'rt'))['pairs']; A=0.10; LV=[0.0,0.125,0.25,0.375]
V=np.array([p['votes'] for p in P]); s=V.sum(1); k=np.maximum(s,8-s)
u=np.select([k==8,k==7,k==6,k==5,k==4],[0,.125,.25,.375,1.0])
pids=sorted({p['prompt_id'] for p in P}); ix={q:i for i,q in enumerate(pids)}; g=np.array([ix[p['prompt_id']] for p in P])
cnt=np.bincount(g); w=1/cnt[g]   # pair weight within prompt
# per-prompt stats per level
L=np.stack([np.bincount(g,weights=w*u*(u<=l),minlength=len(pids)) for l in LV],1)   # prompt loss
F=np.stack([np.bincount(g,weights=w*(u<=l),minlength=len(pids)) for l in LV],1)     # prompt share <=l
C=np.stack([np.bincount(g,weights=(u<=l).astype(float),minlength=len(pids)) for l in LV],1) # selected pair counts
def rules(ci):
    n=len(ci); m=L[ci].mean(0); f=F[ci].mean(0)
    crc=max([i for i in range(4) if n/(n+1)*m[i]+1/(n+1)<=A],default=None)
    unc=max([i for i in range(4) if m[i]<=A],default=None)
    nq=next((i for i in range(4) if f[i]>=1-A),3)
    return dict(crc=crc,uncorr=unc,naive=nq)
def ev(ti,i):
    if i is None: return 0.0,0.0
    return C[ti,i].sum()/cnt[ti].sum(), L[ti,i].mean()
orig=json.load(gzip.open(SRC,'rt'))['pairs']; calp=sorted({ix[p['prompt_id']] for p in orig if p['split']=='calibration'}); tep=sorted({ix[p['prompt_id']] for p in orig if p['split']=='test'})
out={'original':{r:dict(thr=LV[i] if i is not None else None,cov=ev(tep,i)[0],mass=ev(tep,i)[1]) for r,i in rules(np.array(calp)).items()}}
rng=np.random.default_rng(20260930); sw={}
for n in (25,50,100,200,400,881):
    acc={r:{'cov':[],'mass':[],'thr':[]} for r in ('crc','uncorr','naive')}
    for _ in range(2000):
        perm=rng.permutation(len(pids)); ci=perm[:n]; ti=perm[881:]   # test always 882 prompts disjoint
        for r,i in rules(ci).items():
            c,m=ev(ti,i); acc[r]['cov'].append(c); acc[r]['mass'].append(m); acc[r]['thr'].append(-1 if i is None else i)
    sw[n]={r:{'cov':float(np.mean(v['cov'])),'mass':float(np.mean(v['mass'])),'exceed':float(np.mean(np.array(v['mass'])>A)),'thr_counts':{str(LV[j]):int(np.sum(np.array(v['thr'])==j)) for j in range(4)}} for r,v in acc.items()}
out['sweep_2000_fresh_splits']=sw
out['naive_equals_majority_draws']=int(sum(sw[n]['naive']['thr_counts']['0.375'] for n in sw)); out['naive_total_draws']=2000*len(sw)
json.dump(out,open(RESULTS+'/rb2_naive_sweep.json','w'),indent=1); print(json.dumps(out,indent=1))
