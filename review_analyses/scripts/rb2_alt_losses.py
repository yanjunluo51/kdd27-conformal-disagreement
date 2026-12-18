import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""CRC controlling alternative disagreement losses on RB2 8-model pool, alpha=0.10 (and 0.05, 0.15)."""
import gzip,json,math,numpy as np
SRC=ARTIFACT+'/data/rewardbench2_panel8_pairwise_votes.json.gz'
P=json.load(gzip.open(SRC,'rt'))['pairs']; M=8
V=np.array([p['votes'] for p in P]); G=np.array([p['gold_label'] for p in P]); s=V.sum(1); k=np.minimum(s,M-s)  # minority size
pids=sorted({p['prompt_id'] for p in P}); ix={q:i for i,q in enumerate(pids)}; g=np.array([ix[p['prompt_id']] for p in P]); NP=len(pids)
cnt=np.bincount(g,minlength=NP); w=1/cnt[g]; cal=np.array([p['split']=='calibration' for p in P]); calp=np.unique(g[cal]); tep=np.unique(g[~cal])
pred=(s>M/2).astype(int); tie=(k==M/2)
H=lambda q: 0.0 if q in (0,1) else -(q*math.log(q)+(1-q)*math.log(1-q))/math.log(2)
LOSS={'lomo':k/M,'pairwise':k*(M-k)/(M*(M-1)/2),'entropy':np.array([H(x/M) for x in k])}
assert np.allclose(LOSS['lomo'],[p['instability'] if p['instability']<1 else 0.5 for p in P])
out={}
for a in (0.05,0.10,0.15):
    for name,L in LOSS.items():
        best=None
        for q in range(0,M//2):        # retain if minority size <= q (never ties)
            sel=(k<=q)&~tie
            pl=np.bincount(g,weights=w*L*sel,minlength=NP); n=len(calp)
            if n/(n+1)*pl[calp].mean()+1/(n+1)<=a: best=q
        sel=(k<=best)&~tie if best is not None else np.zeros(len(P),bool); te=~cal
        out[f'{name}@{a}']=dict(quorum=f'{M-best}-of-{M}' if best is not None else None,
            cov=float(sel[te].mean()),acc=float((pred[sel&te]==G[sel&te]).mean()) if (sel&te).any() else None,
            test_mass_own=float(np.bincount(g,weights=w*LOSS[name]*sel,minlength=NP)[tep].mean()),
            test_mass_lomo=float(np.bincount(g,weights=w*LOSS['lomo']*sel,minlength=NP)[tep].mean()))
json.dump(out,open(RESULTS+'/rb2_alt_losses.json','w'),indent=1)
for kk,v in out.items(): print(kk,v)
