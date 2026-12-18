import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""RewardBench 2: (C) one-member swaps between subensembles; (D) pilot-chosen alpha + certified minimum coverage."""
import gzip,json,itertools,math,numpy as np
SRC=ARTIFACT+'/data/rewardbench2_panel8_pairwise_votes.json.gz'
P=json.load(gzip.open(SRC,'rt'))['pairs']; A=0.10
V=np.array([p['votes'] for p in P]); G=np.array([p['gold_label'] for p in P])
pids=sorted({p['prompt_id'] for p in P}); ix={q:i for i,q in enumerate(pids)}; g=np.array([ix[p['prompt_id']] for p in P]); NP=len(pids)
cnt=np.bincount(g,minlength=NP); w=1/cnt[g]
cal=np.array([p['split']=='calibration' for p in P]); te=~cal
calp=np.unique(g[cal]); tep=np.unique(g[te])
def lomo(v):
    M=v.shape[1]; s=v.sum(1); k=np.maximum(s,M-s)
    u=np.where(k==M/2,1.0,(M-k)/M); pred=(s>M/2).astype(int); return u,pred   # binary LOMO = minority share
def support(M): return sorted({(M-k)/M for k in range(M//2+1,M+1)})
def ploss(u,lam): return np.bincount(g,weights=w*u*(u<=lam),minlength=NP)
def pshare(u,lam): return np.bincount(g,weights=w*(u<=lam),minlength=NP)
def crc(u,ps,alpha):
    n=len(ps); t=None
    for lam in support_cur:
        if n/(n+1)*ploss(u,lam)[ps].mean()+1/(n+1)<=alpha+1e-12: t=lam
    return t
# check LOMO identity against original script values
assert np.allclose(lomo(V)[0],[p['instability'] for p in P])
out={}
# C: one-member swaps
C={}
for M in (4,6):
    support_cur=support(M); sel={}
    for idx in itertools.combinations(range(8),M):
        u,pr=lomo(V[:,list(idx)]); t=crc(u,calp,A); sel[idx]=(te&(u<=t)) if t is not None else np.zeros(len(P),bool)
    J=[];cov=[]
    for a,b in itertools.combinations(sel,2):
        if len(set(a)&set(b))==M-1:
            x,y=sel[a],sel[b]; J.append((x&y).sum()/max((x|y).sum(),1)); cov.append(abs(x.sum()-y.sum())/te.sum())
    C[M]=dict(swap_pairs=len(J),jac_mean=float(np.mean(J)),jac_min=float(np.min(J)),jac_max=float(np.max(J)),cov_diff_mean=float(np.mean(cov)),cov_diff_max=float(np.max(cov)))
out['C_swaps']=C
# D: joint budget + coverage procedure on 8-model pool
support_cur=support(8); u,pr=lomo(V)
LAD=[0.025,0.05,0.075,0.10,0.125,0.15,0.20]; DELTA=0.10
def lcb(ps,lam,m): # simultaneous (over m grid levels) Hoeffding lower bound on prompt-weighted coverage
    x=pshare(u,lam)[ps]; return x.mean()-math.sqrt(math.log(m/DELTA)/(2*len(ps)))
def procedure(pilot,final,cmin):
    alpha=next((a for a in LAD if (lambda t: t is not None and pshare(u,t)[pilot].mean()>=cmin)(crc(u,pilot,a))),None)
    if alpha is None: return None
    t=crc(u,final,alpha)
    if t is None: return dict(alpha=alpha,deploy=False)
    L=lcb(final,t,len(support_cur))
    return dict(alpha=alpha,thr=t,lcb=L,deploy=L>=cmin)
D={}
rng=np.random.default_rng(20261001)
for cmin in (0.5,0.7,0.8):
    # original split: pilot = half of calibration prompts
    perm=rng.permutation(calp); r0=procedure(perm[:440],perm[440:],cmin)
    t=r0.get('thr') if r0 else None
    orig=dict(r0 or {},test_cov=float(pshare(u,t)[tep].mean()) if t is not None else None,test_mass=float(ploss(u,t)[tep].mean()) if t is not None else None)
    # repeated fresh splits
    rows=[]
    for _ in range(500):
        pp=rng.permutation(NP); pilot,final,test=pp[:440],pp[440:881],pp[881:]
        r=procedure(pilot,final,cmin)
        if r is None or 'thr' not in r: rows.append(None); continue
        tc=pshare(u,r['thr'])[test].mean(); tm=ploss(u,r['thr'])[test].mean()
        popc=pshare(u,r['thr']).mean(); rows.append(dict(alpha=r['alpha'],deploy=r['deploy'],lcb=r['lcb'],tc=tc,tm=tm,excess=tm>r['alpha'],cov_ok=tc>=r['lcb'],pop_ok=popc>=r['lcb'],pop_gap=popc-r['lcb']))
    ok=[x for x in rows if x]
    D[cmin]=dict(original=orig,resplits=dict(n=len(rows),feasible=len(ok),deployed=sum(x['deploy'] for x in ok),
        alpha_counts={str(a):sum(x['alpha']==a for x in ok) for a in LAD},
        test_cov_mean=float(np.mean([x['tc'] for x in ok])),test_mass_mean=float(np.mean([x['tm'] for x in ok])),
        mass_above_chosen_alpha=sum(x['excess'] for x in ok),cov_below_lcb=sum(not x['cov_ok'] for x in ok),
        deployed_cov_below_cmin=sum(x['deploy'] and x['tc']<cmin for x in ok),accepted_test_cov_mean=float(np.mean([x['tc'] for x in ok if x['deploy']])) if any(x['deploy'] for x in ok) else None,accepted_test_mass_mean=float(np.mean([x['tm'] for x in ok if x['deploy']])) if any(x['deploy'] for x in ok) else None,accepted_mass_above_chosen_alpha=sum(x['deploy'] and x['excess'] for x in ok),pop_cov_below_lcb=sum(not x['pop_ok'] for x in ok),min_pop_gap=float(min(x['pop_gap'] for x in ok))))
out['D_joint']=D
json.dump(out,open(RESULTS+'/rb2_swap_joint.json','w'),indent=1,default=str); print(json.dumps(out,indent=1,default=str))
