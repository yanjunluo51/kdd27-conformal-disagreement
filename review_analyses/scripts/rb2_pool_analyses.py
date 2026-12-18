import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Analyses on archived RewardBench 2 eight-model votes. Read-only on the source."""
import gzip, json, math, itertools, sys
import numpy as np
SRC=ARTIFACT+'/data/rewardbench2_panel8_pairwise_votes.json.gz'
P=json.load(gzip.open(SRC,'rt')); pairs=P['pairs']
V=np.array([p['votes'] for p in pairs]); G=np.array([p['gold_label'] for p in pairs])
split=np.array([p['split'] for p in pairs]); pid=np.array([p['prompt_id'] for p in pairs])
def lomo(v):  # v: (N,M) binary
    M=v.shape[1]; s=v.sum(1); dev=np.zeros(len(v))
    for m in range(M):
        others1=s-v[:,m]; cons=(others1>(M-1)/2).astype(int)  # odd M-1 -> unique median
        dev+=(v[:,m]!=cons)
    u=dev/M; pred=(s>M/2).astype(int); return u,pred
def support(M):
    return sorted({float(lomo(np.array(x)[None,:])[0][0]) for x in itertools.product((0,1),repeat=M)})
# prompt grouping
def groups(mask):
    ids=pid[mask]; uniq,inv=np.unique(ids,return_inverse=True); return inv,len(uniq)
cal=split=='calibration'; te=split=='test'
ic,nc=groups(cal); it,nt=groups(te)
def pmean(x,inv,n):  # prompt-balanced mean
    return (np.bincount(inv,weights=x,minlength=n)/np.bincount(inv,minlength=n)).mean()
def crc(u_cal,sup,alpha,B=1.0):
    thr=None
    for lam in [s for s in sup if s<1]:
        R=pmean(u_cal*(u_cal<=lam),ic,nc); 
        if nc/(nc+1)*R+B/(nc+1)<=alpha+1e-12: thr=lam
    return thr
def metrics(u,pred,g,inv,n,lam):
    sel=(u<=lam) if lam is not None else np.zeros(len(u),bool)
    mass=pmean(u*sel,inv,n); cov=sel.mean()
    acc=(pred[sel]==g[sel]).mean() if sel.any() else float('nan')
    ps=pmean(sel.astype(float),inv,n); rate=mass/ps if ps>0 else float('nan')
    return dict(thr=lam,cov=cov,mass=mass,acc=acc,rate_pb=rate,n_sel=int(sel.sum()),n=len(u))
out={}
# A. full pool
u,pred=lomo(V); sup=support(8)
thr=crc(u[cal],sup,0.10)
A={'support':sup,'crc':metrics(u[te],pred[te],G[te],it,nt,thr)}
for name,l in [('unanimity',0.0),('majority',max(s for s in sup if s<1))]+[(f'quorum_{s:.3f}',s) for s in sup if s<1]:
    A[name]=metrics(u[te],pred[te],G[te],it,nt,l)
out['A_full_pool']=A
# B. fixed-quorum rules vs CRC across 99 subensembles
B={}
for M in (4,6,8):
    supM=support(M); levels=[s for s in supM if s<1]
    rows=[]
    for idx in itertools.combinations(range(8),M):
        uu,pp=lomo(V[:,list(idx)]); t=crc(uu[cal],supM,0.10)
        r={'idx':idx,'crc':metrics(uu[te],pp[te],G[te],it,nt,t)}
        for l in levels: r[l]=metrics(uu[te],pp[te],G[te],it,nt,l)
        rows.append(r)
    summ={'pools':len(rows),'crc_thr_freq':{str(k):sum(r['crc']['thr']==k for r in rows) for k in levels+[None]},
          'crc_exceed':sum(r['crc']['mass']>0.10 for r in rows),
          'crc_cov_mean':float(np.mean([r['crc']['cov'] for r in rows]))}
    for l in levels:
        summ[f'fixed_{l:.4f}']={'exceed':sum(r[l]['mass']>0.10 for r in rows),
            'cov_mean':float(np.mean([r[l]['cov'] for r in rows])),
            'mass_range':[float(min(r[l]['mass'] for r in rows)),float(max(r[l]['mass'] for r in rows))]}
    # per pool: best feasible fixed level in hindsight (test mass<=alpha) -- is CRC at it?
    hind=[max([l for l in levels if r[l]['mass']<=0.10],default=None) for r in rows]
    summ['crc_equals_hindsight_best_level']=sum(h==r['crc']['thr'] for h,r in zip(hind,rows))
    summ['hindsight_level_freq']={str(k):hind.count(k) for k in set(hind)}
    B[str(M)]=summ
out['B_fixed_vs_crc']=B
# C. alpha sweep full pool
C=[]
for a in [0.02,0.03,0.05,0.075,0.10,0.125,0.15,0.20]:
    t=crc(u[cal],sup,a); m=metrics(u[te],pred[te],G[te],it,nt,t); m['alpha']=a; C.append(m)
out['C_alpha_sweep']=C
# D. selection-conditioned (LTT, fixed sequence, Hoeffding-Bentkus), prompt-balanced
def h1(a,b):
    a=min(max(a,1e-12),1-1e-12); b=min(max(b,1e-12),1-1e-12)
    return a*math.log(a/b)+(1-a)*math.log((1-a)/(1-b))
def hb_p(mean,n,alpha):
    from scipy.stats import binom
    ho=math.exp(-n*h1(min(mean,alpha),alpha)); be=math.e*binom.cdf(math.ceil(n*mean),n,alpha)
    return min(1.0,ho,be)
def ltt(u_c,inv,n,sup,alpha,delta):
    thr=None
    for lam in [s for s in sup if s<1]:
        sel=(u_c<=lam)
        l=np.bincount(inv,weights=u_c*sel,minlength=n)/np.bincount(inv,minlength=n)
        s=np.bincount(inv,weights=sel.astype(float),minlength=n)/np.bincount(inv,minlength=n)
        W=l-alpha*s+alpha   # in [0,1]; H0: E[W]>=alpha  <=> rate>=alpha
        if hb_p(W.mean(),n,alpha)<=delta: thr=lam
        else: break
    return thr
D=[]
for a in [0.05,0.075,0.10]:
    t=ltt(u[cal],ic,nc,sup,a,0.10); m=metrics(u[te],pred[te],G[te],it,nt,t); m['alpha']=a; m['delta']=0.10; D.append(m)
out['D_ltt_full_pool']=D
# E. repeated random prompt re-splits (validation of both guarantees), 500 draws
rng=np.random.default_rng(20260929)
up=np.unique(pid); E={'crc_mass':[],'crc_cov':[],'ltt_rate':[],'ltt_cov':[],'crc_rate':[]}
for rep in range(500):
    perm=rng.permutation(len(up)); calp=set(up[perm[:881]])
    cm=np.array([x in calp for x in pid]); tm=~cm
    uc,ncc=np.unique(pid[cm],return_inverse=True); ut,ntt=np.unique(pid[tm],return_inverse=True)
    icc,itt=ncc,ntt; nC=len(uc); nT=len(ut)
    R=lambda lam: (np.bincount(icc,weights=u[cm]*(u[cm]<=lam),minlength=nC)/np.bincount(icc,minlength=nC)).mean()
    t=None
    for lam in [s for s in sup if s<1]:
        if nC/(nC+1)*R(lam)+1/(nC+1)<=0.10: t=lam
    mt=metrics(u[tm],pred[tm],G[tm],itt,nT,t)
    E['crc_mass'].append(mt['mass']); E['crc_cov'].append(mt['cov']); E['crc_rate'].append(mt['rate_pb'])
    t2=ltt(u[cm],icc,nC,sup,0.10,0.10); m2=metrics(u[tm],pred[tm],G[tm],itt,nT,t2)
    E['ltt_rate'].append(m2['rate_pb']); E['ltt_cov'].append(m2['cov'])
Es={k:{'mean':float(np.nanmean(v)),'q025':float(np.nanquantile(v,.025)),'q975':float(np.nanquantile(v,.975))} for k,v in E.items()}
Es['crc_mass_exceed_frac']=float(np.mean(np.array(E['crc_mass'])>0.10))
Es['ltt_rate_exceed_frac']=float(np.nanmean(np.array(E['ltt_rate'])>0.10))
Es['crc_rate_exceed_frac']=float(np.nanmean(np.array(E['crc_rate'])>0.10))
out['E_resplits_500']=Es
# F. error dependence on test (prompt-equal, pair-equal within prompt)
err=(V[te]!=G[te][:,None]).astype(float)
w=1/np.bincount(it,minlength=nt)[it]; w=w/w.sum()
mu=(w[:,None]*err).sum(0); J=(err.T*w)@err
cor=(J-np.outer(mu,mu))/np.sqrt(np.outer(mu*(1-mu),mu*(1-mu)))
iu=np.triu_indices(8,1); c=cor[iu]
allw=(w*(err.sum(1)==8)).sum(); unan=(w*((V[te].sum(1)==0)|(V[te].sum(1)==8))).sum()
out['F_error_dependence']={'err_rates':mu.tolist(),'corr_min':float(c.min()),'corr_max':float(c.max()),'corr_mean':float(c.mean()),
  'p_all_wrong':float(allw),'p_all_wrong_given_unanimous':float(allw/unan),
  'independent_benchmark_p_all_wrong':float(np.prod(mu))}
json.dump(out,open(RESULTS+'/rb2_pool_analyses.json','w'),indent=1,default=str)
print(json.dumps(out,indent=1,default=str))
