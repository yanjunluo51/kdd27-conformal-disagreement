import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
import sys,gzip,json,math,random,statistics as st
S=ARTIFACT+''
P=json.load(gzip.open(S+'/data/rewardbench2_panel8_pairwise_votes.json.gz','rt'))['pairs']
def u8(v):
    d=0
    for m in range(8):
        o=v[:m]+v[m+1:]; d+= v[m]!=int(sorted(o)[3])
    return d/8
by={}
for r in P: by.setdefault(r['prompt_id'],[]).append((u8(r['votes']),int(sum(r['votes'])>4)==r['gold_label'],r['split']))
LV=[0.0,0.125,0.25,0.375]
def binom_cdf(k,n,p): return min(1.0,sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(0,k+1)))
def pval(mean,n,a):
    x=min(mean,a); h=math.exp(-n*((x*math.log(x/a) if x>0 else 0)+(1-x)*math.log((1-x)/(1-a))))
    return min(1,h,math.e*binom_cdf(math.ceil(n*mean),n,a))
def ltt(ps,a=0.10,d=0.10):
    t=None
    for lam in LV:
        Wv=[]
        for p in ps:
            rs=by[p]; l=sum(u for u,_,_ in rs if u<=lam)/len(rs); s=sum(1 for u,_,_ in rs if u<=lam)/len(rs); Wv.append(l-a*s+a)
        if pval(st.mean(Wv),len(ps),a)<=d: t=lam
        else: break
    return t
def evalt(ps,t):
    sel=[(u,c) for p in ps for u,c,_ in by[p] if u<=t]; n=sum(len(by[p]) for p in ps)
    ls=st.mean(sum(u for u,_,_ in by[p] if u<=t)/len(by[p]) for p in ps); ss=st.mean(sum(1 for u,_,_ in by[p] if u<=t)/len(by[p]) for p in ps)
    return dict(cov=len(sel)/n,rate_pb=ls/ss,rate_pair=sum(u for u,_ in sel)/len(sel),acc=sum(c for _,c in sel)/len(sel))
cal=[p for p in by if by[p][0][2]=='calibration']; te=[p for p in by if by[p][0][2]=='test']
t=ltt(cal); out={'orig':dict(thr=t,**evalt(te,t))}
rng=random.Random(777); allp=sorted(by); ex=0; covs=[]; thrs={}
for _ in range(500):
    rng.shuffle(allp); c,tt=allp[:881],allp[881:]; th=ltt(c); m=evalt(tt,th); ex+=m['rate_pb']>0.10; covs.append(m['cov']); thrs[th]=thrs.get(th,0)+1
out['resplit']=dict(exceed=ex,mean_cov=st.mean(covs),thr_counts=thrs)
print(json.dumps(out,indent=1))
