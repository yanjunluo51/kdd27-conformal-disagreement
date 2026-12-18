import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Firm panel (absolute scoring): (A) new outside reference sample; (B) single-member pool replacement."""
import sys,json,random,statistics as st
sys.path.insert(0,SCRIPTS); from load_data import R,ABS,OUTS
A=0.10
def run(models,ref,cal,te,T):
    tm=lambda items:{m:{i:R.assign_tier(ABS[f'{m}|{i}'],R.tier_boundaries({r:ABS[f'{m}|{r}'] for r in ref},T)) for i in items} for m in models}
    ci=R.instability_from_tiers(tm(cal),cal,models=models); ti=R.instability_from_tiers(tm(te),te,models=models)
    t=R.crc_threshold(ci,candidates=R.lomo_instability_support(len(models),T))
    sel={i for i in te if t is not None and ti[i]<=t}; m=R.evaluate_threshold(ti,t)
    return sel,m
def jac(a,b): return None if not (a|b) else len(a&b)/len(a|b)
out={'A_new_reference':{},'B_pool_replacement':{}}
for T in (2,3,6):
    rows=[]
    for rep in range(R.SPLITS):
        ref,cal,te=R.three_way_split(R.FIRMS,rep)
        newref=random.Random(2026093001+rep).sample(OUTS,25)
        s0,m0=run(R.MODELS,ref,cal,te,T); s1,m1=run(R.MODELS,newref,cal,te,T)
        rows.append(dict(cov0=m0['coverage'],cov1=m1['coverage'],mass0=m0['mass'],mass1=m1['mass'],
            status=sum((i in s0)!=(i in s1) for i in te)/len(te),jac=jac(s0,s1)))
    J=[r['jac'] for r in rows if r['jac'] is not None]
    out['A_new_reference'][T]=dict(cov_orig=st.mean(r['cov0'] for r in rows),cov_new=st.mean(r['cov1'] for r in rows),
        mass_orig=st.mean(r['mass0'] for r in rows),mass_new=st.mean(r['mass1'] for r in rows),
        exceed_new=sum(r['mass1']>A for r in rows),status_change=st.mean(r['status'] for r in rows),
        jaccard=st.mean(J),jac_undefined=len(rows)-len(J))
# B: replace one of 4 members by external model, T=2
res=[]
for ext in ('claude','glm','llama'):
    for drop in R.MODELS:
        pool=[m for m in R.MODELS if m!=drop]+[ext]; rows=[]
        for rep in range(R.SPLITS):
            ref,cal,te=R.three_way_split(R.FIRMS,rep)
            s0,m0=run(R.MODELS,ref,cal,te,2); s1,m1=run(pool,ref,cal,te,2)
            rows.append(dict(cov=m1['coverage'],mass=m1['mass'],jac=jac(s0,s1),status=sum((i in s0)!=(i in s1) for i in te)/len(te)))
        J=[r['jac'] for r in rows if r['jac'] is not None]
        res.append(dict(ext=ext,drop=drop,cov=st.mean(r['cov'] for r in rows),mass=st.mean(r['mass'] for r in rows),
            exceed=sum(r['mass']>A for r in rows),jac=st.mean(J),status=st.mean(r['status'] for r in rows)))
out['B_pool_replacement']=dict(rows=res,cov_range=[min(r['cov'] for r in res),max(r['cov'] for r in res)],
   mass_max=max(r['mass'] for r in res),exceed_max=max(r['exceed'] for r in res),
   jac_range=[min(r['jac'] for r in res),max(r['jac'] for r in res)],status_range=[min(r['status'] for r in res),max(r['status'] for r in res)])
json.dump(out,open(RESULTS+'/firm_ref_pool.json','w'),indent=1)
print(json.dumps(out['A_new_reference'],indent=1)); print(json.dumps({k:v for k,v in out['B_pool_replacement'].items() if k!='rows'},indent=1))
for r in res: print(r)
