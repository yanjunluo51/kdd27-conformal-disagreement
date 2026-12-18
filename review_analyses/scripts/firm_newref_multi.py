import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
import sys,json,random,statistics as st
sys.path.insert(0,SCRIPTS); from load_data import R,OUTS
from firm_ref_pool_lib import run,jac
out={}
for T in (2,3,6):
    rows=[]
    for rep in range(R.SPLITS):
        ref,cal,te=R.three_way_split(R.FIRMS,rep); s0,m0=run(R.MODELS,ref,cal,te,T)
        for d in range(20):
            newref=random.Random(10**6*T+1000*rep+d).sample(OUTS,25); s1,m1=run(R.MODELS,newref,cal,te,T)
            rows.append(dict(cov0=m0['coverage'],cov1=m1['coverage'],mass1=m1['mass'],status=sum((i in s0)!=(i in s1) for i in te)/len(te),jac=jac(s0,s1)))
    J=[r['jac'] for r in rows if r['jac'] is not None]
    out[T]=dict(draws=len(rows),cov_orig=st.mean(r['cov0'] for r in rows),cov_new=st.mean(r['cov1'] for r in rows),mass_new=st.mean(r['mass1'] for r in rows),
      exceed_frac=sum(r['mass1']>0.10 for r in rows)/len(rows),status_change=st.mean(r['status'] for r in rows),jaccard=st.mean(J),jac_undefined=len(rows)-len(J))
json.dump(out,open(RESULTS+'/firm_newref_multi.json','w'),indent=1); print(json.dumps(out,indent=1))
