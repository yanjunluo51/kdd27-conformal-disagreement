import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Share of test firms with non-unique median (u=1, always abstain), absolute scoring, 200 partitions, T=3..8."""
import sys,json,statistics as st
sys.path.insert(0,ARTIFACT+'/scripts'); sys.dont_write_bytecode=True
import reproduce as R
out={}
for scheme in ('absolute','consistent_win'):
    for T in range(2,9):
        v=[]
        for rep in range(R.SPLITS):
            ref,cal,te=R.three_way_split(R.FIRMS,rep); ss,_=R._score_inductive_split(scheme,ref,cal,te)
            ti=R.instability_from_tiers(R._tier_maps_from_reference(ss,'test',T),te)
            v.append(sum(x==1.0 for x in ti.values())/len(te))
        out[f'{scheme}|T{T}']=st.mean(v)
json.dump(out,open(RESULTS+'/tie_share.json','w'),indent=1); print({k:round(x,3) for k,x in out.items()})
