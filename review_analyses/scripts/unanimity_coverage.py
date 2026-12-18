import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Firm panel, absolute scoring, 200 partitions: test coverage of the unanimity level (u=0) and how often CRC chose it, T=2..8."""
import sys,json,statistics as st
sys.path.insert(0,ARTIFACT+'/scripts'); sys.dont_write_bytecode=True
import reproduce as R
out={}
for T in range(2,9):
    cov=[];zero=0;crc=[]
    for rep in range(R.SPLITS):
        ref,cal,te=R.three_way_split(R.FIRMS,rep); ss,_=R._score_inductive_split('absolute',ref,cal,te)
        ci=R.instability_from_tiers(R._tier_maps_from_reference(ss,'calibration',T),cal); ti=R.instability_from_tiers(R._tier_maps_from_reference(ss,'test',T),te)
        cov.append(sum(v==0 for v in ti.values())/len(te)); t=R.crc_threshold(ci,candidates=R.lomo_instability_support(4,T)); zero+=(t==0.0)
        crc.append(R.evaluate_threshold(ti,t)['coverage'])
    out[T]=dict(unanimity_cov=st.mean(cov),crc_chose_zero=zero,crc_cov=st.mean(crc))
json.dump(out,open(_os.path.join(RESULTS,'unanimity_coverage.json'),'w'),indent=1); print({T:(round(v['unanimity_cov'],3),v['crc_chose_zero'],round(v['crc_cov'],3)) for T,v in out.items()})
