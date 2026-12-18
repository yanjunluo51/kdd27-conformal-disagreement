import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Firm panel: CRC vs uncorrected-mass vs naive (1-alpha) score quantile, T=2, 200 original partitions."""
import sys,json,statistics as st
S=ARTIFACT+''
sys.path.insert(0,S+'/scripts'); sys.dont_write_bytecode=True
import reproduce as R
A=0.10
def uncorrected(vals,grid):
    n=len(vals); t=None
    for c in sorted(g for g in grid if g<1):
        if sum(v for v in vals if v<=c)/n<=A: t=c
    return t
def naive_q(vals,grid):
    n=len(vals); lv=sorted(g for g in grid if g<1)
    for c in sorted(grid):
        if sum(v<=c for v in vals)/n>=1-A: return min(c,lv[-1])
    return lv[-1]
out={}
for scheme in ('absolute','consistent_win'):
    rows={k:[] for k in ('crc','uncorr','naive')}
    for rep in range(R.SPLITS):
        ref,cal,te=R.three_way_split(R.FIRMS,rep)
        ss,_=R._score_inductive_split(scheme,ref,cal,te)
        ci=R.instability_from_tiers(R._tier_maps_from_reference(ss,'calibration',2),cal)
        ti=R.instability_from_tiers(R._tier_maps_from_reference(ss,'test',2),te)
        grid=R.lomo_instability_support(4,2)
        for k,t in (('crc',R.crc_threshold(ci,candidates=grid)),('uncorr',uncorrected(list(ci.values()),grid)),('naive',naive_q(list(ci.values()),grid))):
            m=R.evaluate_threshold(ti,t); m['thr']=t; rows[k].append(m)
    res={}
    for k,v in rows.items():
        ms=sorted(x['mass'] for x in v)
        res[k]={'cov':st.mean(x['coverage'] for x in v),'mass':st.mean(ms),'exceed':sum(x>A for x in ms),
                'thr_counts':{str(t):sum(x['thr']==t for x in v) for t in set(x['thr'] for x in v)}}
    out[scheme]=res
json.dump(out,open(RESULTS+'/firm_naive.json','w'),indent=1); print(json.dumps(out,indent=1))
