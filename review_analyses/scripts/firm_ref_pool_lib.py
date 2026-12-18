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
