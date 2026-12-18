import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Exhaustive check: LOMO u(i) vs fraction of members whose tier differs from the full-ensemble median (when unique)."""
import itertools,statistics as st,json
res={}
for M in (4,6,8):
    for T in range(2,9 if M==4 else 4):
        n=agree=0; ties=0
        for v in itertools.product(range(1,T+1),repeat=M):
            u=sum(v[m]!=st.median(v[:m]+v[m+1:]) for m in range(M))/M
            s=sorted(v); 
            if s[M//2-1]!=s[M//2]: ties+=1; assert u==1.0,(v,u); continue
            med=s[M//2]; f=sum(x!=med for x in v)/M
            n+=1; agree+=(abs(u-f)<1e-12)
        res[f'M{M}_T{T}']=dict(patterns=n,equal=agree,nonunique=ties)
print(json.dumps(res,indent=0)); json.dump(res,open(RESULTS+'/identity.json','w'),indent=1)
