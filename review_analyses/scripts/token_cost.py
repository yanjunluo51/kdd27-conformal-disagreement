import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Per-partition token cost: pairwise consistent-win design (reference-reference + target-anchor, both orders) vs cost-matched absolute."""
import json,sys,statistics as st
sys.path.insert(0,ARTIFACT+'/scripts'); sys.dont_write_bytecode=True
import reproduce as R
tok={}
for l in open(_os.path.join(DATA,'vertex_records.jsonl')):
    r=json.loads(l)
    if r.get('value') is not None: tok[r['key']]=(r['usage'].get('total_tokens',0),r.get('cost',0))
VM=['gemini','qwen3','llama33','dsv32']
out={}
for t in ('T1','T2','T3'):
    ratios_tok=[];ratios_usd=[]
    for rep in range(R.SPLITS):
        ref,cal,te=R.three_way_split(R.FIRMS,rep); pos={f:i for i,f in enumerate(R.FIRMS)}
        pairs=[(a,b) for a in ref for b in ref if pos[a]<pos[b]]+[(min(x,y,key=pos.get),max(x,y,key=pos.get)) for x in cal+te for y in ref]
        pt=pu=0
        for m in VM:
            for x,y in pairs:
                for o in ('o1','o2'):
                    k=f"pw|run1|{t}|{m}|{x}|{y}|{o}"
                    if k in tok: pt+=tok[k][0]; pu+=tok[k][1]
        at=sum(v[0] for k,v in tok.items() if k.startswith('abs|matched|')); au=sum(v[1] for k,v in tok.items() if k.startswith('abs|matched|'))
        ratios_tok.append(pt/at); ratios_usd.append(pu/au)
    out[t]=dict(token_ratio=st.mean(ratios_tok),usd_ratio=st.mean(ratios_usd))
json.dump(out,open(_os.path.join(RESULTS,'token_cost.json'),'w'),indent=1); print(out)
