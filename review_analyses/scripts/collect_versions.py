import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
import collect
BASE=[j for j in collect.jobs() if j['t']=='T1' and '|run1|' in j['key'] and j['m']=='gemini']   # 75 abs + 5,550 pw keys, built before MODELS is swapped
collect.MODELS={'llama4':('us-east5','meta/llama-4-maverick-17b-128e-instruct-maas',{},0.35,1.15,8),
                'qwen3next':('global','qwen/qwen3-next-80b-a3b-instruct-maas',{},0.15,1.50,8)}
jobs=[]
for m in collect.MODELS:
    for j in BASE:
        k=dict(j); k['m']=m; k['key']=j['key'].replace('|gemini|',f'|{m}|'); jobs.append(k)
if __name__=='__main__':
    assert len(jobs)==2*(75+5550), len(jobs)
    collect.run(jobs)
