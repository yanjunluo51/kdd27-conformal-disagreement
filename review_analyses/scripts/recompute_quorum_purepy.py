import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Independent recomputation: pure Python + original repo CRC/metrics functions. No numpy."""
import sys,gzip,json,itertools,math,statistics as st,random
S=ARTIFACT+''
sys.path.insert(0,S+'/scripts'); sys.dont_write_bytecode=True
import rewardbench2_gold as gold, rewardbench2_panel_sensitivity as panel
payload=panel.load_derived(__import__('pathlib').Path(S+'/data/rewardbench2_panel8_pairwise_votes.json.gz'))
rows=payload['pairs']; out={}
def evalpool(idx):
    pr=panel.panel_rows(rows,idx); cal=[r for r in pr if r['split']=='calibration']; te=[r for r in pr if r['split']=='test']
    sup=gold.binary_lomo_support(len(idx)); thr,_=gold.prompt_crc_threshold(cal,alpha=0.10,candidates=sup)
    lv=[s for s in sup if s<1]; fx={l:gold._metrics(te,l) for l in lv}
    return thr,gold._metrics(te,thr),fx,lv
# full pool
thr,c,fx,lv=evalpool(tuple(range(8)))
out['full']={'thr':thr,'crc_cov':c['coverage'],'crc_mass':c['prompt_instability_mass'],'crc_acc':c['gold_accuracy'],
 'levels':{str(l):(fx[l]['coverage'],fx[l]['prompt_instability_mass'],fx[l]['gold_accuracy']) for l in lv}}
# vote-count check of quorum meaning
te=[r for r in panel.panel_rows(rows,tuple(range(8))) if r['split']=='test']
out['quorum_map']=sorted({(max(sum(r['votes']),8-sum(r['votes'])),r['instability']) for r in te})
for M in (4,6):
    res=[evalpool(i) for i in itertools.combinations(range(8),M)]
    top=lambda r:r[3][-1]
    d={'n':len(res),'thr_counts':{str(k):sum(r[0]==k for r in res) for k in set(r[0] for r in res)},
       'maj_exceed':sum(r[2][top(r)]['prompt_instability_mass']>0.10 for r in res),
       'crc_exceed':sum(r[1]['prompt_instability_mass']>0.10 for r in res),
       'crc_exceed_vals':[r[1]['prompt_instability_mass'] for r in res if r[1]['prompt_instability_mass']>0.10],
       'unan_cov':st.mean(r[2][0.0]['coverage'] for r in res),'crc_cov':st.mean(r[1]['coverage'] for r in res),
       'match_hind':sum(r[0]==max([l for l in r[3] if r[2][l]['prompt_instability_mass']<=0.10],default=None) for r in res)}
    out[f'M{M}']=d
# error dependence, pure python, both weightings
tp={}
for r in te: tp.setdefault(r['prompt_id'],[]).append(r)
W=[];E=[]
for p,rs in tp.items():
    for r in rs: W.append(1/len(rs)/len(tp)); E.append([int(v!=r['gold_label']) for v in r['votes']])
def dep(W,E):
    tw=sum(W); mu=[sum(w*e[m] for w,e in zip(W,E))/tw for m in range(8)]; cs=[]
    for a,b in itertools.combinations(range(8),2):
        j=sum(w*e[a]*e[b] for w,e in zip(W,E))/tw; cs.append((j-mu[a]*mu[b])/math.sqrt(mu[a]*(1-mu[a])*mu[b]*(1-mu[b])))
    allw=sum(w for w,e in zip(W,E) if sum(e)==8)/tw
    un=sum(w for w,e,r in zip(W,E,[x for p in tp for x in tp[p]]) if sum(r['votes']) in (0,8))/tw
    return dict(cmin=min(cs),cmax=max(cs),cmean=st.mean(cs),allwrong=allw,given_unan=allw/un,ratio=allw/math.prod(mu))
out['dep_prompt_weighted']=dep(W,E); out['dep_pair_equal']=dep([1]*len(E),E)
json.dump(out,open(_os.path.join(RESULTS,'recompute_quorum_purepy.json'),'w'),indent=1,default=str); print(json.dumps(out,indent=1,default=str))
