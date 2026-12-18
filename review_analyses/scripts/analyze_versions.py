import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""protocol_versions.md: swap one pinned member for its successor version (T1), refreeze and recalibrate."""
import json, os, statistics as st
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze.py')).read().split("out = {'missing'")[0]
exec(src)
for m in ('llama4', 'qwen3next'):
    for f in R.FIRMS:
        k = f"abs|run1|T1|{m}|{f}|s0"
        if k in rec: ABS[f"{m}@T1|{f}"] = rec[k]['value']
        else: missing[f'abs {m}'] += 1
    for a in range(75):
        for b in range(a + 1, 75):
            x, y = R.FIRMS[a], R.FIRMS[b]
            for o, mp in (('o1', {'A': x, 'B': y}), ('o2', {'A': y, 'B': x})):
                k = f"pw|run1|T1|{m}|{x}|{y}|{o}"
                if k in rec: PAIR[f"{m}@T1|{x}|{y}|{o}"] = mp[rec[k]['value']]
                else: missing[f'pw {m}'] += 1
base = [f'{m}@T1' for m in VM]
out = {'missing': {k: v for k, v in missing.items() if 'llama4' in k or 'qwen3next' in k}, 'rows': []}
for scheme in ('abs', 'pw'):
    S0, m0 = sweep(base, scheme)
    for old, new in (('llama33', 'llama4'), ('qwen3', 'qwen3next')):
        pool = [p if p != f'{old}@T1' else f'{new}@T1' for p in base]
        S1, m1 = sweep(pool, scheme)
        out['rows'].append(dict(scheme=scheme, old=old, new=new, base=m0, swapped=m1, jac=jac(S0, S1)))
json.dump(out, open(os.path.join(RESULTS, 'analysis_versions.json'), 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
