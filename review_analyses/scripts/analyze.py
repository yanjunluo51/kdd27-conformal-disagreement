import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Analyses A1-A4 of protocol.md. Reads records.jsonl only through successfully parsed records."""
import itertools, json, os, sys, statistics as st
from collections import defaultdict
sys.path.insert(0, ARTIFACT+'/scripts'); sys.dont_write_bytecode = True
import reproduce as R

HERE = os.path.dirname(os.path.abspath(__file__))
VM = ['gemini', 'qwen3', 'llama33', 'dsv32']
TPL = ['T1', 'T2', 'T3']
SCALE = {'T1': (0, 10), 'T2': (1, 7), 'T3': (0, 100)}
A = 0.10

rec = {}
for line in open(os.path.join(DATA, 'vertex_records.jsonl')):
    r = json.loads(line)
    if r.get('value') is not None:
        rec[r['key']] = r
resc = lambda t, v: (v - SCALE[t][0]) / (SCALE[t][1] - SCALE[t][0])

ABS = dict(R.ABS)      # original archive: model|F -> score
PAIR = dict(R.PAIR)    # original archive: model|first|second|o -> winner id
missing = defaultdict(int)
for t in TPL:
    for m in VM:
        for f in R.FIRMS:
            k = f"abs|run1|{t}|{m}|{f}|s0"
            if k in rec: ABS[f"{m}@{t}|{f}"] = rec[k]['value']
            else: missing[f'abs {t} {m}'] += 1
            k2 = f"abs|run2|T1|{m}|{f}|s0"
            if t == 'T1' and k2 in rec: ABS[f"{m}@T1r2|{f}"] = rec[k2]['value']
            s = [resc(tt, rec[f"abs|matched|{tt}|{m}|{f}|s{i}"]['value']) for tt in TPL for i in range(1, 15) if f"abs|matched|{tt}|{m}|{f}|s{i}" in rec]
            if t == 'T1':
                if len(s) == 42: ABS[f"{m}@matched|{f}"] = st.mean(s)
                else: missing[f'matched {m}'] += 1
        for a in range(75):
            for b in range(a + 1, 75):
                x, y = R.FIRMS[a], R.FIRMS[b]
                for o, win_letter_map in (('o1', {'A': x, 'B': y}), ('o2', {'A': y, 'B': x})):
                    k = f"pw|run1|{t}|{m}|{x}|{y}|{o}"
                    if k in rec: PAIR[f"{m}@{t}|{x}|{y}|{o}"] = win_letter_map[rec[k]['value']]
                    else: missing[f'pw {t} {m}'] += 1


def scores(models, scheme, ref, items):
    out = {}
    for m in models:
        if scheme == 'abs':
            out[m] = {i: ABS[f"{m}|{i}"] for i in items}
        else:
            out[m] = R.consistent_win_scores(m, ref, items, pair_data=PAIR, item_order=R.FIRMS)
    return out


def run_split(models, scheme, ref, cal, te, T=2):
    ss = {'reference': scores(models, scheme, ref, ref), 'calibration': scores(models, scheme, ref, cal), 'test': scores(models, scheme, ref, te)}
    ci = R.instability_from_tiers(R._tier_maps_from_reference(ss, 'calibration', T, models=models), cal, models=models)
    ti = R.instability_from_tiers(R._tier_maps_from_reference(ss, 'test', T, models=models), te, models=models)
    t = R.crc_threshold(ci, candidates=R.lomo_instability_support(len(models), T))
    m = R.evaluate_threshold(ti, t)
    return {i for i in te if t is not None and ti[i] <= t}, m


def sweep(models, scheme):
    """Paper Section 3.1: an undefined consistent-win score stops the procedure (fail closed, no rule = abstain on all)."""
    sel, rows, ok = [], [], []
    for rep in range(R.SPLITS):
        ref, cal, te = R.three_way_split(R.FIRMS, rep)
        try:
            s, m = run_split(models, scheme, ref, cal, te); ok.append(True)
        except ValueError as e:
            if 'unscorable' not in str(e): raise
            s, m = set(), {'coverage': 0.0, 'mass': 0.0, 'rate': 0.0}; ok.append(False)
        sel.append(s); rows.append(m)
    good = [r for r, o in zip(rows, ok) if o]
    return sel, dict(cov=st.mean(r['coverage'] for r in rows), mass=st.mean(r['mass'] for r in rows),
                     exceed=sum(r['mass'] > A for r in rows), rate=st.mean(r['rate'] for r in rows),
                     fail_closed=ok.count(False),
                     cov_scorable=st.mean(r['coverage'] for r in good) if good else None,
                     mass_scorable=st.mean(r['mass'] for r in good) if good else None)


def jac(S1, S2):
    v = [len(a & b) / len(a | b) for a, b in zip(S1, S2) if a | b]
    return st.mean(v) if v else None


out = {'missing': dict(missing)}
if any(missing.values()):
    print('MISSING', dict(missing))
# A1 + A2
A1, SEL = {}, {}
for t in TPL:
    for scheme in ('abs', 'pw'):
        SEL[(t, scheme)], A1[f'{t}|{scheme}'] = sweep([f'{m}@{t}' for m in VM], scheme)
SEL[('matched', 'abs')], A1['matched|abs'] = sweep([f'{m}@matched' for m in VM], 'abs')
SEL[('orig', 'abs')], A1['orig|abs'] = sweep(R.MODELS, 'abs')
SEL[('orig', 'pw')], A1['orig|pw'] = sweep(R.MODELS, 'pw')
out['A1'] = A1
out['A2'] = {s: dict(cov_range=[min(A1[f'{t}|{s}']['cov'] for t in TPL), max(A1[f'{t}|{s}']['cov'] for t in TPL)],
                     jac_between_templates=st.mean(jac(SEL[(a, s)], SEL[(b, s)]) for a, b in itertools.combinations(TPL, 2)))
             for s in ('abs', 'pw')}
# A3 repeat
exact_abs = {m: [rec[f"abs|run2|T1|{m}|{f}|s0"]['value'] == rec[f"abs|run1|T1|{m}|{f}|s0"]['value'] for f in R.FIRMS if f"abs|run2|T1|{m}|{f}|s0" in rec and f"abs|run1|T1|{m}|{f}|s0" in rec] for m in VM}
exact_pw = {m: [rec[k]['value'] == rec[k.replace('|run2|', '|run1|')]['value'] for k in rec if k.startswith(f"pw|run2|T1|{m}|") and k.replace('|run2|', '|run1|') in rec] for m in VM}
A3 = {'exact_abs': {m: (sum(v) / len(v) if v else None, len(v)) for m, v in exact_abs.items()},
      'exact_pw': {m: (sum(v) / len(v) if v else None, len(v)) for m, v in exact_pw.items()}}
if all(len(v) == 75 for v in exact_abs.values()):
    S2, A3['run2_abs'] = sweep([f'{m}@T1r2' for m in VM], 'abs'); A3['jac_run1_run2_abs'] = jac(SEL[('T1', 'abs')], S2)
out['A3'] = A3
# A4 pool change with qualified pinned models, T1
A4 = []
for scheme in ('abs', 'pw'):
    for drop in R.MODELS:
        for add in VM:
            pool = [m for m in R.MODELS if m != drop] + [f'{add}@T1']
            S, met = sweep(pool, scheme)
            A4.append(dict(scheme=scheme, drop=drop, add=add, **met, jac=jac(SEL[('orig', scheme)], S)))
out['A4'] = A4
out['A4_summary'] = {s: dict(cov_range=[min(r['cov'] for r in A4 if r['scheme'] == s), max(r['cov'] for r in A4 if r['scheme'] == s)],
                             mass_max=max(r['mass'] for r in A4 if r['scheme'] == s), exceed_max=max(r['exceed'] for r in A4 if r['scheme'] == s),
                             jac_range=[min(r['jac'] for r in A4 if r['scheme'] == s), max(r['jac'] for r in A4 if r['scheme'] == s)],
                             jac_mean=st.mean(r['jac'] for r in A4 if r['scheme'] == s)) for s in ('abs', 'pw')}
out['A4_full_swap'] = {s: dict(**A1[f'T1|{s}'], jac_vs_orig=jac(SEL[('orig', s)], SEL[('T1', s)])) for s in ('abs', 'pw')}
POS = {}
for t in TPL:
    for m in VM:
        pw = {k: r['value'] for k, r in rec.items() if k.startswith(f"pw|run1|{t}|{m}|")}
        pairs = {}
        for k, v in pw.items():
            _, _, _, _, x, y, o = k.split('|')
            pairs.setdefault((x, y), {})[o] = (x if v == 'A' else y) if o == 'o1' else (y if v == 'A' else x)
        both = [d for d in pairs.values() if len(d) == 2]
        POS[f'{m}@{t}'] = dict(calls=len(pw), A_share=sum(v == 'A' for v in pw.values()) / len(pw) if pw else None,
                               order_consistent=sum(d['o1'] == d['o2'] for d in both) / len(both) if both else None)
out['position'] = POS
cost = defaultdict(float); calls = defaultdict(int)
for k, r in rec.items():
    if k.split('|')[3] not in VM:
        continue   # bookkeeping covers the four pinned models of protocol.md only (version-change models are counted in analyze_versions)
    cost[k.split('|')[1]] += r.get('cost', 0) or 0; calls[k.split('|')[1]] += 1
out['cost_usd'] = dict(cost); out['calls'] = dict(calls)
out['returned_models'] = sorted({r.get('returned_model') for k, r in rec.items() if k.split('|')[3] in VM})
json.dump(out, open(os.path.join(RESULTS, 'analysis.json'), 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'A4'}, indent=1, default=str))
