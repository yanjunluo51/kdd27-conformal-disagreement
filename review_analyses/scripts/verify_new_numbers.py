import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Recompute every number in the user's edited replies (2026-10-01) that has no existing result file."""
import gzip, itertools, json, math, sys
import numpy as np
sys.path.insert(0, ARTIFACT+'/scripts'); sys.dont_write_bytecode = True
import reproduce as R

out = {}
# ---------- A. firm panel, absolute, T>=3: calibration mass of the unique-majority level (u <= 1/4) ----------
A = {}
for T in range(3, 9):
    cal_m, test_m, thr0, thr_q = [], [], 0, 0
    for rep in range(R.SPLITS):
        ref, cal, te = R.three_way_split(R.FIRMS, rep)
        ss, _ = R._score_inductive_split('absolute', ref, cal, te)
        ci = R.instability_from_tiers(R._tier_maps_from_reference(ss, 'calibration', T), cal)
        cal_m.append(sum(v for v in ci.values() if v <= 0.25) / len(ci))
        t = R.crc_threshold(ci, candidates=R.lomo_instability_support(4, T))
        thr0 += (t == 0.0)
    A[T] = dict(mean_cal_mass_at_quarter=float(np.mean(cal_m)), crc_chose_zero=thr0)
out['A_firm_abs_unique_majority_cal_mass'] = A
out['A_allowed_empirical_mass_n25'] = (0.10 * 26 - 1) / 25

# ---------- RewardBench 2 data ----------
P = json.load(gzip.open(ARTIFACT+'/data/rewardbench2_panel8_pairwise_votes.json.gz', 'rt'))['pairs']
V = np.array([p['votes'] for p in P]); G = np.array([p['gold_label'] for p in P])
pids = sorted({p['prompt_id'] for p in P}); ix = {q: i for i, q in enumerate(pids)}
g = np.array([ix[p['prompt_id']] for p in P]); NP = len(pids); cnt = np.bincount(g, minlength=NP); w = 1 / cnt[g]
cal = np.array([p['split'] == 'calibration' for p in P]); calp = np.unique(g[cal]); tep = np.unique(g[~cal])


def lomo(v):
    M = v.shape[1]; s = v.sum(1); k = np.maximum(s, M - s)
    return np.where(k == M / 2, 1.0, (M - k) / M)


def support(M): return sorted({(M - k) / M for k in range(M // 2 + 1, M + 1)})


def ploss(u, lam): return np.bincount(g, weights=w * u * (u <= lam), minlength=NP)
def pshare(u, lam): return np.bincount(g, weights=w * (u <= lam), minlength=NP)


def crc(u, ps, sup, a=0.10):
    n = len(ps); t = None
    for lam in sup:
        if n / (n + 1) * ploss(u, lam)[ps].mean() + 1 / (n + 1) <= a + 1e-12: t = lam
    return t


# ---------- C. corrected calibration masses for k = 8,7,6,5 (eight models, original split) ----------
u8 = lomo(V); n = len(calp)
out['C_corrected_cal_mass'] = {f'k={8 - round(8 * lam)}': float(n / (n + 1) * ploss(u8, lam)[calp].mean() + 1 / (n + 1)) for lam in support(8)}

# ---------- B. learn-then-test and CRC over 1,000 random prompt re-splits (eight models) ----------
def h1(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12); b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def hb_p(mean, n, a):
    from scipy.stats import binom
    return min(1.0, math.exp(-n * h1(min(mean, a), a)), math.e * binom.cdf(math.ceil(n * mean), n, a))


def ltt(ps, sup, a=0.10, d=0.10):
    t = None
    for lam in sup:
        l = ploss(u8, lam)[ps]; s = pshare(u8, lam)[ps]
        if hb_p(float((l - a * s + a).mean()), len(ps), a) <= d: t = lam
        else: break
    return t


B = {}
for seed in (20260929, 20261001, 7):
    rng = np.random.default_rng(seed); lr, cm, cr = [], [], []
    for _ in range(1000):
        perm = rng.permutation(NP); c, t_ = perm[:881], perm[881:]
        tl = ltt(c, support(8)); lr.append(float(ploss(u8, tl)[t_].mean() / pshare(u8, tl)[t_].mean()))
        tc = crc(u8, c, support(8)); m = float(ploss(u8, tc)[t_].mean()); cm.append(m); cr.append(m / float(pshare(u8, tc)[t_].mean()))
    B[seed] = dict(ltt_rate_max=max(lr), ltt_rate_exceed=sum(x > 0.10 for x in lr), crc_mass_max=max(cm), crc_rate_mean=float(np.mean(cr)), crc_rate_exceed=sum(x > 0.10 for x in cr))
out['B_1000_resplits'] = B

# ---------- D. 99 pools x 200 re-splits: mean test mass of unique majority and of CRC ----------
rng = np.random.default_rng(20261001); splits = [rng.permutation(NP) for _ in range(200)]
D = {'maj_mean_above': 0, 'crc_mean_above': 0, 'by_size': {}}
for M in (4, 6, 8):
    sup = support(M); maj = max(l for l in sup if l < 1); cnt_maj = cnt_crc = 0
    for idx in itertools.combinations(range(8), M):
        u = lomo(V[:, list(idx)]); mm, mc = [], []
        for perm in splits:
            c, t_ = perm[:881], perm[881:]
            mm.append(np.bincount(g, weights=w * u * (u <= maj), minlength=NP)[t_].mean())
            tc = None; n_ = len(c)
            for lam in sup:
                if n_ / (n_ + 1) * np.bincount(g, weights=w * u * (u <= lam), minlength=NP)[c].mean() + 1 / (n_ + 1) <= 0.10 + 1e-12: tc = lam
            mc.append(np.bincount(g, weights=w * u * (u <= tc), minlength=NP)[t_].mean() if tc is not None else 0.0)
        cnt_maj += np.mean(mm) > 0.10; cnt_crc += np.mean(mc) > 0.10
    D['by_size'][M] = dict(maj=int(cnt_maj), crc=int(cnt_crc)); D['maj_mean_above'] += int(cnt_maj); D['crc_mean_above'] += int(cnt_crc)
out['D_99pools_200resplits'] = D

# ---------- E. six or more of eight wrong (test, prompt-weighted) and the independence value ----------
te = ~cal; err = (V[te] != G[te][:, None]).astype(int); wt = w[te] / w[te].sum()
k_wrong = err.sum(1); mu = (wt[:, None] * err).sum(0)
pb = np.zeros(9); pb[0] = 1.0
for p_ in mu:
    pb = np.concatenate([pb[:1] * (1 - p_), pb[1:] * (1 - p_) + pb[:-1] * p_])
out['E_six_or_more_wrong'] = dict(observed=float((wt * (k_wrong >= 6)).sum()), independent=float(pb[6:].sum()))
json.dump(out, open(RESULTS+'/verify_new_numbers.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
