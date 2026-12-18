"""Generate the markdown result tables in tables/ from results/*.json (no hand-typed numbers)."""
import json, os, math
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('KDD1373_RESULTS', os.path.join(PKG, 'results'))
OUT = os.path.join(PKG, 'tables')
L = lambda f: json.load(open(os.path.join(RES, f)))
pc = lambda x: f"{100 * x:.1f}%"
f3 = lambda x: f"{x:.3f}"


def table(name, title, note, head, rows):
    s = [f"# {title}", "", note, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    s += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(os.path.join(OUT, name), 'w').write("\n".join(s) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    M = L('rb2_pool_analyses.json'); A = L('recompute_quorum_purepy.json')
    lv = A['full']['levels']
    table('T01_rb2_quorum_levels.md', 'RewardBench 2, eight-model pool: every quorum level on the test split',
          'Source: rb2_pool_analyses.py, recompute_quorum_purepy.py. Mass is prompt-weighted.',
          ['Threshold', 'Quorum', 'Coverage', 'Mass', 'Gold accuracy'],
          [[k, f"{8 - round(8 * float(k))}-of-8", pc(v[0]), f3(v[1]), pc(v[2])] for k, v in lv.items()] +
          [['CRC (α=0.10)', f"threshold {A['full']['thr']}", pc(A['full']['crc_cov']), f3(A['full']['crc_mass']), pc(A['full']['crc_acc'])]])
    table('T02_fixed_quorum_vs_crc.md', 'Fixed voting rules versus CRC across subensembles (test split, α=0.10)',
          'Exceed = test mass above 0.10. Hindsight match = CRC chose the widest quorum with test mass ≤ 0.10.',
          ['Subensembles', 'Fixed majority exceed', 'CRC exceed (max)', 'Unanimity coverage', 'CRC coverage', 'Hindsight match'],
          [[f"{M_}-model ({A[f'M{M_}']['n']})", A[f'M{M_}']['maj_exceed'],
            f"{A[f'M{M_}']['crc_exceed']} ({f3(max(A[f'M{M_}']['crc_exceed_vals'])) if A[f'M{M_}']['crc_exceed_vals'] else '-'})",
            pc(A[f'M{M_}']['unan_cov']), pc(A[f'M{M_}']['crc_cov']), A[f'M{M_}']['match_hind']] for M_ in (4, 6)])
    D = M['D_ltt_full_pool']; E = M['E_resplits_500']
    table('T03_selection_conditioned.md', 'Selection-conditioned learn-then-test on RewardBench 2 (δ=0.10)',
          'Prompt-level fixed-sequence test with a Hoeffding-Bentkus p-value; 500 random prompt re-splits.',
          ['Target rate', 'Threshold', 'Coverage', 'Selected-set rate', 'Accuracy'],
          [[d['alpha'], d['thr'], pc(d['cov']), f3(d['rate_pb']), pc(d['acc'])] for d in D] +
          [['re-splits: LTT rate > 0.10', '', pc(E['ltt_cov']['mean']), f"{E['ltt_rate_exceed_frac']:.3f}", ''],
           ['re-splits: mass rule rate > 0.10', '', pc(E['crc_cov']['mean']), f"{E['crc_rate_exceed_frac']:.3f}", '']])
    F = M['F_error_dependence']
    table('T04_error_dependence.md', 'Error dependence in the eight-model RewardBench 2 pool (test split, prompt-weighted)',
          'Source: rb2_pool_analyses.py.',
          ['Statistic', 'Value'],
          [['min / mean / max pairwise error correlation', f"{f3(F['corr_min'])} / {f3(F['corr_mean'])} / {f3(F['corr_max'])}"],
           ['P(all eight wrong)', f"{100 * F['p_all_wrong']:.2f}%"], ['P(all wrong | unanimous)', pc(F['p_all_wrong_given_unanimous'])],
           ['ratio to independence', f"{F['p_all_wrong'] / F['independent_benchmark_p_all_wrong']:.0f}"]])
    S = L('rb2_naive_sweep.json'); sw = S['sweep_2000_fresh_splits']
    table('T05_naive_baselines_rb2.md', 'CRC versus naive calibration on RewardBench 2 (2,000 fresh prompt splits per n, α=0.10)',
          f"(a) = (1-α) quantile of instability; (b) = empirical mass ≤ α without the 1/(n+1) correction. (a) equals unique majority in {S['naive_equals_majority_draws']:,} of {S['naive_total_draws']:,} draws.",
          ['n', 'CRC cov', 'CRC exceed', '(b) cov', '(b) exceed', '(a) cov', '(a) exceed'],
          [[n, pc(v['crc']['cov']), pc(v['crc']['exceed']), pc(v['uncorr']['cov']), pc(v['uncorr']['exceed']), pc(v['naive']['cov']), pc(v['naive']['exceed'])] for n, v in sw.items()])
    FN = L('firm_naive.json')
    table('T06_naive_baselines_firm.md', 'CRC versus naive calibration on the firm panel (200 partitions, n=25, T=2, α=0.10)',
          'Exceed = partitions with realized test mass above 0.10.',
          ['Scoring', 'Rule', 'Coverage', 'Mean mass', 'Exceed (of 200)'],
          [[sc, r, pc(v['cov']), f3(v['mass']), v['exceed']] for sc, d in FN.items() for r, v in d.items()])
    AL = L('rb2_alt_losses.json')
    table('T07_alternative_losses.md', 'CRC with alternative disagreement losses on RewardBench 2 (eight models)',
          'On binary votes all three losses rank items by minority size; they differ in what α means.',
          ['Loss @ α', 'Quorum', 'Coverage', 'Accuracy', 'Own test mass', 'LOMO test mass'],
          [[k, v['quorum'], pc(v['cov']), pc(v['acc']), f3(v['test_mass_own']), f3(v['test_mass_lomo'])] for k, v in AL.items()])
    ID = L('identity.json')
    table('T08_lomo_identity.md', 'Exhaustive check: LOMO equals the share of members differing from the released (unique-median) tier',
          'Every vote pattern enumerated; patterns with a non-unique median always abstain (LOMO = 1).',
          ['Ensemble / tiers', 'Released patterns', 'Identity holds', 'Non-unique-median patterns'],
          [[k, v['patterns'], v['equal'], v['nonunique']] for k, v in ID.items()])
    G = L('magnitude.json'); TS = L('tie_share.json')
    table('T09_magnitude_loss.md', 'Indicator (LOMO) loss versus magnitude loss on the firm panel (200 partitions, α=0.10)',
          'Tie share = test firms with a non-unique median (always abstain).',
          ['Scoring', 'T', 'LOMO cov', 'LOMO mass', 'Magnitude cov', 'Magnitude own mass', 'LOMO mass under magnitude rule', 'Tie share'],
          [[k.split('|')[0], k.split('|')[1], pc(v['ind']['cov']), f3(v['ind']['own_mass']), pc(v['mag']['cov']), f3(v['mag']['own_mass']), f3(v['mag']['ind_mass']), pc(TS[k])] for k, v in G.items()])
    J = L('rb2_swap_joint.json')
    table('T10_joint_budget_coverage.md', 'Joint choice of budget and minimum coverage on RewardBench 2 (500 splits: 440 pilot, 441 final, 882 test; δ=0.10)',
          'Coverage is prompt-weighted. Pop. = coverage over all 1,763 prompts.',
          ['c_min', 'α chosen (counts)', 'Accepted', 'Accepted test cov', 'Accepted test mass', 'Accepted below c_min', 'Bound above pop. coverage'],
          [[c, {a: n for a, n in d['resplits']['alpha_counts'].items() if n}, d['resplits']['deployed'], pc(d['resplits']['accepted_test_cov_mean']) if d['resplits']['accepted_test_cov_mean'] is not None else '-',
            f3(d['resplits']['accepted_test_mass_mean']) if d['resplits']['accepted_test_mass_mean'] is not None else '-', d['resplits']['deployed_cov_below_cmin'], d['resplits']['pop_cov_below_lcb']] for c, d in J['D_joint'].items()])
    NR = L('firm_newref_multi.json'); PR = L('firm_ref_pool.json')
    table('T11_new_reference.md', 'Genuinely new reference sample: 30 firms outside the 75 (200 splits × 20 draws)',
          'Calibration and test firms fixed; maps refrozen and CRC recalibrated.',
          ['T', 'Original coverage', 'New-reference coverage', 'Mean mass', 'Draws above 0.10', 'Status changed', 'Jaccard'],
          [[T, pc(v['cov_orig']), pc(v['cov_new']), f3(v['mass_new']), f"{v['exceed_frac']:.4f}", pc(v['status_change']), f"{v['jaccard']:.3f}"] for T, v in NR.items()])
    table('T12_archived_candidate_swaps.md', 'Pool change with the archived candidates screened out in Appendix E (T=2, absolute)',
          'Kept for completeness; the main analysis uses the pinned Vertex models instead (T15).',
          ['Candidate', 'Replaced model', 'Coverage', 'Mean mass', 'Exceed', 'Jaccard'],
          [[r['ext'], r['drop'], pc(r['cov']), f3(r['mass']), r['exceed'], f"{r['jac']:.3f}"] for r in PR['B_pool_replacement']['rows']])
    C = J['C_swaps']
    table('T13_rb2_member_swaps.md', 'RewardBench 2: one-member swaps between subensembles (test split)',
          '', ['Size', 'Swap pairs', 'Mean Jaccard', 'Min', 'Max', 'Mean coverage shift'],
          [[k, v['swap_pairs'], f"{v['jac_mean']:.3f}", f"{v['jac_min']:.3f}", f"{v['jac_max']:.3f}", pc(v['cov_diff_mean'])] for k, v in C.items()])
    P = L('analysis.json'); V = L('analysis_versions.json'); TC = L('token_cost.json')
    tr = ', '.join('%s %.3f' % (k, v['token_ratio']) for k, v in TC.items())
    table('T14_vertex_protocols.md', 'Pinned-version acquisition on Vertex AI: protocols and templates (200 partitions, T=2, α=0.10)',
          f"Pairwise uses 12,400 calls per partition; call-matched absolute averages 14 samples per template at temperature 0.7 (12,600 calls). Token ratio pairwise/matched: {tr}. Fail closed = consistent-win score undefined (paper Section 3.1), counted as zero coverage.",
          ['Cell', 'Coverage', 'Mean mass', 'Exceed', 'Fail closed', 'Coverage over scorable'],
          [[k, pc(v['cov']), f"{v['mass']:.4f}", v['exceed'], v['fail_closed'], pc(v['cov_scorable']) if v['cov_scorable'] is not None else '-'] for k, v in P['A1'].items()])
    table('T15_vertex_pool_swaps.md', 'Pool change: one paper model replaced by one pinned Vertex model (original template, T=2)',
          'Jaccard against the original four-model selection.',
          ['Protocol', 'Replaced', 'Added', 'Coverage', 'Mean mass', 'Exceed', 'Fail closed', 'Jaccard'],
          [[r['scheme'], r['drop'], r['add'], pc(r['cov']), f"{r['mass']:.4f}", r['exceed'], r['fail_closed'], f"{r['jac']:.3f}"] for r in P['A4']] +
          [[s, 'all four', 'pinned pool', pc(v['cov']), f"{v['mass']:.4f}", v['exceed'], v['fail_closed'], f"{v['jac_vs_orig']:.3f}"] for s, v in P['A4_full_swap'].items()])
    table('T16_vertex_versions_reruns.md', 'Model-version changes and pinned reruns (original template)',
          'Version change: one member of the pinned pool replaced by a newer release of the same provider; refrozen and recalibrated.',
          ['Item', 'Coverage before → after', 'Mean mass after', 'Exceed after', 'Jaccard'],
          [[f"{r['scheme']}: {r['old']} → {r['new']}", f"{pc(r['base']['cov'])} → {pc(r['swapped']['cov'])}", f"{r['swapped']['mass']:.4f}", r['swapped']['exceed'], f"{r['jac']:.3f}"] for r in V['rows']] +
          [[f"rerun exact match, pairwise {m}", '', '', '', pc(v[0])] for m, v in P['A3']['exact_pw'].items()] +
          [[f"rerun exact match, absolute {m}", '', '', '', pc(v[0])] for m, v in P['A3']['exact_abs'].items()] +
          [['rerun selection Jaccard (absolute)', '', '', '', f"{P['A3']['jac_run1_run2_abs']:.3f}"]])
    table('T17_position_bias.md', 'Pairwise position diagnostics of the pinned models',
          'Share of calls answering A, and share of pairs with the same winner in both presentation orders.',
          ['Model@template', 'Calls', 'A share', 'Order-consistent'],
          [[k, v['calls'], pc(v['A_share']), pc(v['order_consistent'])] for k, v in P['position'].items()])
    NV = L('verify_new_numbers.json'); UN = L('unanimity_coverage.json'); Bs = NV['B_1000_resplits']; D = NV['D_99pools_200resplits']
    rows = [['allowed empirical calibration mass at n=25', f"{NV['A_allowed_empirical_mass_n25']:.3f}"]]
    rows += [[f'firm absolute T={T}: unique-majority calibration mass / CRC chose unanimity (of 200) / unanimity coverage',
              f"{NV['A_firm_abs_unique_majority_cal_mass'][str(T)]['mean_cal_mass_at_quarter']:.4f} / {UN[str(T)]['crc_chose_zero']} / {pc(UN[str(T)]['unanimity_cov'])}"] for T in range(2, 9) if str(T) in NV['A_firm_abs_unique_majority_cal_mass']]
    rows += [['firm absolute T=2: unanimity coverage / CRC coverage / CRC chose unanimity', f"{pc(UN['2']['unanimity_cov'])} / {pc(UN['2']['crc_cov'])} / {UN['2']['crc_chose_zero']}"]]
    rows += [[f'RewardBench 2 corrected calibration mass, rule {k}', f"{v:.4f}"] for k, v in NV['C_corrected_cal_mass'].items()]
    rows += [[f'1,000 re-splits, seed {s}: LTT max rate / CRC max mass / CRC mean rate', f"{v['ltt_rate_max']:.4f} / {v['crc_mass_max']:.4f} / {v['crc_rate_mean']:.4f}"] for s, v in Bs.items()]
    rows += [['99 subensembles x 200 re-splits: mean mass > 0.10, unique majority / CRC', f"{D['maj_mean_above']} / {D['crc_mean_above']} (by size {D['by_size']})"],
             ['six or more of eight wrong (test, prompt-weighted) / if independent', f"{pc(NV['E_six_or_more_wrong']['observed'])} / {100 * NV['E_six_or_more_wrong']['independent']:.2f}%"]]
    table('T18_summary_quantities.md', 'Additional summary quantities',
          'Re-split extremes depend on the seed; the reported values use seed 20260929.', ['Quantity', 'Value'], rows)
    print('tables written:', sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
