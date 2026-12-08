"""Recompute the numbers reported in the paper from the raw run ledgers.

Nothing here calls a model API. The script reads the frozen ledgers
(primary_attempts.jsonl), the CV evidence manifests and the protected
truth manifests, then prints every table and effect used in the paper.

The truth manifests are not part of this repository. Point the script at
your own copy of the run folders:

    python analysis/reproduce_results.py \
        --study1-runs   <...>/runs/lefood_locked_test72_structured_cv_confirmatory_v2 \
        --study1-truth  <...>/artifacts/lefood_locked_test72_structured_cv_v1/protected/truth_manifest.json \
        --study1-inputs <...>/artifacts/lefood_locked_test72_structured_cv_v1/locked_test_inference_manifest.json \
        --study2-runs   <...>/runs/lefood_followup_four_groups72_collection_v1 \
        --study2-truth  <...>/artifacts/lefood_followup_four_groups72_scoring_v1/protected \
        --study2-inputs <...>/artifacts/lefood_followup_four_groups72_inputs_v1 \
        --out results.json
"""
import argparse, collections, glob, json, os
import numpy as np
from scipy.optimize import linprog
from scipy.stats import spearmanr

MODELS = ['gemini_flash38_batch', 'anthropic', 'openai', 'together_minimax']
NAMES = {'gemini_flash38_batch': 'Gemini 3.8 Flash', 'anthropic': 'Claude Sonnet 5',
         'openai': 'GPT-5.6 Terra', 'together_minimax': 'MiniMax-M3'}
VIEWS = ['post_only', 'pre_post']
INPUTS = ['raw_only', 'raw_plus_structured_cv']
FALLBACK_G = 10.0          # median after-weight of the training split
N_BOOT = 10_000
SEEDS = {'study1': 20260928, 'study2': 20261106}


def cv_areas(paths):
    out = {}
    for p in paths:
        for s in json.load(open(p))['samples']:
            pe = s['panel_evidence']
            out[s['sample_key']] = (pe['after']['total_foreground_area_px'],
                                    pe['before']['total_foreground_area_px'],
                                    pe['after']['mask_empty'])
    return out


def load_study(name, ledgers, truth_files, input_files):
    truth = {}
    for f in truth_files:
        for s in json.load(open(f))['samples']:
            truth[s['sample_key']] = s
    recs = [json.loads(line) for f in ledgers for line in open(f)]
    areas = cv_areas(input_files)
    keys = sorted(truth); ix = {k: i for i, k in enumerate(keys)}; n = len(keys)
    Y = np.array([truth[k]['weight_after_g'] for k in keys], float)
    FR_true = np.array([truth[k]['leftover_fraction'] for k in keys], float)
    P = np.zeros((4, 2, 2, n)); ANS = np.zeros_like(P, bool); FR = np.full_like(P, np.nan)
    outcomes = collections.Counter(); lat = collections.defaultdict(list); cost = collections.defaultdict(list)
    for r in recs:
        i = (MODELS.index(r['target_id']), VIEWS.index(r['view_condition']),
             INPUTS.index(r['input_variant']), ix[r['sample_key']])
        answered = r['primary_outcome'] == 'answered'
        outcomes[r['primary_outcome']] += 1
        P[i] = r['primary_prediction']['predicted_leftover_mass_g'] if answered else FALLBACK_G
        ANS[i] = answered
        if answered:
            FR[i] = r['primary_prediction']['predicted_leftover_fraction']
        tel = (r['provider_attempts'][0].get('telemetry') if r.get('provider_attempts') else None) or {}
        if tel.get('latency_ms') is not None:
            lat[r['target_id']].append(tel['latency_ms'] / 1000)
        if r.get('cost_usd') is not None:
            cost[r['target_id']].append(r['cost_usd'])
        elif tel.get('input_tokens') is not None:   # no cache info: price at the uncached list rate
            pe = r['cost_basis']['price_entry']
            cost[r['target_id']].append(tel['input_tokens'] * pe['input_per_million_usd'] / 1e6
                                        + (tel.get('output_tokens') or 0) * pe['output_per_million_usd'] / 1e6)
    rng = np.random.default_rng(SEEDS[name])
    return dict(name=name, n=n, Y=Y, FR_true=FR_true, P=P, ANS=ANS, FR=FR, E=np.abs(P - Y),
                AA=np.array([areas[k][0] for k in keys], float), AB=np.array([areas[k][1] for k in keys], float),
                ME=np.array([areas[k][2] for k in keys]), boot=rng.integers(0, n, (N_BOOT, n)),
                outcomes=dict(outcomes), lat=lat, cost=cost)


def ci(d, boot):
    """Mean of per-pair differences with a percentile bootstrap CI and two-sided p."""
    bs = d[boot].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(est=round(float(d.mean()), 3), lo=round(float(lo), 3), hi=round(float(hi), 3), p=round(float(p), 4))


def holm(pvals):
    order = sorted(pvals, key=pvals.get); k = len(order); out, run = {}, 0.0
    for j, key in enumerate(order):
        run = max(run, min(1.0, (k - j) * pvals[key])); out[key] = round(run, 4)
    return out


def lad_fit(X, y):
    """Median (least-absolute-deviation) regression via linear programming."""
    n, p = X.shape
    c = np.r_[np.zeros(p), np.ones(n), np.ones(n)]
    A = np.c_[X, np.eye(n), -np.eye(n)]
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method='highs')
    return res.x[:p]


def summarize(d):
    o = {'n_pairs': d['n'], 'outcomes': d['outcomes'],
         'after_weight': dict(median=float(np.median(d['Y'])), mean=round(float(d['Y'].mean()), 2),
                              max=float(d['Y'].max()), empty=int((d['Y'] == 0).sum()))}
    E, P, Y, B = d['E'], d['P'], d['Y'], d['boot']
    o['constant_10g'] = dict(mae=round(float(np.abs(FALLBACK_G - Y).mean()), 2), bias=round(float((FALLBACK_G - Y).mean()), 2))
    o['models'] = {}
    for mi, m in enumerate(MODELS):
        e = P[mi] - Y
        o['models'][m] = dict(mae=round(float(E[mi].mean()), 2), rmse=round(float(np.sqrt((e ** 2).mean())), 2),
                              bias=round(float(e.mean()), 2), coverage=round(float(d['ANS'][mi].mean()) * 100, 1),
                              configs={f'{v}|{k}': dict(mae=round(float(E[mi, vi, ki].mean()), 2),
                                                        answered=int(d['ANS'][mi, vi, ki].sum()))
                                       for vi, v in enumerate(VIEWS) for ki, k in enumerate(INPUTS)})
    # paired effects (negative = lower error)
    groups = {'primary_gpt_minimax': [2, 3], 'pooled_4': [0, 1, 2, 3], **{m: [i] for i, m in enumerate(MODELS)}}
    o['cv_effect'] = {g: ci((E[ms][:, :, 1] - E[ms][:, :, 0]).mean((0, 1)), B) for g, ms in groups.items()}
    o['view_effect'] = {g: ci((E[ms][:, 1] - E[ms][:, 0]).mean((0, 1)), B) for g, ms in groups.items()}
    o['view_effect']['three_models_without_minimax'] = ci((E[:3][:, 1] - E[:3][:, 0]).mean((0, 1)), B)
    o['view_effect']['gemini_within_raw_cv'] = ci(E[0, 1, 1] - E[0, 0, 1], B)
    o['model_vs_gemini'] = {m: ci(E[mi].mean((0, 1)) - E[0].mean((0, 1)), B) for mi, m in enumerate(MODELS) if mi}
    # Holm over the model-specific tests of each study
    if d['name'] == 'study1':
        o['holm_generalizations'] = holm({m: o['cv_effect'][m]['p'] for m in MODELS[:2]})
    else:
        tests = {f'cv:{m}': o['cv_effect'][m]['p'] for m in MODELS}
        tests.update({f'view:{m}': o['view_effect'][m]['p'] for m in MODELS})
        o['holm_model_specific'] = holm(tests)
    # leftover-fraction error, cells answered under both views
    diffs = collections.defaultdict(list); before, after = [], []
    for mi in range(4):
        for ki in range(2):
            for s in range(d['n']):
                a, b = d['FR'][mi, 0, ki, s], d['FR'][mi, 1, ki, s]
                if not (np.isnan(a) or np.isnan(b)):
                    ea, eb = abs(a - d['FR_true'][s]), abs(b - d['FR_true'][s])
                    before.append(ea); after.append(eb); diffs[s].append(eb - ea)
    cells = np.array([x for s in range(d['n']) for x in diffs.get(s, [])])
    # cluster bootstrap over pairs, cell-weighted mean
    sums = np.array([sum(diffs.get(s, [])) for s in range(d['n'])]); cnt = np.array([len(diffs.get(s, [])) for s in range(d['n'])])
    bs = sums[B].sum(1) / cnt[B].sum(1); lo, hi = np.percentile(bs, [2.5, 97.5])
    o['fraction_error'] = dict(cells=len(cells), after_only=round(float(np.mean(before)), 3),
                               before_after=round(float(np.mean(after)), 3), diff=round(float(cells.mean()), 3),
                               lo=round(float(lo), 3), hi=round(float(hi), 3))
    # signed error by mass band
    bands = [('0', Y == 0), ('1-9', (Y > 0) & (Y < 10)), ('10-29', (Y >= 10) & (Y < 30)), ('30-74', (Y >= 30) & (Y < 75)), ('75+', Y >= 75)]
    o['bias_by_band'] = {b: dict(n=int(mk.sum()), **{m: round(float((P[mi] - Y)[..., mk].mean()), 1) for mi, m in enumerate(MODELS)})
                         for b, mk in bands}
    # non-empty plates and relative error
    ne = Y > 0; sub = np.random.default_rng(2).integers(0, ne.sum(), (N_BOOT, ne.sum()))
    o['non_empty'] = dict(n=int(ne.sum()), constant_10g=round(float(np.abs(FALLBACK_G - Y[ne]).mean()), 2))
    for mi, m in enumerate(MODELS):
        o['non_empty'][m] = dict(mae=round(float(E[mi][..., ne].mean()), 2),
                                 relative=round(float(E[mi][..., ne].mean() / Y[ne].mean()), 3),
                                 zero_on_empty=round(float(((P[mi] == 0) & d['ANS'][mi])[..., ~ne].mean()), 3),
                                 cv_effect=ci((E[mi][:, 1] - E[mi][:, 0]).mean(0)[ne], np.random.default_rng(1).integers(0, ne.sum(), (N_BOOT, ne.sum()))))
        if mi:
            o['non_empty'][m]['minus_gemini'] = ci((E[mi].mean((0, 1)) - E[0].mean((0, 1)))[ne], sub)
    # weight-based checks of the segmentation evidence
    agree = (ne & ~d['ME']) | (~ne & d['ME']); cvp = (E[:, :, 1] - E[:, :, 0]).mean((0, 1))
    o['mask_checks'] = dict(food_marked_on_empty=f"{int((~d['ME'][~ne]).sum())}/{int((~ne).sum())}",
                            median_area_share_on_empty=round(float(np.median(d['AA'][~ne]) / 512 / 512), 4),
                            mask_empty_on_non_empty=f"{int(d['ME'][ne].sum())}/{int(ne.sum())}",
                            spearman_area_vs_mass_non_empty=round(float(spearmanr(d['AA'][ne], Y[ne]).correlation), 3),
                            cv_effect_mask_agrees=round(float(cvp[agree].mean()), 2),
                            cv_effect_mask_disagrees=round(float(cvp[~agree].mean()), 2))
    o['ops'] = {m: dict(median_latency_s=round(float(np.median(d['lat'][m])), 2) if d['lat'][m] else None,
                        mean_cost_usd=round(float(np.mean(d['cost'][m])), 5) if d['cost'][m] else None) for m in MODELS}
    return o


def area_baseline(s1, s2):
    """LAD regression on segmented after/before area: fit on Study 2, test on Study 1; 5-fold CV in Study 2."""
    F = lambda d: np.c_[np.ones(d['n']), d['AA'] / 1e4, d['AB'] / 1e4]
    w = lad_fit(F(s2), s2['Y']); e1 = np.abs(np.clip(F(s1) @ w, 0, None) - s1['Y'])
    folds = np.random.default_rng(0).permutation(s2['n']) % 5; p2 = np.zeros(s2['n'])
    for k in range(5):
        tr = folds != k; p2[~tr] = np.clip(F(s2)[~tr] @ lad_fit(F(s2)[tr], s2['Y'][tr]), 0, None)
    e2 = np.abs(p2 - s2['Y'])
    out = {'coef': [round(float(x), 4) for x in w]}
    for name, d, e in [('study1', s1, e1), ('study2_cv', s2, e2)]:
        out[name] = dict(mae=round(float(e.mean()), 2),
                         **{f'{m}_minus_baseline': ci(d['E'][mi].mean((0, 1)) - e, d['boot']) for mi, m in enumerate(MODELS)})
    return out


def recalibration(s1, s2):
    out = {}
    for mi, m in enumerate(MODELS):
        p = s2['P'][mi].ravel(); y = np.tile(s2['Y'], 4)
        a, b = np.linalg.lstsq(np.c_[np.ones_like(p), p], y, rcond=None)[0]
        pl, Y = s1['P'][mi], s1['Y']; pc = np.clip(a + b * pl, 0, None); big = Y >= 75
        out[m] = dict(a=round(float(a), 2), b=round(float(b), 3),
                      study1_mae=[round(float(np.abs(pl - Y).mean()), 2), round(float(np.abs(pc - Y).mean()), 2)],
                      study1_bias_75g_plus=[round(float((pl - Y)[..., big].mean()), 1), round(float((pc - Y)[..., big].mean()), 1)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ['study1-runs', 'study1-truth', 'study1-inputs', 'study2-runs', 'study2-truth', 'study2-inputs']:
        ap.add_argument('--' + a, required=True)
    ap.add_argument('--out', default='results.json')
    a = ap.parse_args()
    s1 = load_study('study1',
                    [os.path.join(a.study1_runs, f, 'ledger', 'primary_attempts.jsonl') for f in ['gemini_batch', 'sync_gpt_minimax_claude']],
                    [a.study1_truth], [a.study1_inputs])
    s2 = load_study('study2',
                    sorted(glob.glob(os.path.join(a.study2_runs, 'execution_group0*', 'group0*_primary_attempts.jsonl'))),
                    sorted(glob.glob(os.path.join(a.study2_truth, 'group_0*', 'truth_manifest.json'))),
                    sorted(glob.glob(os.path.join(a.study2_inputs, 'group_0*', 'followup_inference_manifest.json'))))
    res = {'study1': summarize(s1), 'study2': summarize(s2),
           'area_baseline': area_baseline(s1, s2), 'recalibration': recalibration(s1, s2)}
    json.dump(res, open(a.out, 'w'), indent=1)
    for st in ['study1', 'study2']:
        print(f"\n== {st}: {res[st]['n_pairs']} pairs, constant 10 g MAE {res[st]['constant_10g']['mae']}")
        for m in MODELS:
            r = res[st]['models'][m]
            print(f"  {NAMES[m]:17s} MAE {r['mae']:6.2f}  cov {r['coverage']:5.1f}%  bias {r['bias']:+6.2f}  "
                  f"CV {res[st]['cv_effect'][m]['est']:+.2f}  view {res[st]['view_effect'][m]['est']:+.2f}")
        print('  primary CV effect (GPT+MiniMax):', res[st]['cv_effect']['primary_gpt_minimax'])
    print('\narea baseline MAE: study1', res['area_baseline']['study1']['mae'], ' study2 (5-fold)', res['area_baseline']['study2_cv']['mae'])
    print('full results written to', a.out)


if __name__ == '__main__':
    main()
