"""Preserved development calibration, controls and selection helpers."""
from collections import Counter
import itertools
import statistics
import core as C
MECHANISMS=("adjacent","global_cv2","excess","sparse_global")

def fit_methods(panel, train, grid_scores):
    """Fit the predefined development controls on training indices only.
    
    panel supplies architecture features and development quality; grid_scores
    contains the existing six-coefficient grids. Returns score vectors, fitted
    coefficients/thresholds and the sparse-global threshold. Mean-discount
    calibration uses training architecture statistics without quality labels.
    """
    quality = [r["quality"] for r in panel]
    methods = {
        "original_nsc": [C.EV.canonical(r["original"]) for r in panel],
        "position_example": [C.EV.canonical(r["positional"]) for r in panel],
        "reported_parameters": [r["parameters"] for r in panel],
        "reference_flops": [r["flops"] for r in panel],
        "adjacent_fixed": grid_scores["adjacent"][0.1],
        "excess_fixed": grid_scores["excess"][0.5],
        "global_fixed": grid_scores["global_cv2"][1],
    }
    fits = []
    for mechanism in ("adjacent", "global_cv2", "excess"):
        coefficient = C.choose_coefficient(grid_scores[mechanism], quality, train)
        name = mechanism + "_tuned"
        methods[name] = grid_scores[mechanism][coefficient]
        fits.append(dict(method=name, mechanism=mechanism, coefficient=coefficient,
                         threshold=0.0, target=None, fitting="train_spearman"))
    # Fit thresholds and discount targets on train; apply them unchanged to test.
    threshold = C.sparse_threshold([panel[i]["global_cv2"] for i in train],
                                   [panel[i]["excess"] for i in train])
    target = C.mean_discount([panel[i]["excess"] for i in train], 0.5)
    for mechanism in MECHANISMS:
        values = C.penalties(panel, mechanism, threshold)
        coefficient = 0.5 if mechanism == "excess" else C.calibrate([values[i] for i in train], target)
        name = mechanism + "_matched"
        methods[name] = C.score_values(panel, values, coefficient)
        fits.append(dict(method=name, mechanism=mechanism, coefficient=coefficient,
                         threshold=threshold if mechanism == "sparse_global" else 0.0,
                         target=target, fitting="train_capacity_statistics"))
    return methods, fits, threshold

def calibration_rows(panel, train, test, fits, scope):
    """Record achieved strength and sparsity on calibration and evaluation subsets."""
    rows = []
    for fit in fits:
        values = C.penalties(panel, fit["mechanism"], fit["threshold"])
        if fit["target"] is not None:
            assert abs(C.mean_discount([values[i] for i in train], fit["coefficient"]) - fit["target"]) <= 1e-12
        rows.append(dict(scope=scope, **fit,
                         train_mean_discount=C.mean_discount([values[i] for i in train], fit["coefficient"]),
                         test_mean_discount=C.mean_discount([values[i] for i in test], fit["coefficient"]),
                         train_positive=sum(values[i] > 0 for i in train),
                         train_excess_positive=sum(panel[i]["excess"] > 0 for i in train),
                         train_n=len(train), test_positive=sum(values[i] > 0 for i in test), test_n=len(test)))
    return rows

def budget_rows(panel, methods, indices, scope, protocol):
    """Evaluate all methods on identical total-parameter pools and random seeds.
    
    indices chooses either the full development set or a held-out subset.
    Returns metric rows and selected-set frequency traces. Insufficient
    pools yield explicit status rows with null metrics, rather than changing
    the budget or allowing repeated architecture selections.
    """
    rows, traces = [], []
    ppl = [r["ppl"] for r in panel]
    for budget, k in itertools.product(protocol["budgets"], protocol["k"]):
        pool = [i for i in indices if panel[i]["parameters"] <= budget]
        base = dict(scope=scope, parameter_cap=budget, k=k, eligible=len(pool),
                    oracle_ppl=min((ppl[i] for i in pool), default=None))
        # Shared pools and seeds keep selection comparisons paired.
        seed = 202627 + budget + k
        if len(pool) < k:
            for name in list(methods) + ["random"]:
                rows.append(dict(**base, method=name, status="insufficient_feasible",
                                 mean_best_ppl=None, mean_regret=None, sd_best_ppl=None, trials=0,
                                 regret_improvement_vs_nsc=None, selection_change_fraction=None))
            continue
        baseline, base_sets = C.selection_trials(pool, methods["original_nsc"], k, ppl, seed, protocol["trials"])
        for name in list(methods) + ["random"]:
            values = None if name == "random" else methods[name]
            result, sets = C.selection_trials(pool, values, k, ppl, seed, protocol["trials"])
            if scope == "full":
                assert result == C.EV.select_trials(pool, values, k, ppl, seed)
            rows.append(dict(**base, method=name, status="evaluated", **result,
                             regret_improvement_vs_nsc=baseline["mean_regret"] - result["mean_regret"],
                             selection_change_fraction=statistics.mean(a != b for a, b in zip(base_sets, sets))))
            for chosen, count in sorted(Counter(sets).items()):
                traces.append(dict(scope=scope, parameter_cap=budget, k=k, method=name, seed=seed,
                                   chosen_ids=C.json.dumps([panel[i]["id"] for i in chosen]),
                                   repetitions=count, best_ppl=min(ppl[i] for i in chosen),
                                   regret=min(ppl[i] for i in chosen) - base["oracle_ppl"]))
    return rows, traces

def summarize_splits(rows):
    """Report paired test deltas as overlapping-development stability summaries."""
    results = {}
    names = sorted({r["method"] for r in rows})
    baselines = {r["split"]:r for r in rows if r["method"] == "original_nsc"}
    for name in names:
        group = [r for r in rows if r["method"] == name]
        result = {}
        for metric in ("spearman_rho", "tau_b", "controlled_tau_b"):
            valid = [(r[metric], baselines[r["split"]][metric]) for r in group
                     if r[metric] is not None and baselines[r["split"]][metric] is not None]
            deltas = [a-b for a,b in valid]
            result[metric] = dict(values=C.describe([a for a,b in valid]),
                                 paired_delta=C.describe(deltas),
                                 improved=sum(d>1e-12 for d in deltas),
                                 unchanged=sum(abs(d)<=1e-12 for d in deltas),
                                 worsened=sum(d< -1e-12 for d in deltas))
        result["net_corrections"] = C.describe([r["net_corrections"] for r in group])
        result["changed_pairs"] = C.describe([r["changed_pairs"] for r in group])
        result["controlled_net_corrections"] = C.describe([r["controlled_net_corrections"] for r in group])
        results[name] = result
    return results

def coverage_rows(panel, assignments, methods):
    """Audit inclusion of all development pairs, including previously changed pairs."""
    all_pairs = C.all_pairs(list(range(len(panel))))
    counts = Counter(p for _, test in assignments for p in C.all_pairs(test))
    baseline, excess = methods["original_nsc"], methods["excess_fixed"]
    quality = [r["quality"] for r in panel]
    rows = []
    for pair in all_pairs:
        i,j = pair
        effect = C.transitions(baseline, excess, quality, [pair])
        rows.append(dict(id_a=panel[i]["id"], id_b=panel[j]["id"],
                         test_inclusions=counts[pair], size_controlled=bool(C.controlled(panel,[pair])),
                         excess_changed=effect["changed_pairs"], excess_corrected=effect["corrected"],
                         excess_damaged=effect["damaged"]))
    changed = [r for r in rows if r["excess_changed"]]
    assert len(changed) == 5
    return rows, dict(total_pairs=len(rows), covered_pairs=sum(r["test_inclusions"]>0 for r in rows),
                      inclusions=C.describe([r["test_inclusions"] for r in rows]),
                      previously_changed_pairs=changed,
                      covered_changed_pairs=sum(r["test_inclusions"]>0 for r in changed))

def budget_summary(rows):
    """Summarize each method on the same repeated held-out budget pools."""
    summary = []
    for name, budget, k in sorted({(r["method"],r["parameter_cap"],r["k"]) for r in rows}):
        group = [r for r in rows if (r["method"],r["parameter_cap"],r["k"]) == (name,budget,k)]
        valid = [r for r in group if r["status"] == "evaluated"]
        changes = [r["regret_improvement_vs_nsc"] for r in valid]
        summary.append(dict(method=name, parameter_cap=budget, k=k,
                            evaluated_splits=len(valid), skipped_splits=len(group)-len(valid),
                            mean_regret=statistics.mean(r["mean_regret"] for r in valid) if valid else None,
                            mean_regret_improvement_vs_nsc=statistics.mean(changes) if valid else None,
                            better=sum(d>1e-12 for d in changes), tied=sum(abs(d)<=1e-12 for d in changes),
                            worse=sum(d< -1e-12 for d in changes),
                            mean_selection_change_fraction=statistics.mean(r["selection_change_fraction"] for r in valid) if valid else None))
    return summary

def matched_comparisons(rows):
    """Compare excess and every other method on the identical held-out split."""
    by_key = {(r["split"],r["method"]):r for r in rows}
    result = []
    for name in sorted({r["method"] for r in rows} - {"excess_matched"}):
        for metric in ("spearman_rho","tau_b","controlled_tau_b"):
            deltas = [by_key[s,"excess_matched"][metric] - by_key[s,name][metric]
                      for s in sorted({r["split"] for r in rows})
                      if by_key[s,"excess_matched"][metric] is not None and by_key[s,name][metric] is not None]
            result.append(dict(method_a="excess_matched",method_b=name,metric=metric,
                               **C.describe(deltas),better=sum(d>1e-12 for d in deltas),
                               tied=sum(abs(d)<=1e-12 for d in deltas),
                               worse=sum(d< -1e-12 for d in deltas)))
    return result

def budget_comparisons(rows):
    """Compare excess and every selection baseline within each same test pool."""
    lookup = {(r["scope"],r["parameter_cap"],r["k"],r["method"]):r for r in rows}
    result = []
    for budget,k in sorted({(r["parameter_cap"],r["k"]) for r in rows}):
        for name in sorted({r["method"] for r in rows} - {"excess_fixed"}):
            deltas = []
            for scope in sorted({r["scope"] for r in rows}):
                a,b = lookup[scope,budget,k,"excess_fixed"],lookup[scope,budget,k,name]
                if a["status"] == b["status"] == "evaluated":
                    deltas.append(b["mean_regret"] - a["mean_regret"])
            result.append(dict(method_a="excess_fixed",method_b=name,parameter_cap=budget,k=k,
                               **C.describe(deltas),better=sum(d>1e-12 for d in deltas),
                               tied=sum(abs(d)<=1e-12 for d in deltas),
                               worse=sum(d< -1e-12 for d in deltas)))
    return result
