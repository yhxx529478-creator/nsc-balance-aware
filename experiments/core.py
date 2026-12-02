"""Development-only scoring, calibration and evaluator-compatible diagnostics."""
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SUBMISSION = HERE.parent
STARTER = SUBMISSION / "course_starter"


def deny_final_labels(event, args):
    """Reject final-label opens before the operating system reads the file."""
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if os.fsdecode(args[0]).replace("\\", "/").rsplit("/", 1)[-1].lower() == "final_labels.json":
            raise PermissionError("Final labels are sealed during development")


sys.addaudithook(deny_final_labels)
sys.path.insert(0, str(STARTER))
from nsc import layer_capacities, original_nsc, position_example, resource_estimate


def module(name, path):
    """Import an explicit local file without invoking its command-line entry point."""
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


EV = module("completion_course_evaluator", STARTER / "evaluate.py")
EX = module("completion_excess_score", SUBMISSION / "src/excess_score.py")


def read_json(path):
    """Read a permitted UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """Write finite JSON with a stable field order."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    """Write nonempty dictionaries as a UTF-8 table."""
    rows = list(rows)
    if not rows:
        raise ValueError("Refuse an empty result export")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    """Hash only the explicitly supplied permitted file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_panel():
    """Load the prescribed 100 development records and architecture-only features.
    
    Reads specifications, archived total parameters, split IDs and only
    development_labels.json. Returns aligned dictionaries with ID, width,
    parameters, perplexity, quality=-perplexity and fixed score features.
    It neither reads saved final outcomes nor fits a model.
    """
    configs = read_json(STARTER / "data/architectures.json")
    resources = read_json(STARTER / "data/resources.json")
    splits = read_json(STARTER / "data/splits.json")
    labels = read_json(STARTER / "data/development_labels.json")
    keys = splits["development"]
    assert len(keys) == len(labels) == 100
    assert set(keys) == set(labels) and not set(keys) & set(splits["final"])
    panel = []
    for key in keys:
        config = configs[key]
        capacities = layer_capacities(config)
        stats = EX.excess_statistics(capacities)
        total = original_nsc(config)
        assert total == stats["total"]
        ppl = labels[key]["valid_ppl"]
        assert math.isfinite(ppl) and ppl > 0
        panel.append(dict(id=key, width=config["d_model"], parameters=resources[key]["total"],
                          ppl=ppl, quality=-ppl, original=total,
                          positional=position_example(config),
                          flops=resource_estimate(config)["reference_flops_per_token"],
                          adjacent=stats["adjacent"], global_cv2=stats["global_cv2"],
                          excess=stats["excess"]))
    assert len({r["ppl"] for r in panel}) == 100
    return panel


def sparse_threshold(global_values, excess_values):
    """Fit a global-only clipping threshold using training capacity statistics."""
    if len(global_values) != len(excess_values) or not global_values:
        raise ValueError("Nonempty aligned training statistics required")
    count = sum(value > 0 for value in excess_values)
    ordered = sorted(global_values)
    if count == 0:
        return max(ordered)
    if count == len(ordered):
        return 0.0
    lower, upper = ordered[-count - 1], ordered[-count]
    return lower + (upper - lower) / 2


def discount(value, coefficient):
    """Compute a bounded fractional score reduction, including product overflow."""
    if not math.isfinite(value) or value < 0 or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Finite nonnegative inputs required")
    product = value * coefficient
    return product / (1 + product) if math.isfinite(product) else 1.0


def mean_discount(values, coefficient):
    """Average architecture-wise reductions without using labels."""
    if not values:
        raise ValueError("At least one training architecture required")
    return statistics.mean(discount(v, coefficient) for v in values)


def calibrate(values, target, tolerance=1e-12):
    """Match a target mean fractional score discount by monotone bisection.
    
    values contains training architecture penalties only. target must be
    nonnegative and strictly below the fraction of positive penalties.
    Returns a nonnegative coefficient within the requested absolute mean
    tolerance; raises ValueError for unattainable targets. No labels enter.
    """
    values = list(values)
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Finite nonnegative training statistics required")
    if not math.isfinite(target) or target < 0:
        raise ValueError("Finite nonnegative target required")
    if target == 0:
        return 0.0
    if target >= sum(v > 0 for v in values) / len(values):
        raise ValueError("Target is unattainable at finite coefficient")
    low, high = 0.0, 1.0
    while mean_discount(values, high) < target:
        high *= 2
        if not math.isfinite(high):
            raise ValueError("Required coefficient is not representable")
    for _ in range(160):
        middle = low + (high - low) / 2
        actual = mean_discount(values, middle)
        if abs(actual - target) <= tolerance:
            return middle
        if actual < target:
            low = middle
        else:
            high = middle
    raise ArithmeticError("Mean discount calibration did not converge")


def penalties(panel, mechanism, threshold=0.0):
    """Apply a training-fitted mechanism to any architecture panel."""
    if mechanism == "sparse_global":
        return [max(0.0, r["global_cv2"] - threshold) for r in panel]
    if mechanism not in ("adjacent", "global_cv2", "excess"):
        raise ValueError("Unknown mechanism")
    return [r[mechanism] for r in panel]


def score_values(panel, values, coefficient):
    """Apply a finite coefficient and the official 12-digit canonicalization."""
    if len(panel) != len(values):
        raise ValueError("Scores and architectures must align")
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Finite nonnegative coefficient required")
    result = []
    for row, value in zip(panel, values):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Finite nonnegative penalty required")
        product = coefficient * value
        score = row["original"] / (1 + product) if math.isfinite(product) else (
            (row["original"] / coefficient) / (value + 1 / coefficient))
        result.append(EV.canonical(score))
    return result


def all_pairs(indices):
    """Enumerate unordered architecture pairs with a stable orientation."""
    return [(i, j) for p, i in enumerate(indices) for j in indices[:p]]


def controlled(panel, pairs):
    """Use the course's equal-width and min/max parameter ratio rule."""
    return [(i, j) for i, j in pairs if panel[i]["width"] == panel[j]["width"]
            and min(panel[i]["parameters"], panel[j]["parameters"]) /
            max(panel[i]["parameters"], panel[j]["parameters"]) >= 0.90]


def transitions(old, new, quality, pairs):
    """Keep order flips, corrections, harmful flips and score ties distinct."""
    corrected = damaged = changed = quality_tied = 0
    counts = {a + "_to_" + b: 0 for a in ("correct", "wrong", "tied")
              for b in ("correct", "wrong", "tied")}
    for i, j in pairs:
        truth = (quality[i] > quality[j]) - (quality[i] < quality[j])
        a = (old[i] > old[j]) - (old[i] < old[j])
        b = (new[i] > new[j]) - (new[i] < new[j])
        changed += a != b
        if truth == 0:
            quality_tied += 1
            continue
        before = "tied" if a == 0 else "correct" if a == truth else "wrong"
        after = "tied" if b == 0 else "correct" if b == truth else "wrong"
        counts[before + "_to_" + after] += 1
        corrected += before == "wrong" and after == "correct"
        damaged += before == "correct" and after == "wrong"
    return dict(changed_pairs=changed, corrected=corrected, damaged=damaged,
                net_corrections=corrected - damaged, quality_tied_pairs=quality_tied, **counts)


def ranking(panel, values, indices):
    """Evaluate scores on an explicit subset using the course conventions.
    
    values aligns with the full panel; indices selects evaluated records.
    Returns Spearman, tau-b, score ties, pairwise transitions and the same
    statistics on equal-width pairs with min/max total parameters>=0.90.
    Subset pairs overlap and are not independent statistical observations.
    """
    pairs = all_pairs(indices)
    matched = controlled(panel, pairs)
    quality = [r["quality"] for r in panel]
    baseline = [EV.canonical(r["original"]) for r in panel]
    whole = EV.pair_summary(values, quality, pairs)
    small = EV.pair_summary(values, quality, matched)
    effect = transitions(baseline, values, quality, pairs)
    restricted = transitions(baseline, values, quality, matched)
    # Canonical scores are ranked against negative perplexity; larger is better.
    return dict(n=len(indices), pairs=len(pairs), matched_pairs=len(matched),
                spearman_rho=EV.correlation(EV.ranks([values[i] for i in indices]),
                                             EV.ranks([quality[i] for i in indices])),
                tau_b=whole["tau_b"], controlled_tau_b=small["tau_b"],
                score_ties=whole["score_only_ties"] + whole["both_ties"],
                controlled_score_ties=small["score_only_ties"] + small["both_ties"],
                **effect, controlled_corrected=restricted["corrected"],
                controlled_damaged=restricted["damaged"],
                controlled_net_corrections=restricted["net_corrections"])


def split_indices(panel, seed, fraction):
    """Create a width-stratified split without accessing quality fields."""
    rng = random.Random(seed)
    test = []
    for width in sorted({r["width"] for r in panel}):
        group = [i for i, r in enumerate(panel) if r["width"] == width]
        if len(group) < 2:
            raise ValueError("Each width needs train and test architectures")
        rng.shuffle(group)
        count = max(1, min(len(group) - 1, math.floor(fraction * len(group) + 0.5)))
        test.extend(group[:count])
    test = sorted(test)
    return [i for i in range(len(panel)) if i not in set(test)], test


def choose_coefficient(score_grid, quality, train):
    """Choose maximum training Spearman, breaking exact ties toward smaller lambda.
    
    score_grid maps each fixed coefficient to full-panel canonical scores.
    Only quality entries indexed by train participate in selection. Returns
    one grid coefficient without examining held-out ranks or labels.
    """
    ranked_quality = EV.ranks([quality[i] for i in train])
    rows = [(EV.correlation(EV.ranks([values[i] for i in train]), ranked_quality), coefficient)
            for coefficient, values in score_grid.items()]
    # Held-out quality never enters this comparison.
    return max(rows, key=lambda r: (-math.inf if r[0] is None else r[0], -r[1]))[1]


def selection_trials(pool, values, k, ppl, seed, repeats):
    """Return best-selected PPL statistics and chosen sets for a fixed feasible pool.
    
    values=None samples uniformly without replacement. Otherwise only score
    ties are randomized. The seed and repeat count control the same draws
    for every method. Variability measures selection, not training noise.
    Raises ValueError when the pool contains fewer than k distinct designs.
    """
    if len(pool) < k or k < 1:
        raise ValueError("Insufficient distinct feasible architectures")
    rng = random.Random(seed)
    chosen_sets, best = [], []
    for _ in range(repeats):
        if values is None:
            chosen = rng.sample(pool, k)
        else:
            chosen = list(pool)
            rng.shuffle(chosen)
            chosen.sort(key=lambda i: values[i], reverse=True)
            chosen = chosen[:k]
        chosen_sets.append(tuple(sorted(chosen)))
        best.append(min(ppl[i] for i in chosen))
    mean = statistics.mean(best)
    return dict(mean_best_ppl=mean, mean_regret=mean - min(ppl[i] for i in pool),
                sd_best_ppl=statistics.pstdev(best), trials=repeats), chosen_sets


def describe(values):
    """Summarize descriptive split variability without independence-based intervals."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return dict(count=0, mean=None, median=None, minimum=None, maximum=None)
    return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))


