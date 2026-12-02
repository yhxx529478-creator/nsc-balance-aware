"""Frozen architecture-only primary score and prespecified controls."""
import math
import core as C


def score(config):
    """Return the unchanged excess-adjacency score at lambda=0.5."""
    return C.EX.excess_score(config,0.5)


def ablation(config):
    """Remove the random-order reference at the same lambda=0.5."""
    return C.EX.adjacent_score(config,0.5)


def all_scores(config,reported_parameters,protocol):
    """Score a specification using only fixed development-derived constants."""
    capacities = C.layer_capacities(config)
    stats = C.EX.excess_statistics(capacities)
    fixed = protocol["coefficients"]
    matched = protocol["development_calibrated"]
    sparse = max(0.0,stats["global_cv2"]-matched["sparse_global"]["threshold"])
    values = dict(
        original_nsc=C.original_nsc(config),
        position_example=C.position_example(config),
        reported_parameters=reported_parameters,
        reference_flops=C.resource_estimate(config)["reference_flops_per_token"],
        adjacent_fixed=C.EX.adjacent_score(config,fixed["adjacent"]),
        excess_fixed=score(config),
        global_fixed=C.EX.global_score(config,fixed["global_cv2"]),
        uncentered_at_primary=ablation(config),
        global_at_primary=C.EX.global_score(config,fixed["primary_excess"]),
        adjacent_matched=C.EX.adjacent_score(config,matched["adjacent"]["coefficient"]),
        global_cv2_matched=C.EX.global_score(config,matched["global_cv2"]["coefficient"]),
        sparse_global_matched=stats["total"]/(1+matched["sparse_global"]["coefficient"]*sparse))
    assert list(values)==protocol["methods"]
    return {name:C.EV.canonical(value) for name,value in values.items()}

