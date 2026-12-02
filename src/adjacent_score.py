"""Architecture-only NSC with adjacent and global penalties."""
import math
from numbers import Real

from nsc import layer_capacities, original_nsc


SELECTED_LAMBDA = 0.1


def _coefficient(value):
    """Validate and return a finite nonnegative penalty coefficient."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('lambda must be a finite nonnegative real number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('lambda must be a finite nonnegative real number')
    return value


def capacity_statistics(values):
    """Return total/mean capacity, adjacent mismatch and population CV-squared.
    
    values must be a nonempty sequence of finite nonnegative capacities.
    The returned total and mean retain capacity units; both imbalance terms
    are dimensionless. A single layer has zero adjacent mismatch, and an
    all-zero sequence has zero imbalance. Invalid or overflowing totals raise
    ValueError. Common maximum scaling prevents avoidable numerical overflow.
    """
    values = list(values)
    if not values:
        raise ValueError('At least one layer is required')
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in values):
        raise ValueError('Capacities must be finite nonnegative real numbers')
    values = [float(v) for v in values]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Capacities must be finite nonnegative real numbers')
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError('Total capacity is not representable as a finite float') from exc
    if not math.isfinite(total):
        raise ValueError('Total capacity must be finite')
    length = len(values)
    maximum = max(values)
    if maximum == 0:
        return dict(total=0.0, mean=0.0, adjacent=0.0, global_cv2=0.0)
    # A common scale cancels in both dimensionless imbalance terms.
    scaled = [v / maximum for v in values]
    mean = math.fsum(scaled) / length
    adjacent = (math.fsum(((b - a) / mean) ** 2
                         for a, b in zip(scaled, scaled[1:])) / (length - 1)
                if length > 1 else 0.0)
    global_cv2 = math.fsum(((v - mean) / mean) ** 2 for v in scaled) / length
    return dict(total=total, mean=total / length,
                adjacent=adjacent, global_cv2=global_cv2)


def penalized_capacity(values, coefficient, mechanism='adjacent'):
    """Apply an adjacent or global penalty to a capacity sequence.
    
    coefficient is finite and nonnegative; mechanism selects adjacent
    mismatch or population CV-squared. Returns total/(1+coefficient*D).
    Zero coefficient or zero mismatch preserves the unpenalized total.
    """
    coefficient = _coefficient(coefficient)
    if mechanism not in ('adjacent', 'global_cv2'):
        raise ValueError('Unknown imbalance mechanism')
    stats = capacity_statistics(values)
    total, mismatch = stats['total'], stats[mechanism]
    if coefficient == 0 or mismatch == 0 or total == 0:
        return total
    denominator = 1 + coefficient * mismatch
    if math.isfinite(denominator):
        return total / denominator

    return (total / coefficient) / (mismatch + 1 / coefficient)


def adjacent_score(config, coefficient):
    """Compute architecture-only NSC with the adjacent mismatch penalty."""
    coefficient = _coefficient(coefficient)
    if coefficient == 0:
        return original_nsc(config)
    return penalized_capacity(layer_capacities(config), coefficient, 'adjacent')


def global_score(config, coefficient):
    """Compute architecture-only NSC with the global CV-squared penalty."""
    coefficient = _coefficient(coefficient)
    if coefficient == 0:
        return original_nsc(config)
    return penalized_capacity(layer_capacities(config), coefficient, 'global_cv2')


def score(config):
    """Return the official student score at the fixed development coefficient."""
    return adjacent_score(config, SELECTED_LAMBDA)


def ablation(config):
    """Use global CV-squared at the same lambda."""
    return global_score(config, SELECTED_LAMBDA)
