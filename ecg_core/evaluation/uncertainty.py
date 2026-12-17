"""Research-only calibration and selective review. Never authorizes diagnosis."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def _probabilities(p):
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid probability matrix")
    return p


def temperature_scale(p, temperature, active=None):
    p = _probabilities(p)
    active = np.ones(p.shape[1], dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if (active.shape != (p.shape[1],) or active.sum() < 2
            or np.any(p[:, ~active] != 0) or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid active classes or temperature")
    # Restrict mass to trained classes. A monotone transformation cannot relabel an argmax.
    z = np.log(np.maximum(p[:, active], 1e-12)) / temperature
    q = np.zeros_like(p)
    q[:, active] = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    return q


def _targets(p, y):
    y = np.asarray(y)
    if y.shape != (len(p),) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= p.shape[1])):
        raise ValueError("Invalid calibration targets")
    return y


def calibration_report(p, y, bins=10, decisions=None):
    p = _probabilities(p)
    y = _targets(p, y)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("Invalid calibration bins")
    support = np.bincount(y, minlength=p.shape[1]).tolist()
    if not len(p):
        return dict(n=0, support=support, nll=None, brier=None, ece=None, accuracy=None, bins=[])
    predicted = p.argmax(1) if decisions is None else _targets(p, decisions)
    confidence = p[np.arange(len(p)), predicted]
    correct = predicted == y
    groups = np.minimum((confidence * bins).astype(int), bins - 1)
    reliability = []
    ece = 0.
    for i in range(bins):
        mask = groups == i
        n = int(mask.sum())
        acc = float(correct[mask].mean()) if n else None
        conf = float(confidence[mask].mean()) if n else None
        if n:
            ece += n / len(p) * abs(acc - conf)
        reliability.append(dict(lower=i/bins, upper=(i+1)/bins, n=n, accuracy=acc, mean_confidence=conf))
    onehot = np.eye(p.shape[1])[y]
    return dict(n=len(p), support=support, nll=float(-np.log(np.maximum(p[np.arange(len(p)), y], 1e-12)).mean()),
                brier=float(np.square(p-onehot).sum(axis=1).mean()), ece=ece,
                accuracy=float(correct.mean()), bins=reliability)


def fit_temperature(p, y, bounds, active=None):
    p = _probabilities(p)
    y = _targets(p, y)
    active = np.ones(p.shape[1], dtype=bool) if active is None else np.asarray(active, dtype=bool)
    lo, hi = bounds
    if not 0 < lo <= 1 <= hi or lo == hi:
        raise ValueError("Temperature bounds must straddle one")
    if active.shape != (p.shape[1],) or not active[y].all() or len(set(y)) < 2:
        raise ValueError("Insufficient supported validation labels")
    objective = lambda t: calibration_report(temperature_scale(p, np.exp(t), active), y)["nll"]
    result = minimize_scalar(objective, bounds=(np.log(lo), np.log(hi)), method="bounded",
                             options={"xatol": 1e-8})
    if not result.success:
        raise ValueError("Temperature fitting failed")
    # Include both boundaries and the identity to ensure no worse validation NLL.
    return float(min((lo, 1., hi, np.exp(result.x)), key=lambda t: (objective(np.log(t)), abs(np.log(t)))))


def review_reasons(row, threshold, require_agreement):
    reasons = []
    if not row["in_scope"]:
        reasons.append("source_mask")
    if not row["available"]:
        reasons.append("prediction_unavailable")
    if threshold is None:
        reasons.append("no_validation_operating_point")
    elif row["confidence"] is None or row["confidence"] < threshold:
        reasons.append("below_score_threshold")
    if require_agreement and not row["agreement"]:
        reasons.append("missing_or_disagreeing_alternate")
    return reasons


def risk(rows, threshold, require_agreement):
    # Unknown/masked references are excluded separately, never counted as negatives.
    scope = [r for r in rows if r["in_scope"]]
    accepted = [r for r in scope if not review_reasons(r, threshold, require_agreement)]
    errors = sum(not r["correct"] for r in accepted)
    n = len(scope)
    return dict(observations=n, masked_observations=len(rows)-n,
                unavailable=sum(not r["available"] for r in scope),
                agreement_count=sum(bool(r["agreement"]) for r in scope),
                accepted=len(accepted), accepted_errors=errors, review_needed=n-len(accepted),
                coverage=len(accepted)/n if n else None,
                selective_error=errors/len(accepted) if accepted else None,
                accepted_correct=len(accepted)-errors,
                correct_referred=sum(bool(r["correct"]) for r in scope)-len(accepted)+errors)


def select_threshold(validation, config, require_agreement):
    curve = [{"threshold": t, **risk(validation, t, require_agreement)} for t in config["thresholds"]]
    eligible = [r for r in curve if r["accepted"] >= config["min_accepted"]
                and r["coverage"] >= config["min_coverage"]
                and r["selective_error"] <= config["max_selective_error"]]
    choice = max(eligible, key=lambda r: (r["coverage"], -r["threshold"])) if eligible else None
    return (choice["threshold"] if choice else None), curve


def member_review(members, decisions, onset_censored, offset_censored):
    missing = sum(k not in decisions for k in members)
    referred = sum(k in decisions and not decisions[k] for k in members)
    reasons = []
    if not members or missing:
        reasons.append("missing_member_evidence")
    if referred:
        reasons.append("member_referred")
    if onset_censored or offset_censored:
        reasons.append("censored_boundary")
    return dict(member_count=len(members), missing_members=missing, referred_members=referred,
                review_reasons=reasons, requires_review=True, auto_confirm_allowed=False)


def tile_review(tiles, methods, onset_censored, offset_censored):
    missing = disagreement = 0
    for tile in tiles:
        scores = [tile["afib_probability"].get(m) for m in methods]
        if any(p is None for p in scores):
            missing += 1
            continue
        if any(not np.isfinite(p) or not 0 <= p <= 1 for p in scores):
            raise ValueError("Invalid tile score")
        disagreement += len({p >= .5 for p in scores}) > 1
    reasons = []
    if not tiles or missing:
        reasons.append("missing_tile_score")
    if disagreement:
        reasons.append("raw_tile_model_disagreement")
    if onset_censored or offset_censored:
        reasons.append("censored_boundary")
    return dict(tile_count=len(tiles), missing_tiles=missing, disagreement_tiles=disagreement,
                review_reasons=reasons, requires_review=True, auto_confirm_allowed=False)
