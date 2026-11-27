"""Deterministic foundation-model size search and legacy fallback decisions."""

VERSION = "sdm_ordered_v4"
LEGACY_VERSIONS = ("sdm_ordered_v1", "sdm_ordered_v2", "sdm_ordered_v3")
SUPPORTED_VERSIONS = (*LEGACY_VERSIONS, VERSION)
FAMILIES = ("Kumo", "TabICLv2")
SIZES = ("large", "medium", "small")


def configurations(algorithm, overrides):
    """One estimator setting per checkpoint; explicit overrides remain fixed."""
    sizes = (overrides["size"],) if "size" in overrides else SIZES
    if algorithm != "Kumo":
        sizes = (None,)
    if algorithm == "Kumo" and overrides.get("num_estimators", 16) > 16:
        raise ValueError("Kumo num_estimators must not exceed 16 for new AutoML searches")
    return [dict(num_estimators=overrides.get("num_estimators", 16 if size == "large" else 8),
                 precision=overrides.get("precision", "fp16"),
                 **({"size": size} if size is not None else {}))
            for size in sizes]


def fallback_skip(params, all_params):
    """Legacy queues require resource rejection of *all* larger candidates.

    Derive the decision from saved candidate records, so resume does not reset
    size selection or mistake a budget/error outcome for a memory failure.
    V4 evaluates every size independently, even when Large succeeds.
    """
    if (params.get("sdm_search") not in LEGACY_VERSIONS
            or params["learner"]["model_type"] != "Kumo"
            or "size" in params.get("custom_params", {})):
        return None
    size = params["learner"]["size"]
    higher = SIZES[:SIZES.index(size)]
    records = [p for group in all_params.values() for p in group
               if p.get("sdm_search") in SUPPORTED_VERSIONS
               and p.get("data_type", "original") == "original"
               and p.get("learner", {}).get("model_type") == "Kumo"
               and p["learner"].get("size") in higher]
    if any(p.get("status") == "trained" for p in records):
        return "larger_size_fits"
    for larger in higher:
        trials = [p for p in records if p["learner"]["size"] == larger]
        if not trials or any(not p.get("resource_skip") for p in trials):
            return "larger_size_not_ruled_out_by_resources"
    return None
