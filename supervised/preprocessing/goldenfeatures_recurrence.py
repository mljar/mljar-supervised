"""Shared, label-informed five-fold Golden Features discovery for Compete."""
import itertools
import math
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

VERSION = 'five_fold_unanimous_v1'
TFM_FAMILIES = ('Kumo', 'TabICLv2')


def formulas_for(columns, seed, max_pairs=250000):
    columns = sorted(columns)
    count = math.comb(len(columns), 2)
    indices = None if count <= max_pairs else set(
        np.random.default_rng(seed).choice(count, max_pairs, replace=False).tolist())
    for index, (a, b) in enumerate(itertools.combinations(columns, 2)):
        if indices is not None and index not in indices:
            continue
        for operation in ('sum', 'diff', 'multiply', 'ratio'):
            yield operation, a, b
        yield 'ratio', b, a


def values(frame, formula):
    operation, a, b = formula
    x, y = frame[a].to_numpy(dtype=float), frame[b].to_numpy(dtype=float)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        if operation == 'sum': result = x + y
        elif operation == 'diff': result = x - y
        elif operation == 'multiply': result = x * y
        elif operation == 'ratio': result = np.divide(x, y, out=np.zeros_like(x), where=y != 0)
        else: raise ValueError(f'Unknown Golden Feature operation: {operation}')
    return result.reshape(-1, 1)


def score_formula(formula, train, valid, yt, yv, classification, seed, wt=None, wv=None):
    xt, xv = values(train, formula), values(valid, formula)
    if not np.isfinite(xt).all() or not np.isfinite(xv).all() or np.unique(xt).size < 2:
        return None
    cls = DecisionTreeClassifier if classification else DecisionTreeRegressor
    model = cls(max_depth=3, random_state=seed).fit(xt, yt, sample_weight=wt)
    score = (log_loss(yv, model.predict_proba(xv), labels=model.classes_, sample_weight=wv)
             if classification else mean_squared_error(yv, model.predict(xv), sample_weight=wv))
    return (float(score), *formula) if np.isfinite(score) else None


def unanimous(shortlists):
    if len(shortlists) != 5:
        return []
    common = set(tuple(row[1:]) for row in shortlists[0])
    for shortlist in shortlists[1:]:
        common &= {tuple(row[1:]) for row in shortlist}
    ranks = {formula: [] for formula in common}
    for shortlist in shortlists:
        for rank, row in enumerate(shortlist, 1):
            key = tuple(row[1:])
            if key in ranks:
                ranks[key].append(rank)
    return [dict(operation=f[0], feature1=f[1], feature2=f[2],
                 column='_'.join((f[1], f[0], f[2])), occurrences=5,
                 mean_rank=float(np.mean(ranks[f])))
            for f in sorted(common, key=lambda f:(np.mean(ranks[f]), f))]


def discover(X, y, classification, *, seed=1906, n_jobs=1, top_k=None,
             seconds=float('inf'), sample_weight=None):
    """Use all fitting rows; abandon incomplete discovery rather than relax 5/5."""
    started = time.monotonic()
    numeric = X.select_dtypes(include='number').astype(float).replace([np.inf, -np.inf], np.nan)
    top_k = top_k if top_k is not None else min(100, max(10, int(.1 * len(numeric.columns))))
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError('Golden Features count must be a positive integer')
    result = dict(version=VERSION, numeric_columns=list(numeric.columns), shortlist_size=top_k,
                  discovery_folds=5, required_occurrences=5, formulas=[], folds=[], completed=False,
                  candidate_formulas=5*min(250000, math.comb(len(numeric.columns), 2)),
                  proxy_metric='log_loss' if classification else 'mse')
    reason = None
    if len(numeric.columns) < 2:
        reason = 'fewer_than_two_numeric_columns'
    elif len(X) < 5:
        reason = 'fewer_than_five_rows'
    if classification:
        y = LabelEncoder().fit_transform(y)
        if np.bincount(y).min() < 5:
            reason = 'fewer_than_five_rows_per_class'
        splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
    else:
        y = np.asarray(y, dtype=float)
        splitter = KFold(5, shuffle=True, random_state=seed)
    if reason:
        return dict(result, reason=reason, elapsed_seconds=time.monotonic()-started)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    with Parallel(n_jobs=n_jobs, prefer='threads') as parallel:
        for fold, (tr, va) in enumerate(splitter.split(numeric, y)):
            medians = numeric.iloc[tr].median().fillna(0.0)
            train, valid = numeric.iloc[tr].fillna(medians), numeric.iloc[va].fillna(medians)
            shortlist = []
            formulas = iter(formulas_for(numeric.columns, seed))
            while batch := list(itertools.islice(formulas, 64)):
                if time.monotonic()-started >= seconds:
                    return dict(result, reason='time_budget', elapsed_seconds=time.monotonic()-started)
                scores = parallel(delayed(score_formula)(f, train, valid, y[tr], y[va],
                    classification, seed, None if weights is None else weights[tr],
                    None if weights is None else weights[va]) for f in batch)
                shortlist = sorted(shortlist + [s for s in scores if s is not None])[:top_k]
            if time.monotonic()-started >= seconds:
                return dict(result, reason='time_budget', elapsed_seconds=time.monotonic()-started)
            result['folds'].append(dict(fold=fold, train_rows=tr.tolist(), validation_rows=va.tolist(),
                                      medians=medians.to_dict(), shortlist=shortlist))
    result.update(completed=True, formulas=unanimous([f['shortlist'] for f in result['folds']]),
                  elapsed_seconds=time.monotonic()-started)
    return result


def prepare_stage(automl, tuner):
    from pathlib import Path
    from supervised.nested_features import cached, digest, seal, SharedFeatures, variants, remaining_time
    from supervised.nested_validation import _write
    from supervised.utils.utils import load_data
    folder = Path(automl._results_path)/'golden_features_recurrence'
    folder.mkdir(exist_ok=True)

    def skip(reason, message):
        _write(folder/'stage-status.json', dict(status='skipped', reason=reason, message=message))
        # Never overwrite the checksum-bound audit of cached discovery.
        if not (folder/'discovery.json').exists():
            _write(folder/'discovery.json', dict(version=VERSION, completed=False,
                reason=reason, discovery_folds=5, required_occurrences=5, folds=[], formulas=[]))
        automl.verbose_print(f"  Golden Features: {message}")
        return []

    if remaining_time(automl) <= 0:
        return skip('total_time_budget', 'skipped discovery: total training time budget exhausted.')
    if not automl._time_ctrl.enough_time_for_step('golden_features'):
        return skip('stage_time_budget', 'skipped discovery: Golden Features stage time budget exhausted.')
    if not any(m.get_type() not in (*TFM_FAMILIES, 'Baseline', 'Ensemble') for m in automl._models):
        return skip('no_eligible_models', 'skipped discovery: no eligible fitted non-TFM models.')
    started = time.monotonic()
    try:
        X = load_data(automl._X_path, store=automl._training_store)
        y = load_data(automl._y_path, store=automl._training_store).iloc[:, 0]
        weights = (load_data(automl._sample_weight_path, store=automl._training_store).iloc[:, 0]
                   if automl._sample_weight_path else None)
        import hashlib
        input_hash = hashlib.sha256()
        for frame in (X, y, weights):
            if frame is not None:
                input_hash.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
        provenance = dict(selection_scope='all_training_five_fold_unanimous', validation_leakage=True,
                          input_sha256=input_hash.hexdigest(), training_rows=len(X),
                          columns=list(X.columns), dtypes=[str(t) for t in X.dtypes],
                          ml_task=automl._ml_task, seed=automl._random_state,
                          discovery_folds=5, required_occurrences=5)
        fingerprint = digest(dict(provenance=provenance, setting=automl._golden_features, version=VERSION))
        path = folder/'golden.json'
        spec = cached(path, fingerprint)
        audit_path = folder/'discovery.json'
        if spec is not None:
            from supervised.exceptions import AutoMLException
            if not audit_path.exists() or hashlib.sha256(audit_path.read_bytes()).hexdigest() != spec['discovery_sha256']:
                raise AutoMLException('Golden Features discovery audit checksum mismatch')
        if spec is None:
            setting = automl._golden_features
            count = setting if isinstance(setting, int) and not isinstance(setting, bool) else None
            seconds = min(remaining_time(automl), automl._time_ctrl.remaining_step_time('golden_features'))
            discovery = discover(X, y, automl._ml_task != 'regression', seed=automl._random_state,
                n_jobs=automl._n_jobs, top_k=count, seconds=seconds, sample_weight=weights)
            if discovery['completed'] and not discovery['formulas']:
                discovery['reason'] = 'no_unanimous_formulas'
            _write(audit_path, discovery)
            # Keep full row-index audits outside each learner's saved transform.
            summary = {k:v for k,v in discovery.items() if k not in ('folds', 'formulas')}
            spec = seal(dict(version=VERSION, fingerprint=fingerprint, provenance=provenance,
                             formulas=discovery['formulas'], retained=None, discovery=summary,
                             discovery_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest()))
            SharedFeatures(spec).fit_transform(X.iloc[:1])
            _write(path, spec)
        discovery = spec['discovery']
        if not discovery['completed']:
            reason = discovery.get('reason', 'incomplete_discovery')
            messages = {
                'time_budget': 'discovery incomplete: time budget exhausted before all 5 folds completed; no formulas applied.',
                'fewer_than_two_numeric_columns': 'skipped discovery: fewer than two numeric columns.',
                'fewer_than_five_rows': 'skipped discovery: fewer than five training rows.',
                'fewer_than_five_rows_per_class': 'skipped discovery: fewer than five training rows in a class.',
            }
            return skip(reason, messages.get(reason, 'discovery incomplete; no formulas applied.'))
        if not spec['formulas']:
            return skip('no_unanimous_formulas', 'discovery completed: no formulas selected in all 5 folds.')
        _write(folder/'stage-status.json', dict(status='completed', formulas=len(spec['formulas'])))
        automl.verbose_print(f"  Golden Features: {len(spec['formulas'])} formulas selected in all 5 discovery folds.")
        symbols = {'sum': '+', 'diff': '-', 'multiply': '*', 'ratio': '/'}
        for formula in spec['formulas']:
            automl.verbose_print(
                f"    {formula['column']} = {formula['feature1']} "
                f"{symbols[formula['operation']]} {formula['feature2']}"
            )
        return variants(automl, tuner, spec, False) if spec['formulas'] else []
    finally:
        elapsed = time.monotonic()-started
        automl._time_ctrl.log_time('golden_feature_discovery', 'Decision Tree', 'golden_features', elapsed)
        _write(folder/'timing.json', dict(seconds=elapsed, remaining_total_seconds=remaining_time(automl)))
