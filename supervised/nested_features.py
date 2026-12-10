"""RC18 shared first-inner feature experiments, with explicit leakage provenance."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from supervised.exceptions import AutoMLException
from supervised.nested_validation import sampled_inner_splits, _write
from supervised.preprocessing.goldenfeatures_transformer import GoldenFeaturesTransformer
from supervised.validation.validation_step import ValidationStep


def digest(value):
    from supervised.utils.jsonencoder import MLJSONEncoder
    return hashlib.sha256(json.dumps(value, sort_keys=True, cls=MLJSONEncoder).encode()).hexdigest()


def seal(value):
    return dict(value, sha256=digest(value))


def validate(value):
    if value.get('sha256') != digest({k: v for k, v in value.items() if k != 'sha256'}):
        raise AutoMLException('Shared feature definition checksum mismatch')
    if value.get('version') not in ('first_inner_v1', 'five_fold_unanimous_v1'):
        raise AutoMLException('Unsupported shared feature definition')


class SharedFeatures:
    """Generate before selecting; keep raw dependencies available for formulas."""
    def __init__(self, spec, medians=None):
        validate(spec)
        self.spec = copy.deepcopy(spec)
        self.medians = medians

    def fit_transform(self, X):
        sources = {f[k] for f in self.spec['formulas'] for k in ('feature1', 'feature2')}
        self.medians = {}
        for column in sources:
            values = pd.to_numeric(X[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
            value = values.median()
            self.medians[column] = 0.0 if pd.isna(value) else float(value)
        return self.transform(X)

    def transform(self, X):
        if X is None:
            return None
        X = X.copy()
        # Arithmetic must not wrap unsigned input integers.
        for column, median in (self.medians or {}).items():
            X[column] = pd.to_numeric(X[column], errors='coerce').astype(float).replace(
                [np.inf, -np.inf], np.nan).fillna(median)
        for f in self.spec['formulas']:
            name = f['column']
            if name in X:
                raise AutoMLException(f'Shared Golden Feature collides with input column: {name}')
            a, b = X[f['feature1']].to_numpy(dtype=float), X[f['feature2']].to_numpy(dtype=float)
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                if f['operation'] == 'diff': values = a - b
                elif f['operation'] == 'sum': values = a + b
                elif f['operation'] == 'multiply': values = a * b
                elif f['operation'] == 'ratio': values = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
                else: raise AutoMLException('Unknown Golden Feature operation')
            X[name] = np.nan_to_num(values, nan=0.0, posinf=np.finfo(np.float32).max / 2,
                                    neginf=-np.finfo(np.float32).max / 2)
        retained = self.spec.get('retained')
        return X if retained is None else X.loc[:, retained]

    def to_json(self):
        return dict(spec=self.spec, medians=self.medians)


def first_split(automl):
    train, outer = ValidationStep(automl._validation_strategy, data_store=automl._training_store).get_split(0)
    policy = automl._validation_strategy['nested_cv']
    count = policy.get('evaluated_inner_folds', policy['inner_folds'])
    selected, splits = sampled_inner_splits(train['y'], policy['inner_folds'],
        automl._ml_task != 'regression', automl._validation_strategy.get('random_seed', 1906),
        0, policy.get('inner_sampling_seed', 1906), count)
    tr, va = splits[0]
    provenance = dict(outer_fold=0, inner_fold=selected[0],
        train_rows=train['X'].index[tr].tolist(), validation_rows=train['X'].index[va].tolist(),
        first_outer_rows=outer['X'].index.tolist(), validation_leakage=True,
        selection_scope='first_sampled_inner_split_of_first_outer', seed=automl._random_state)
    # Bind the cache to its actual discovery inputs and split, including labels.
    frame = train['X'].copy()
    input_hash = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()
                               + pd.util.hash_pandas_object(train['y'], index=True).values.tobytes()).hexdigest()
    provenance.update(input_sha256=input_hash, policy=policy, ml_task=automl._ml_task)
    return train, tr, va, provenance


def cached(path, fingerprint):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    validate(data)
    if data['fingerprint'] != fingerprint:
        raise AutoMLException('Shared feature cache belongs to different data, split, or settings')
    return data


def discover(automl, folder):
    train, tr, va, provenance = first_split(automl)
    setting = automl._golden_features
    fingerprint = digest(dict(provenance=provenance, golden_features=setting))
    path = folder / 'golden.json'
    existing = cached(path, fingerprint)
    if existing is not None:
        return existing
    X, y = train['X'], train['y']
    numeric = X.select_dtypes(include='number').astype(float).replace([np.inf, -np.inf], np.nan)
    if len(numeric.columns) < 2:
        automl.verbose_print('  Golden Features skipped: fewer than two numeric columns.')
        return None
    medians = numeric.iloc[tr].median().fillna(0.0)
    numeric = numeric.fillna(medians)
    class FirstInnerGolden(GoldenFeaturesTransformer):
        def _subsample(self, X, y):
            return X.iloc[tr], X.iloc[va], y.iloc[tr], y.iloc[va]
    count = setting if isinstance(setting, int) and not isinstance(setting, bool) else None
    gf = FirstInnerGolden(str(folder), automl._ml_task, count, automl._n_jobs, automl._random_state)
    # Only the sealed artifact is reusable; an interrupted unsealed scratch file is not.
    gf._new_features, gf._new_columns, gf._error = [], [], None
    gf.fit(numeric, y)
    formulas = [dict(feature1=f['feature1'], feature2=f['feature2'], operation=f['operation'],
                     column='_'.join([f['feature1'], f['operation'], f['feature2']])) for f in gf._new_features]
    spec = seal(dict(version='first_inner_v1', fingerprint=fingerprint, provenance=provenance,
                     formulas=formulas, retained=None, discovery_scores=gf._new_features))
    SharedFeatures(spec).fit_transform(X.iloc[tr])  # Check formula names/collisions before publishing.
    _write(path, spec)
    return spec


def selection_parent(automl):
    # Completed candidates live in _models. final_loss is the inner selection
    # loss (including the sign conversion for metrics that are maximized).
    eligible = [m for m in automl._models
                if m.get_type() not in ('Ensemble', 'Baseline')
                and not getattr(m, '_is_stacked', False)
                and 'RandomFeature' not in m.get_name()
                and 'SelectedFeatures' not in m.get_name()
                and m.get_final_loss() is not None
                and np.isfinite(m.get_final_loss())]
    return min(eligible, key=lambda m: m.get_final_loss()) if eligible else None


def select_features(automl, folder, parent):
    import lightgbm as lgb
    from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import make_scorer
    from supervised.utils.importance import log_loss_eps
    train, tr, va, provenance = first_split(automl)
    golden = parent.params['preprocessing'].get('shared_nested_features')
    if golden is not None:
        validate(golden)
    source = dict(name=parent.get_name(), inner_loss=float(parent.get_final_loss()),
                  shared_features_sha256=golden['sha256'] if golden else None)
    base = golden or seal(dict(version='first_inner_v1', fingerprint=digest(provenance),
                               provenance=provenance, formulas=[], retained=None))
    fingerprint = digest(dict(provenance=provenance, source_candidate=source,
                              golden_sha256=base['sha256'], selector='lightgbm_random_v1'))
    path = folder / 'selection.json'
    existing = cached(path, fingerprint)
    if existing is not None:
        return existing
    transformer = SharedFeatures(base)
    xt = transformer.fit_transform(train['X'].iloc[tr]); xv = transformer.transform(train['X'].iloc[va])
    # The selector has its own preprocessing fitted only on its inner-training rows.
    cats = xt.select_dtypes(exclude='number').columns.tolist()
    if cats:
        enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        xt[cats] = enc.fit_transform(xt[cats].astype(str)); xv[cats] = enc.transform(xv[cats].astype(str))
    xt, xv = xt.astype(float), xv.astype(float)
    medians = xt.replace([np.inf, -np.inf], np.nan).median().fillna(0.0)
    xt = xt.replace([np.inf, -np.inf], np.nan).fillna(medians)
    xv = xv.replace([np.inf, -np.inf], np.nan).fillna(medians)
    if 'random_feature' in xt:
        raise AutoMLException('Feature selector reserved column random_feature already exists')
    rng = np.random.default_rng(automl._random_state)
    xt['random_feature'] = rng.uniform(-1, 1, len(xt)); xv['random_feature'] = rng.uniform(-1, 1, len(xv))
    yt, yv = train['y'].iloc[tr], train['y'].iloc[va]
    classification = automl._ml_task != 'regression'
    if classification:
        encoder = LabelEncoder().fit(yt)
        yt, yv = encoder.transform(yt), encoder.transform(yv)
    cls = lgb.LGBMClassifier if classification else lgb.LGBMRegressor
    learner = cls(n_estimators=1000, num_leaves=63, min_child_samples=10, learning_rate=.05,
        colsample_bytree=.9, subsample=.9, subsample_freq=1, n_jobs=automl._n_jobs,
        random_state=automl._random_state, verbosity=-1, deterministic=True, force_col_wise=True)
    remaining = remaining_time(automl)
    deadline = time.monotonic() + min(60., remaining)
    def time_limit(env):
        if time.monotonic() >= deadline:
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
    weights = train.get('sample_weight')
    fit_args = {} if weights is None else dict(sample_weight=weights.iloc[tr], eval_sample_weight=[weights.iloc[va]])
    learner.fit(xt, yt, eval_set=[(xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False), time_limit], **fit_args)
    scoring = (make_scorer(log_loss_eps, greater_is_better=False,
                          response_method='predict_proba', labels=learner.classes_)
               if classification else 'neg_mean_squared_error')
    importance = permutation_importance(learner, xv, yv, scoring=scoring, n_jobs=1,
        random_state=12, n_repeats=5, sample_weight=None if weights is None else weights.iloc[va])
    scores = dict(zip(xt.columns, importance.importances_mean.tolist()))
    threshold = max(0., scores['random_feature']) + 1e-6
    retained = [c for c in xt if c != 'random_feature' and scores[c] > threshold]
    if not retained:
        automl.verbose_print('  Feature selection skipped: no columns outperform random noise.')
        return None
    learner.booster_.save_model(str(folder / 'selector-lightgbm.txt'))
    result = seal(dict(version='first_inner_v1', fingerprint=fingerprint, provenance=provenance,
        source_candidate=source,
        formulas=base['formulas'], retained=retained, golden_sha256=golden['sha256'] if golden else None,
        importances=scores, threshold=threshold, selector='lightgbm_random_v1',
        selector_iteration=int(learner.best_iteration_), permutation_repeats=5, permutation_seed=12))
    _write(path, result)
    automl.verbose_print(f'  Shared feature selection retained {len(retained)}/{len(xt.columns)-1} columns: {retained}')
    return result


def remaining_time(automl):
    if automl._total_time_limit is None:
        return float('inf')
    return max(0., automl._total_time_limit - (time.time() - automl._time_ctrl._start_time))


def variants(automl, tuner, spec, selection):
    from supervised.algorithms.registry import AlgorithmsRegistry
    df, _ = tuner.df_models_algorithms(automl._models,
        time_limit=None if automl._total_time_limit is None else automl._total_time_limit * .1)
    if spec['formulas']:
        from supervised.preprocessing.goldenfeatures_recurrence import TFM_FAMILIES
        df = df[~df['model_type'].isin(TFM_FAMILIES)]
    if selection:
        df = df.drop_duplicates('model_type')
    else:
        from supervised.preprocessing.goldenfeatures_recurrence import TFM_FAMILIES
        df = df[~df['model_type'].isin((*TFM_FAMILIES, 'Baseline', 'Ensemble'))]
        df = df[~df['name'].str.contains('GoldenFeatures|SelectedFeatures', regex=True)]
        df = df[np.isfinite(df['score'])].sort_values('score', kind='stable')
        df = df.drop_duplicates('model_type').head(3)
    result = []
    for parent in df['model']:
        p = copy.deepcopy(parent.params)
        p.pop('nested_validation', None)
        pp = p['preprocessing']
        for key in ('shared_nested_features', 'golden_features', 'drop_features', 'add_random_feature'):
            pp.pop(key, None)
        pp['shared_nested_features'] = spec
        # Generated columns follow the learner's normal numeric preprocessing.
        required = AlgorithmsRegistry.registry[automl._ml_task][parent.get_type()]['required_preprocessing']
        pp['shared_nested_feature_scale'] = 'scale' in required
        name = parent.get_name().replace('_GoldenFeatures', '').replace('_SelectedFeatures', '')
        p.update(name=name + ('_GoldenFeatures' if spec['formulas'] else '') + ('_SelectedFeatures' if selection else ''),
                 status='initialized', final_loss=None, train_time=None,
                 data_type='shared_selected_features' if selection else 'shared_golden_features')
        p.pop('model_architecture_json', None)
        p['learner'].pop('model_architecture_json', None)
        key = tuner.get_params_key(p)
        if key not in tuner._unique_params_keys:
            result.append(p)
    return result


def prepare_stage(automl, tuner, step):
    if remaining_time(automl) <= 0 or not automl._time_ctrl.enough_time_for_step(step):
        return []
    folder = Path(automl._results_path) / 'shared_nested_features'
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        if step == 'golden_features':
            spec = discover(automl, folder)
            return [] if spec is None else variants(automl, tuner, spec, False)
        if step == 'insert_random_feature':
            parent = selection_parent(automl)
            if parent is None:
                automl.verbose_print('  Feature selection skipped: no completed candidates with finite inner scores.')
                return []
            automl.verbose_print(f'  Feature selection uses the feature set of {parent.get_name()} (best inner score).')
            select_features(automl, folder, parent)
            return []
        if not (folder / 'selection.json').exists():
            return []
        spec = json.loads((folder / 'selection.json').read_text())
        validate(spec)
        return variants(automl, tuner, spec, True)
    finally:
        elapsed = time.monotonic() - started
        automl._time_ctrl.log_time('shared_feature_preparation', 'LightGBM', step, elapsed)
        _write(folder / (step + '-timing.json'), dict(seconds=elapsed, remaining_total_seconds=remaining_time(automl)))
