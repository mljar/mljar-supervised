"""Candidate-wise inner scoring, outer OOF selection, and refitted inference."""
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import joblib
from sklearn.model_selection import KFold, StratifiedKFold

import numpy as np
import pandas as pd

from supervised.algorithms.factory import AlgorithmFactory
from supervised.callbacks.early_stopping import EarlyStopping
from supervised.exceptions import AutoMLException
from supervised.preprocessing.preprocessing import Preprocessing
from supervised.tuner.fold_budget import FoldBudget
from supervised.utils.jsonencoder import MLJSONEncoder
from supervised.utils.utils import Store, dump_data
from supervised.utils.validation_scores import collect_fold_predictions, average_fold_predictions, mean_fold_score
from supervised.validation.validation_step import ValidationStep


def automatic_policy(mode, rows, task, smallest_class=None):
    if mode != 'Compete' or rows >= 20000:
        return None
    outer, inner = min(8, rows), 8
    if task != 'regression' and smallest_class is not None:
        outer = min(outer, smallest_class)
        # Every inner training partition must retain the minority class.
        if outer >= 2:
            inner = min(inner, smallest_class - math.ceil(smallest_class / outer))
    elif outer >= 2:
        inner = min(inner, rows - math.ceil(rows / outer))
    if outer < 2 or inner < 2:
        raise AutoMLException('Nested validation needs at least two feasible outer and inner folds.')
    return dict(version='rc21_sampled_inner_v1', outer_folds=outer, inner_folds=inner,
                requested_outer_folds=8, requested_inner_folds=8, training_rows=rows,
                evaluated_inner_folds=1, inner_sampling_seed=1906,
                shared_feature_policy='first_inner_v1')


def sampled_inner_splits(y, inner_count, stratify, split_seed, outer_fold, sampling_seed, count):
    """Candidate-independent, seeded subset of an unchanged K-fold partition."""
    if not isinstance(count, int) or not 1 <= count <= inner_count:
        raise AutoMLException('evaluated_inner_folds must be between one and inner_folds.')
    splitter = StratifiedKFold if stratify else KFold
    splits = list(splitter(n_splits=inner_count, shuffle=True, random_state=split_seed).split(y, y))
    rng = np.random.default_rng(np.random.SeedSequence([sampling_seed, outer_fold]))
    selected = sorted(int(i) for i in rng.choice(inner_count, size=count, replace=False))
    return selected, [splits[i] for i in selected]


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, cls=MLJSONEncoder, indent=2))
    temporary.replace(path)


def refit_parameters(inner):
    p = copy.deepcopy(inner.params['learner'])
    p.update(inner.params.get('custom_params', {}))
    family = p['model_type']
    if family in ('RealMLP', 'TabM'):
        key = 'shared_realmlp' if family == 'RealMLP' else 'shared_tabm'
        p['n_epochs'] = int(inner.params[key]['selected_epoch'])
        p['shared_checkpoint_selection'] = False
        if family == 'RealMLP':
            p['use_early_stopping'] = False
    elif family in ('LightGBM', 'Xgboost', 'CatBoost'):
        p['num_boost_round'] = int(inner.params['shared_boosting']['selected_rounds'])
        p['early_stopping_rounds'] = None if family == 'CatBoost' else 0
    return p


def refit(inner, train, root, name):
    """Only the outer TRAIN partition is accepted by this fit function."""
    params = refit_parameters(inner)
    preprocessing = copy.deepcopy(inner.params['preprocessing'])
    prep = Preprocessing(preprocessing, name, 'full', 0, results_path=str(root))
    X, y, weights = prep.fit_and_transform(train['X'].copy(), train['y'].copy(),
                                          train.get('sample_weight'))
    learner = AlgorithmFactory.get_algorithm(params)
    learner.name = name
    family = params['model_type']
    try:
        if family == 'LightGBM':
            learner.rounds = params['num_boost_round']
            learner.early_stopping_rounds = 0
        elif family == 'Xgboost':
            learner.boosting_rounds = params['num_boost_round']
        if family in ('Kumo', 'TabICLv2'):
            learner.fit_full_context(X, y, sample_weight=weights, max_time=None)
        elif family == 'TabM':
            from supervised.shared_tabm import SharedTabMSelection
            epoch = params['n_epochs']
            with tempfile.TemporaryDirectory(prefix='.fixed-epoch-', dir=root) as checkpoints:
                learner._checkpoint_directory = checkpoints
                learner._checkpoint_epochs = [epoch]
                learner.fit(X, y, X_validation=X.copy(), y_validation=y.copy(), max_time=None)
                assert learner.training_info['completed_epochs'] == epoch
                SharedTabMSelection.restore_checkpoint(learner.model, str(Path(checkpoints) / f'epoch_{epoch:04d}.pt'))
                SharedTabMSelection.set_selected_epoch(learner.model, epoch)
                learner.training_info.update(selected_epoch=epoch, best_epoch=epoch,
                    selection_source='inner_cv', refit_validation='training_rows_diagnostic_only')
                learner._checkpoint_directory = None
                learner._checkpoint_epochs = None
        else:
            learner.fit(X, y, sample_weight=weights, max_time=None)
        if family == 'CatBoost':
            learner.best_ntree_limit = learner.model.tree_count_
        filename = Path(root) / learner.get_fname()
        if family in ('Kumo', 'TabICLv2'):
            learner.save(str(filename), weights_root=str(Path(root).parent))
        else:
            learner.save(str(filename))
    except BaseException:
        learner.unload()
        raise
    learner.unload()
    return learner, prep


def train_nested(model, results_path, subpath):
    from supervised.model_framework import ModelFramework
    root = Path(results_path) / subpath
    start = time.monotonic()
    policy = model.validation_params['nested_cv']
    outer_count, inner_count = policy['outer_folds'], policy['inner_folds']
    evaluated_inner_count = policy.get('evaluated_inner_folds', inner_count)
    if model._neural_seed_count != 1:
        raise AutoMLException('Nested CV currently requires one training seed per candidate.')
    if model._is_stacked:
        raise AutoMLException('Stacking is not supported with nested CV.')
    unsupported = ('feature_discovery', 'feature_selection_manifest', 'golden_features',
                   'kmeans_features', 'drop_features', 'add_random_feature')
    if any(model.preprocessing_params.get(k) for k in unsupported):
        raise AutoMLException('Nested CV requires fold-local original-feature preprocessing.')
    root.mkdir(parents=True, exist_ok=True)
    marker = root / 'nested-started.json'
    if marker.exists():
        raise AutoMLException('An interrupted nested candidate is retained; automatic retraining is disabled.')
    identity = hashlib.sha256(json.dumps(dict(learner=model.learner_params,
        custom=model.params.get('custom_params', {}), preprocessing=model.preprocessing_params),
        sort_keys=True, cls=MLJSONEncoder).encode()).hexdigest()
    _write(marker, dict(started=time.time(), candidate_sha256=identity))
    model.validation = ValidationStep(model.validation_params, data_store=model._data_store)
    model._expected_folds = outer_count
    if model.training_budget is None:
        total = model.callbacks.get('total_time_constraint')
        remaining = model.params.get('candidate_time_limit')
        if total is not None and total.total_time_limit is not None:
            remaining = total.total_time_limit - (time.time() - total.total_time_start)
        model.training_budget = FoldBudget(remaining, remaining)
    budget = model.training_budget
    budget.status, budget.reason = 'not_trained', None
    early = model.callbacks.get('early_stopping')
    if early is None:
        raise AutoMLException('Nested validation requires a scoring metric.')
    scores, outer_frames, audit = [], [], []
    for fold in range(outer_count):
        budget.check(outer_count)
        fold_start = time.monotonic()
        train, validation = model.validation.get_split(fold)
        directory = root / f'outer_{fold}'
        directory.mkdir()
        inner_store = Store()
        p = copy.deepcopy(model.params)
        p.pop('candidate_time_limit', None)
        p['nested_inner'] = True
        p['explain_level'] = 0
        p['name'] = model.get_name() + f'_outer_{fold}_inner'
        p['validation_strategy'] = dict(validation_type='kfold', k_folds=inner_count, repeats=1,
            shuffle=True, stratify=model._ml_task != 'regression',
            random_seed=model.validation_params.get('random_seed', 1906), results_path=str(directory))
        for field, column in [('X', None), ('y', 'target'), ('sample_weight', 'sample_weight'),
                               ('sensitive_features', None)]:
            if train.get(field) is None:
                continue
            value = train[field].reset_index(drop=True)
            if column:
                value = value.to_frame(name=column)
            path = directory / f'{field}.data'
            dump_data(str(path), value, store=inner_store, checkpoint=True)
            p['validation_strategy'][field + '_path'] = str(path)
        selected_inner = list(range(inner_count))
        inner_split_audit = []
        if evaluated_inner_count != inner_count:
            selected_inner, splits = sampled_inner_splits(
                train['y'], inner_count, model._ml_task != 'regression',
                model.validation_params.get('random_seed', 1906), fold,
                policy.get('inner_sampling_seed', 1906), evaluated_inner_count)
            cv_path = directory / 'sampled-inner-cv.joblib'
            joblib.dump(splits, cv_path)
            p['validation_strategy'].update(validation_type='custom', cv_path=str(cv_path), quiet=True)
            outer_train_rows = train['X'].index.to_numpy()
            inner_split_audit = [dict(inner_fold=index,
                train_rows=outer_train_rows[tr].tolist(), validation_rows=outer_train_rows[va].tolist())
                for index, (tr, va) in zip(selected_inner, splits)]
        remaining = None if budget.available is None else max(0, budget.available - (time.monotonic() - budget.started))
        finishing = None if budget.finishing_available is None else max(0, budget.finishing_available - (time.monotonic() - budget.started))
        inner_budget = FoldBudget(remaining, finishing)
        inner = ModelFramework(p, callbacks=[EarlyStopping(dict(metric=dict(name=early.metric.name),
                               log_to_dir=str(directory / 'inner')))],
                               data_store=inner_store, training_budget=inner_budget)
        inner._weights_root = results_path
        (directory / 'inner').mkdir()
        try:
            inner.train(str(directory), 'inner')
            inner.save(str(directory), 'inner')
        except BaseException:
            inner.release_learners()
            inner_store.clear()
            raise
        frame = inner.get_validation_predictions()
        prediction_cols = [c for c in frame if 'prediction' in c]
        target_cols = [c for c in frame if 'target' in c]
        inner_scores = []
        for _, values in frame.groupby(level='validation_fold'):
            pred = values[prediction_cols]
            if len(prediction_cols) == 1:
                pred = pred.iloc[:, 0]
            # Use the callback's array conversion and fold scoring path. Passing
            # a float64 target DataFrame directly to sklearn beside float32 TFM
            # predictions can downcast the targets and change the inner score.
            inner_scores.append(float(mean_fold_score(
                early.metric, values[target_cols], pred, values.get('sample_weight'))))
        assert len(inner_scores) == evaluated_inner_count
        if not np.isfinite(inner_scores).all():
            raise AutoMLException('The metric is undefined on an inner validation fold.')
        # Booster logs and persisted predictions can differ at float32 precision.
        np.testing.assert_allclose(np.mean(inner_scores), inner.get_final_loss(), rtol=1e-6, atol=1e-7)
        scores.extend(inner_scores)
        learner, prep = refit(inner, train, root, f'learner_outer_{fold}')
        transformed, target, _ = prep.transform(validation['X'].copy(), validation['y'].copy(),
                                                validation.get('sample_weight'))
        target = np.asarray(prep.inverse_scale_target(target))
        if target.ndim == 2 and target.shape[1] > 1:
            target = np.argmax(target, axis=1)
        try:
            predictions = prep.inverse_scale_target(learner.predict(transformed))
        finally:
            learner.unload()
        predictions = np.asarray(predictions)
        if predictions.ndim == 1:
            predictions = predictions[:, None]
        outer = pd.DataFrame(predictions, columns=prediction_cols, index=validation['X'].index)
        outer.insert(0, 'target', target.reshape(-1))
        if validation.get('sample_weight') is not None:
            outer['sample_weight'] = validation['sample_weight'].to_numpy()
        if validation.get('sensitive_features') is not None:
            for column in validation['sensitive_features']:
                outer['sensitive_' + str(column)] = validation['sensitive_features'][column].to_numpy()
        outer_frames.append(outer)
        model.learners.append(learner)
        model.preprocessings.append(prep)
        report = dict(outer_fold=fold, candidate_sha256=identity, inner_scores=inner_scores,
                      selected_inner_folds=selected_inner, inner_splits=inner_split_audit,
                      train_rows=train['X'].index.tolist(), outer_rows=validation['X'].index.tolist(),
                      refit_params=refit_parameters(inner), outer_labels_used_for_refit=False,
                      refit_training_rows=len(train['X']))
        audit.append(report)
        _write(directory / 'nested-audit.json', report)
        budget.record(learner.name, time.monotonic() - fold_start, 'complete_inner_cv_and_outer_refit')
        _write(root / 'nested-progress.json', dict(completed_outer_folds=fold+1,
               expected_outer_folds=outer_count, charged_seconds=time.monotonic()-start))
        inner_store.clear()
        del inner, inner_store, train, validation
        gc.collect()
    early.validation_predictions = collect_fold_predictions(outer_frames)
    early.best_y_oof = average_fold_predictions(early.validation_predictions)
    early.final_loss = model.final_loss = float(np.mean(scores))
    model.oof_predictions = early.best_y_oof
    frame = early.validation_predictions
    pred = frame[[c for c in frame if 'prediction' in c]]
    if pred.shape[1] == 1:
        pred = pred.iloc[:, 0]
    outer_loss = mean_fold_score(early.metric, frame['target'], pred, frame.get('sample_weight'))
    model.params['nested_validation'] = dict(policy=policy, inner_scores=scores,
        inner_mean_loss=model.final_loss, outer_mean_loss=outer_loss, candidate_sha256=identity,
        completed_outer_folds=outer_count, inner_fit_count=len(scores), outer_refit_count=outer_count,
        score_source='sampled_inner_mean' if evaluated_inner_count != inner_count else 'mean_inner_cv',
        inference='full_training_context' if model.get_type() in ('Kumo', 'TabICLv2') else 'outer_refit_average')
    if model.preprocessing_params.get('shared_nested_features'):
        feature_spec = model.preprocessing_params['shared_nested_features']
        model.params['nested_validation'].update(
            shared_features_sha256=feature_spec['sha256'], validation_leakage=True,
            feature_selection_scope=feature_spec.get('provenance', {}).get(
                'selection_scope', 'first_sampled_inner_split_of_first_outer'))
    _write(root / 'nested-validation.json', dict(model.params['nested_validation'], folds=audit))
    model._additional_metrics = model.get_additional_metrics()
    if model.get_type() in ('Kumo', 'TabICLv2'):
        from supervised.tfm_full_context import TFMFullContext
        TFMFullContext(model, results_path, subpath, start).activate()
    model.train_time = time.monotonic() - start
    budget.status = 'trained'
