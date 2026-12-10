"""Plain-text training progress, independent of scheduling and parameter generation."""

import json
import os
import subprocess
import sys
import textwrap

from supervised.utils.metric import Metric
from supervised.utils.report_structured import get_report_loss


def duration(seconds):
    if seconds is None:
        return "unlimited"
    if seconds < 60:
        return f"{seconds:.2f}".rstrip("0").rstrip(".") + "s"
    seconds = round(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours and not remainder:
        return f"{hours} hour" + ("s" if hours != 1 else "")
    return " ".join(
        f"{value}{unit}" for value, unit in
        ((hours, "h"), (minutes, "m"), (seconds, "s")) if value
    )


def metric_label(name):
    return {"logloss": "log loss", "auc": "AUC", "rmse": "RMSE",
            "mse": "MSE", "mae": "MAE", "mape": "MAPE", "r2": "R2"}.get(
                name, name.replace("_", " "))


def metric_value(name, loss):
    return (-loss if Metric.optimize_negative(name) else loss)


def gpu_status():
    # Keep a native runtime imported only for hardware detection out of the
    # training process (important for OpenMP compatibility and CPU-only fits).
    torch = sys.modules.get("torch")
    try:
        if torch is None:
            result = subprocess.run(
                [sys.executable, "-c", "import json, torch; "
                 "print(json.dumps([torch.cuda.get_device_name(i) "
                 "for i in range(torch.cuda.device_count())] "
                 "if torch.cuda.is_available() else []))"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            names = json.loads(result.stdout)
        else:
            names = ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                     if torch.cuda.is_available() else [])
        if names:
            return "GPU available: " + ", ".join(names)
        return "GPU available: no CUDA GPU"
    except Exception:
        return "GPU availability: could not be checked"


def step_label(step):
    labels = {
        "simple_algorithms": "Simple models",
        "default_algorithms": "Default models",
        "not_so_random": "Parameter tuning",
        "mix_encoding": "Categorical encoding",
        "golden_features": "Golden features",
        "feature_discovery": "Feature discovery",
        "kmeans_features": "KMeans features",
        "insert_random_feature": "Feature selection: importance check",
        "features_selection": "Feature selection: retraining",
        "boost_on_errors": "Training on difficult samples",
        "ensemble": "Ensemble",
        "stack": "Stacking",
        "ensemble_stacked": "Stacked ensemble",
        "unfairness_mitigation": "Fairness tuning",
    }
    if step.startswith("hill_climbing_"):
        return "Further tuning: round " + step.rsplit("_", 1)[1]
    if step.startswith("unfairness_mitigation_update_"):
        return "Fairness tuning: round " + step.rsplit("_", 1)[1]
    return labels.get(step, step.replace("_", " ").capitalize())


def validation_label(strategy):
    if strategy.get("nested_cv"):
        policy = strategy["nested_cv"]
        if policy.get('evaluated_inner_folds', policy['inner_folds']) < policy['inner_folds']:
            return (f"nested {policy['outer_folds']} outer folds; "
                    f"{policy['evaluated_inner_folds']} sampled of {policy['inner_folds']} inner splits per outer "
                    "(inner mean for tuning; outer mean for displayed scores; outer predictions for ensembling)")
        return (f"nested {policy['outer_folds']} outer x {policy['inner_folds']} inner CV "
                "(inner mean for tuning; outer mean for displayed scores; outer predictions for ensembling)")
    kind = strategy["validation_type"]
    stratified = "stratified " if strategy.get("stratify") else ""
    if kind == "kfold":
        repeats = strategy.get("repeats", 1)
        return (f"{stratified}{strategy.get('k_folds', 5)}-fold CV, "
                f"{repeats} repeat" + ("s" if repeats != 1 else ""))
    if kind == "split":
        ratio = strategy.get("train_ratio", 0.8)
        return f"{stratified}holdout ({ratio:.0%} training / {1-ratio:.0%} validation)"
    return "custom splits" if kind == "custom" else kind


class TrainingConsole:
    def __init__(self, automl):
        self.automl = automl
        self.steps = None

    def write(self, message):
        self.automl.verbose_print(message)

    def start(self):
        a = self.automl
        if not a._verbose:
            return
        self.write(f"Mode: {a._mode}")
        if a._mode == "Optuna":
            self.write(f"Optuna tuning budget: {duration(a._optuna_time_budget)} per algorithm")
            if a._model_time_limit is None:
                self.write("Training budget after tuning: unlimited (total_time_limit is ignored)")
            else:
                self.write(f"Training budget per model after tuning: {duration(a._model_time_limit)}")
        elif a._model_time_limit is not None:
            self.write(f"Training budget per model: {duration(a._model_time_limit)}")
            self.write("Total training budget: unlimited (model_time_limit takes precedence)")
        else:
            self.write(f"Training budget: {duration(a._total_time_limit)}")
        jobs = a._n_jobs
        self.write(f"CPU thread limit: {jobs}" if jobs != -1
                   else "CPU thread limit: all available (n_jobs=-1)")
        self.write(gpu_status())
        self.write(f"Results directory:\n  {os.path.abspath(a._results_path)}")
        self.write(f"\nTask: {a._ml_task.replace('_', ' ')}")
        direction = "higher" if Metric.optimize_negative(a._eval_metric) else "lower"
        self.write(f"Model selection metric: {metric_label(a._eval_metric)} ({direction} is better)")

    def plan(self, steps):
        a = self.automl
        # Copy the resolved plan; never change the scheduler's shared list.
        self.steps = [s for s in steps if s != "adjust_validation"
                      and (a._stack_models or s not in ("stack", "ensemble_stacked"))
                      and (a._boost_on_errors or s != "boost_on_errors")]
        self.write(f"\nValidation: {validation_label(a._validation_strategy)}")
        reason = getattr(a, "_stacking_disabled_reason", None)
        self.write("Stacking: " + ("enabled" if a._stack_models else
                   "disabled" + (f" ({reason})" if reason else "")))
        ensemble_label = "enabled" if a._train_ensemble else "disabled"
        if a._train_ensemble and a._mode == "Compete":
            ensemble_label += " (30 greedy rounds; mean fold score; 1% new-member improvement)"
        self.write("Ensembling: " + ensemble_label)
        self.write("\nPlanned steps:")
        for i, step in enumerate(self.steps, 1):
            self.write(f"  {i}. {step_label(step)}")
        simple = [s for s in ("Baseline", "Decision Tree", "Linear") if s in a._algorithms]
        defaults = a.tuner.default_algorithms()
        self.write("\nAlgorithms to try:")
        for prefix, algorithms in (("Simple models: ", simple), ("Default models: ", defaults)):
            if algorithms:
                names = ", ".join("XGBoost" if s == "Xgboost" else s for s in algorithms)
                self.write(textwrap.fill(prefix + names, width=88,
                                        initial_indent="  ", subsequent_indent="    "))
        self.write("\nModels and steps may be skipped if time runs out.")

    def stage(self, step):
        if step in self.steps:
            self.write(f"\n[{self.steps.index(step)+1}/{len(self.steps)}] {step_label(step)}...")

    def model(self, model):
        a = self.automl
        if a._fit_level == "adjust_validation":
            return
        self.write(f"  {model.get_name():<38} "
                   f"{metric_label(a._eval_metric)} {metric_value(a._eval_metric, get_report_loss(model)):.6f}"
                   f"   {duration(model.get_train_time())}")
        prediction_time = getattr(model, "_single_prediction_time", None)
        if prediction_time is not None:
            self.write(f"    Single-row prediction: {prediction_time:.4f}s")
        self.ensemble_weights(model, heading="Selected models:")

    def ensemble_weights(self, model, heading="Ensemble weights:"):
        members = getattr(model, "selected_models", [])
        if not members:
            return
        total = sum(m["repeat"] for m in members)
        self.write(heading)
        for member in sorted(members, key=lambda m: m["repeat"], reverse=True):
            self.write(f"  {member['model'].get_name():<38} {member['repeat']/total:.2%}")

    def finish(self, elapsed):
        a = self.automl
        best = a._best_model
        self.write(f"\nTraining finished in {duration(elapsed)}")
        self.write(f"Models trained: {sum(m.get_type() != 'Ensemble' for m in a._models)} (excluding ensembles)")
        self.write(f"Selected model: {best.get_name()}")
        self.write(f"Validation {metric_label(a._eval_metric)}: "
                   f"{metric_value(a._eval_metric, get_report_loss(best)):.6f}")
        self.ensemble_weights(best)
        self.write(f"\nReport:\n  {os.path.abspath(os.path.join(a._results_path, 'README.md'))}")
