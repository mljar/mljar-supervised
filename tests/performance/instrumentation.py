"""Benchmark-local, nested wall-time spans. Never serialize arguments or datasets."""

import contextlib
import contextvars
import functools
import importlib
import inspect
import itertools
import json
import os
import time

import psutil


class Recorder:
    def __init__(self, path):
        self.file = open(path, "w", buffering=1)
        self.stack = contextvars.ContextVar("benchmark_stack", default=())
        self.ids = itertools.count()
        self.process = psutil.Process()
        self.patches = []

    def emit(self, event):
        self.file.write(json.dumps(event, default=str) + "\n")

    @contextlib.contextmanager
    def span(self, stage, **context):
        stack = self.stack.get()
        context = {**(stack[-1]["context"] if stack else {}), **context}
        frame = {
            "id": next(self.ids),
            "stage": stage,
            "children": 0.0,
            "context": context,
        }
        token = self.stack.set(stack + (frame,))
        start = time.monotonic()
        common = dict(
            id=frame["id"],
            parent_id=stack[-1]["id"] if stack else None,
            stage=stage,
            pid=os.getpid(),
            **context,
        )
        self.emit(
            dict(common, event="start", t=start, rss=self.process.memory_info().rss)
        )
        error = None
        try:
            yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end = time.monotonic()
            duration = end - start
            self.emit(
                dict(
                    common,
                    event="end",
                    t=end,
                    seconds=duration,
                    self_seconds=max(0, duration - frame["children"]),
                    rss=self.process.memory_info().rss,
                    error=error,
                )
            )
            if stack:
                stack[-1]["children"] += duration
            self.stack.reset(token)

    def wrap(self, cls, name):
        descriptor = inspect.getattr_static(cls, name, None)
        if descriptor is None:
            return
        kind = type(descriptor)
        original = (
            descriptor.__func__ if kind in (staticmethod, classmethod) else descriptor
        )
        if not callable(original):
            return
        stage = f"{cls.__module__}.{cls.__name__}.{name}"
        source = inspect.getsourcefile(original)
        line = getattr(getattr(original, "__code__", None), "co_firstlineno", None)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            context = {"source": source, "line": line}
            if cls.__module__.startswith("sklearn.neural_network"):
                from threadpoolctl import threadpool_info

                context["threadpools"] = [
                    {k: pool[k] for k in ("internal_api", "num_threads", "prefix")}
                    for pool in threadpool_info()
                    if pool["user_api"] == "blas"
                ]
            if args and kind is not staticmethod:
                obj = args[0]
                # Read only cheap scalar metadata, never call library methods here.
                for field in ("_fit_level", "name", "_name"):
                    value = getattr(obj, field, None)
                    if isinstance(value, (str, int)):
                        context[field] = value
                params = getattr(obj, "params", None)
                if isinstance(params, dict) and params.get("name") is not None:
                    context["model"] = params.get("name")
                algorithm = getattr(obj, "algorithm_short_name", None)
                if isinstance(algorithm, str):
                    context["algorithm"] = algorithm
                if (
                    name == "train_model"
                    and len(args) > 1
                    and isinstance(args[1], dict)
                ):
                    context["model"] = args[1].get("name")
                if name == "get_split":
                    context.update(
                        fold=args[1] if len(args) > 1 else kwargs.get("k", 0),
                        repeat=args[2] if len(args) > 2 else kwargs.get("repeat", 0),
                    )
                    for frame in reversed(self.stack.get()):
                        if frame["stage"].endswith("ModelFramework.train"):
                            frame["context"].update(
                                fold=context["fold"], repeat=context["repeat"]
                            )
                            break
            with self.span(stage, **context):
                return original(*args, **kwargs)

        self.patches.append((cls, name, cls.__dict__.get(name), name in cls.__dict__))
        setattr(
            cls, name, kind(wrapped) if kind in (staticmethod, classmethod) else wrapped
        )

    def install(self):
        targets = {
            "supervised.base_automl:BaseAutoML": "_build_dataframe _save_data _save_data_info _save_columns_values train_model keep_model ensemble_step prepare_for_stacking get_stacked_data select_and_save_best save_progress _base_predict load",
            "supervised.model_framework:ModelFramework": "train predictions get_additional_metrics save load release_learners",
            "supervised.preprocessing.preprocessing:Preprocessing": "fit_and_transform transform",
            "supervised.validation.validation_step:ValidationStep": "get_split",
            "supervised.ensemble:Ensemble": "get_oof_matrix fit predict save",
            "supervised.tuner.mljar_tuner:MljarTuner": "generate_params",
            "supervised.tuner.data_info:DataInfo": "compute",
            "supervised.utils.utils:Store": "get set get_rows row_count",
            "supervised.utils.additional_metrics:AdditionalMetrics": "compute save",
            "supervised.utils.shap:PlotSHAP": "compute",
            "supervised.utils.automl_plots:AutoMLPlots": "add",
        }
        for target, methods in targets.items():
            module, name = target.split(":")
            cls = getattr(importlib.import_module(module), name)
            for method in methods.split():
                self.wrap(cls, method)
        from supervised.algorithms.registry import AlgorithmsRegistry

        classes = {
            entry["class"]
            for registry in AlgorithmsRegistry.registry.values()
            for entry in registry.values()
        }
        for cls in sorted(classes, key=lambda c: (c.__module__, c.__name__)):
            for method in ("fit", "predict", "interpret", "save", "reload"):
                self.wrap(cls, method)

    def close(self):
        for cls, name, original, owned in reversed(self.patches):
            if owned:
                setattr(cls, name, original)
            else:
                delattr(cls, name)
        self.file.close()
