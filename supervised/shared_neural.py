"""Select one saved neural-network epoch across every validation fold and repeat."""

import json
import copy
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from supervised.exceptions import AutoMLException


def checkpoint_epochs(epochs, interval=10):
    return sorted(set(range(interval, epochs + 1, interval)) | {epochs})


class SharedNeuralSelection:
    algorithm = None
    report_name = None
    temporary_prefix = None

    @staticmethod
    def restore_checkpoint(model, path):
        raise NotImplementedError

    @staticmethod
    def set_selected_epoch(model, epoch):
        raise NotImplementedError

    def __init__(self, model_path, metric, interval=10):
        self.path = Path(model_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix=self.temporary_prefix, dir=self.path)
        self.cache = Path(self.temporary.name)
        self.metric = metric
        self.interval = interval
        self.folds = []

    def close(self):
        self.temporary.cleanup()

    def check_budget(self):
        # Once admitted, complete the candidate's checkpoint finalization.
        pass

    def fit(self, learner, preprocessing, X, y, sample_weight, X_validation,
            y_validation, sample_weight_validation, log_to_file, max_time):
        epochs = learner.params.get("n_epochs", 256)
        counts = checkpoint_epochs(epochs, self.interval)
        directory = self.cache / learner.uid
        directory.mkdir()
        learner._checkpoint_directory = str(directory)
        learner._checkpoint_epochs = counts
        try:
            learner.fit(X, y, sample_weight, X_validation, y_validation,
                        sample_weight_validation, log_to_file, max_time)
        finally:
            del learner._checkpoint_directory
            del learner._checkpoint_epochs
        if learner.training_info.get("stop_reason") == "time_limit":
            # Let ModelFramework record the same budget skip as other learners,
            # before attempting to restore any incomplete checkpoints.
            return
        if (learner.training_info.get("completed_epochs") != epochs
                or learner.training_info.get("stop_reason") != "max_epochs"):
            raise AutoMLException(f"Shared {self.algorithm} selection requires a complete training schedule")

        for epoch in counts:
            path = directory / f"epoch_{epoch:04d}.pt"
            if not path.is_file():
                raise AutoMLException(f"Missing {self.algorithm} checkpoint: {learner.name}, epoch {epoch}")
            self.restore_checkpoint(learner.model, path)
            # Use the public prediction path, including classification probabilities
            # and both levels of target scaling, rather than rounded backend logs.
            prediction = preprocessing.inverse_scale_target(learner.predict(X_validation))
            np.save(self.cache / f"{learner.uid}-{epoch}.npy", prediction, allow_pickle=False)
        self.folds.append(dict(
            learner=learner.name, uid=learner.uid, completed_epochs=epochs,
            individual_best_epoch=learner.training_info["best_epoch"],
            checkpoints=counts, stop_reason=learner.training_info["stop_reason"],
        ))

    def _frames(self, epoch, early):
        frames = {}
        for fold in self.folds:
            uid = fold["uid"]
            frame = early.best_y_predicted[uid].copy()
            columns = [c for c in frame if "prediction" in c]
            prediction = np.load(self.cache / f"{uid}-{epoch}.npy", allow_pickle=False)
            frame[columns] = prediction.reshape(len(frame), len(columns))
            frames[uid] = frame
        return frames

    def _loss(self, frame, target_columns):
        columns = [c for c in frame if "prediction" in c]
        pred = frame[columns[0]] if len(columns) == 1 else frame[columns]
        return float(self.metric(frame[target_columns], pred, frame.get("sample_weight")))

    def finalize(self, framework):

        if framework.params.get("neural_seed_count", 1) > 1:
            return self._finalize_seeds(framework)

        early = framework.callbacks.get("early_stopping")
        if len(self.folds) != framework._expected_folds or len(self.folds) != len(framework.learners):
            raise AutoMLException(f"Shared {self.algorithm} selection requires every completed fold")
        counts = self.folds[0]["checkpoints"]
        if any(f["checkpoints"] != counts for f in self.folds):
            raise AutoMLException(f"{self.algorithm} folds must share the complete checkpoint schedule")
        # Validate every checkpoint before publishing any replacement model.
        for fold in self.folds:
            for epoch in counts:
                if not (self.cache / fold["uid"] / f"epoch_{epoch:04d}.pt").is_file():
                    raise AutoMLException(f"Missing {self.algorithm} checkpoint during finalization")
        best_epoch, best_loss = None, self.metric.worst_value()
        scores = []
        sign = -1 if self.metric.is_negative() else 1
        for epoch in counts:
            frames = self._frames(epoch, early)
            losses = [self._loss(f, early.target_columns) for f in frames.values()]
            mean = float(np.mean(losses))
            if not np.isfinite(mean):
                raise AutoMLException(f"Non-finite shared {self.algorithm} validation score")
            scores.append(dict(epoch=epoch, mean_fold_score=sign * mean))
            if self.metric.improvement(best_loss, mean):
                best_epoch, best_loss = epoch, mean
        if best_epoch is None:
            raise AutoMLException(f"No valid shared {self.algorithm} checkpoint")
        frames = self._frames(best_epoch, early)
        staged = self.cache / ("selected-" + self.report_name)
        staged.mkdir()
        replacements = []
        for index, learner in enumerate(framework.learners):
            destination = learner.model_file_path
            learner.reload()
            self.restore_checkpoint(learner.model, self.cache / learner.uid / f"epoch_{best_epoch:04d}.pt")
            learner.training_info.update(
                individual_best_epoch=learner.training_info["best_epoch"],
                best_epoch=best_epoch, selected_epoch=best_epoch,
                selection_aggregation="mean_fold", checkpoint_interval=self.interval,
            )
            self.set_selected_epoch(learner.model, best_epoch)
            # Portable checkpoints reload on CPU. Compare on that same device
            # before and after serialization, rather than against GPU reductions.
            repeat, fold = divmod(index, framework.validation.get_n_splits())
            _, valid = framework.validation.get_split(fold, repeat)
            prep = framework.preprocessings[index]
            X_valid, _, _ = prep.transform(valid["X"], None)
            candidate = staged / Path(destination).name
            prediction = self._save_verified_checkpoint(learner, candidate, prep, X_valid)
            frame = frames[learner.uid]
            columns = [c for c in frame if "prediction" in c]
            prediction = prediction.reshape(len(frame), len(columns))
            frame[columns] = prediction
            (staged / f"{learner.name}_training.log.json").write_text(
                json.dumps(learner.training_info, indent=2)
            )
            learner.unload()
            replacements.append((learner, candidate, destination))
        for learner, candidate, destination in replacements:
            os.replace(candidate, destination)
            log_name = f"{learner.name}_training.log.json"
            os.replace(staged / log_name, self.path / log_name)
            learner.model_file_path = destination
            early.best_y_predicted[learner.uid] = frames[learner.uid]
            early.best_loss[learner.uid] = self._loss(frames[learner.uid], early.target_columns)
            early.best_iter[learner.uid] = best_epoch - 1
        summary = dict(
            selected_epoch=best_epoch, checkpoint_interval=self.interval,
            selection_metric=self.metric.name, selection_aggregation="mean_fold",
            mean_fold_score=sign * float(np.mean([early.best_loss[f["uid"]] for f in self.folds])),
        )
        report = dict(summary, folds=self.folds, scores=scores)
        temporary = self.path / f"{self.report_name}.json.tmp"
        temporary.write_text(json.dumps(report, indent=2))
        os.replace(temporary, self.path / f"{self.report_name}.json")
        pd.DataFrame(scores).to_csv(self.path / f"{self.report_name}_scores.csv", index=False)
        framework.params[self.report_name] = summary
        framework.final_loss = None

    def _save_verified_checkpoint(self, learner, candidate, preprocessing, X_valid):
        learner.model.to("cpu")
        learner.device = "cpu"
        reference = np.asarray(preprocessing.inverse_scale_target(learner.predict(X_valid))).copy()
        learner.save(str(candidate))
        learner.unload()
        prediction = np.asarray(preprocessing.inverse_scale_target(learner.predict(X_valid)))
        atol = max(1e-5, float(np.std(reference)) * 1e-6)
        if prediction.shape != reference.shape or not np.allclose(
            prediction, reference, rtol=1e-5, atol=atol
        ):
            raise AutoMLException(
                f"{self.algorithm} shared checkpoint predictions changed after reload on CPU"
            )
        return prediction

    def _finalize_seeds(self, framework):
        count = framework.params["neural_seed_count"]
        folds = framework.validation.get_n_splits() * framework.validation.get_repeats()
        if len(self.folds) != count * folds or len(framework.learners) != count * folds:
            raise AutoMLException("Every training seed must complete every fold before selection")
        reports = []
        for seed_index in range(count):
            start, end = seed_index * folds, (seed_index + 1) * folds
            group = copy.copy(framework)
            group.params = dict(framework.params, neural_seed_count=1)
            group._expected_folds = folds
            group.learners = framework.learners[start:end]
            group.preprocessings = framework.preprocessings[start:end]
            selector = copy.copy(self)
            selector.folds = self.folds[start:end]
            seed = group.learners[0].params["seed"]
            selector.report_name = f"{self.report_name}_seed_{seed}"
            selector.finalize(group)
            reports.append(dict(seed=seed, **group.params[selector.report_name]))
        framework.params.pop(self.report_name, None)
        framework.params["neural_seed_reports"] = reports
        framework.final_loss = None
        (self.path / "neural_seeds.json").write_text(json.dumps(dict(
            seed_count=count, folds_per_seed=folds, prediction_aggregation="equal_mean",
            selection_aggregation="mean_fold_after_seed_averaging", seeds=reports,
        ), indent=2))
        framework.oof_predictions = None
        framework._additional_metrics = None
