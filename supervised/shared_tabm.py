"""Shared TabM checkpoint selection across every fold and repeat."""

from supervised.shared_neural import SharedNeuralSelection


class SharedTabMSelection(SharedNeuralSelection):
    algorithm = "TabM"
    report_name = "shared_tabm"
    temporary_prefix = ".tabm-"

    def __init__(self, model_path, metric, interval=1):
        super().__init__(model_path, metric, interval)

    @staticmethod
    def restore_checkpoint(model, path):
        from supervised.algorithms._tabm_backend import restore_checkpoint

        restore_checkpoint(model, path)

    @staticmethod
    def set_selected_epoch(model, epoch):
        interface = model.cv_alg_interface_
        backend = interface.sub_split_interfaces[0]
        backend.best_epoch = epoch
        backend.fit_params = [{"best_epoch": epoch}]
        # The wrapper keeps nested per-sub-split fit metadata.
        if interface.fit_params:
            interface.fit_params[0]["sub_fit_params"] = backend.fit_params
