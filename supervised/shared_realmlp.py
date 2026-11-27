"""Shared RealMLP checkpoint selection across every fold and repeat."""

from supervised.shared_neural import SharedNeuralSelection, checkpoint_epochs


class SharedRealMLPSelection(SharedNeuralSelection):
    algorithm = "RealMLP"
    report_name = "shared_realmlp"
    temporary_prefix = ".realmlp-"

    @staticmethod
    def restore_checkpoint(model, path):
        from supervised.algorithms._realmlp_backend import restore_checkpoint

        restore_checkpoint(model, path)

    @staticmethod
    def set_selected_epoch(model, epoch):
        interface = model.cv_alg_interface_
        for params in interface.fit_params:
            params["stop_epoch"] = {key: epoch for key in params["stop_epoch"]}
        interface.model.fit_params = interface.fit_params
