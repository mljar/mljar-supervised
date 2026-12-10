from types import SimpleNamespace

import numpy as np
import pytest

from supervised.exceptions import AutoMLException
from supervised.shared_tabm import SharedTabMSelection
from supervised.utils.metric import Metric


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('corrupt', [False, True])
def test_reload_compares_on_cpu_and_rejects_changed_predictions(tmp_path, device, corrupt):
    class Learner:
        def __init__(self):
            self.device = device
            self.backend_device = device
            self.model = SimpleNamespace(to=self.move)
            self.loaded = True
            self.weight = 2.

        def move(self, device):
            self.backend_device = device

        def predict(self, X):
            if not self.loaded:
                self.move('cpu')
                self.device = 'cpu'
                self.weight = self.saved_weight
                self.loaded = True
            assert self.backend_device == self.device == 'cpu'
            return X * self.weight

        def save(self, path):
            self.saved_weight = self.weight + (1. if corrupt else 0.)

        def unload(self):
            self.loaded = False

    selector = SharedTabMSelection(tmp_path, Metric({'name': 'rmse'}))
    learner = Learner()
    prep = SimpleNamespace(inverse_scale_target=lambda y: y)
    try:
        if corrupt:
            with pytest.raises(AutoMLException, match='changed after reload on CPU'):
                selector._save_verified_checkpoint(learner, tmp_path/'copy.tabm', prep, np.array([1., 2.]))
        else:
            prediction = selector._save_verified_checkpoint(learner, tmp_path/'copy.tabm', prep, np.array([1., 2.]))
            np.testing.assert_array_equal(prediction, [2., 4.])
    finally:
        selector.close()
