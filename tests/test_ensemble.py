from types import SimpleNamespace

import pytest
import torch

from solarsight.analysis.diagnostics import MeanProbability, ensemble


class Constant(torch.nn.Module):
    def __init__(self, logit: float):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((x.shape[0], 1, *x.shape[2:]), self.logit)


def run(logit, threshold, features=("coronal_hole",), size=1024):
    return SimpleNamespace(model=Constant(logit), thresholds={"coronal_hole": threshold},
                           data_config=SimpleNamespace(features=list(features), image_size=size),
                           run_dir=f"runs/{logit}")


def test_mean_probability_returns_mean_of_member_probabilities():
    x = torch.zeros(2, 3, 4, 4)
    model = MeanProbability([Constant(0.0), Constant(2.0), Constant(-1.0)])
    expected = torch.sigmoid(torch.tensor([0.0, 2.0, -1.0])).mean()
    assert torch.allclose(torch.sigmoid(model(x)), expected.expand(2, 1, 4, 4), atol=1e-6)


def test_ensemble_thresholds_and_single_run():
    model, thresholds = ensemble([run(0.0, 0.4), run(1.0, 0.5)])
    assert isinstance(model, MeanProbability)
    assert thresholds == {"coronal_hole": pytest.approx(0.45)}
    single = run(0.0, 0.3)
    model, thresholds = ensemble([single])
    assert model is single.model and thresholds == {"coronal_hole": 0.3}


def test_ensemble_rejects_mismatched_runs():
    with pytest.raises(ValueError):
        ensemble([run(0.0, 0.4), run(0.0, 0.4, size=512)])
