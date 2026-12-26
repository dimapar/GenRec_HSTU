"""Small checks of the metrics used in the Stage 4 tables."""

import pytest
import torch

from generative_recommenders_pl.scripts.jacobian_predictivity import change_metrics


def test_error_is_relative_to_actual_change():
    actual = torch.tensor([5., -5.], dtype=torch.float64)
    predicted = torch.tensor([4., -4.], dtype=torch.float64)
    row = change_metrics(actual, predicted)
    assert row["relative_l2_error"] == pytest.approx(0.2)
    assert row["cosine_similarity"] == pytest.approx(1.0)


def test_zero_change_has_no_relative_error_or_angle():
    row = change_metrics(torch.zeros(2), torch.zeros(2))
    assert row["relative_l2_error"] is None
    assert row["cosine_similarity"] is None
