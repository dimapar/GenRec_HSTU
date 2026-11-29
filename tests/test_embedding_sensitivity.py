"""Independent derivative checks on a small, real HSTU encoder."""
from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir

from generative_recommenders_pl.models.utils.inference import logits_from_embeddings
from generative_recommenders_pl.scripts.audit_robustness import features_for
from generative_recommenders_pl.scripts.embedding_sensitivity import (
    catalogue_jacobian, center_outputs, directional_errors, hidden_input_jacobian,
)


@pytest.fixture(scope="module")
def tiny_problem():
    torch.manual_seed(289)
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name="eval", overrides=[
            "data.max_sequence_length=4", "model.gr_output_length=1",
            "model.item_embedding_dim=4",
            "data.data_preprocessor.expected_max_item_id=12",
        ])
    dm = SimpleNamespace(all_item_ids=list(range(1, 13)), max_item_id=12,
                         max_sequence_length=4)
    model = hydra.utils.instantiate(cfg.model, datamodule=dm, _recursive_=False)
    model.double().eval().requires_grad_(False)
    sample = {
        "user_id": 1, "history_lengths": 3,
        "historical_ids": torch.tensor([1, 2, 3, 0]),
        "historical_ratings": torch.tensor([4, 4, 4, 0]),
        "historical_timestamps": torch.tensor([1000, 1100, 1400, 0]),
        "target_ids": 4, "target_ratings": 5, "target_timestamps": 2000,
    }
    features = features_for(model, [sample], torch.device("cpu"))
    with torch.no_grad():
        candidates = model.negatives_sampler.normalize_embeddings(
            model.embeddings.get_item_embeddings(torch.arange(1, 13))
        ).t().contiguous()
    embeddings = features.past_embeddings.detach()
    lengths = features.past_lengths
    timestamps = features.past_payloads["timestamps"]

    def function(inputs):
        return logits_from_embeddings(model, inputs, lengths, timestamps, candidates)[0]

    hidden = hidden_input_jacobian(model, embeddings, lengths, timestamps)
    # Differentiate every catalogue output directly. This does not reuse the
    # identity-candidate factorization or its chain-rule multiplication.
    direct = torch.autograd.functional.jacobian(function, embeddings)[:, 0]
    return model, embeddings, lengths, timestamps, candidates, function, hidden, direct


@pytest.mark.parametrize("position", [0, 1, 2])
def test_factorized_catalogue_jacobian_matches_direct_autograd(tiny_problem, position):
    _, embeddings, _, _, candidates, _, hidden, direct = tiny_problem
    factorized = catalogue_jacobian(hidden, candidates, position)
    assert factorized.shape == (12, 4)
    torch.testing.assert_close(factorized, direct[:, position], rtol=1e-10, atol=1e-10)
    # A position-specific perturbation must leave the original input untouched.
    assert not embeddings.requires_grad


def test_centered_jacobian_matches_direct_centered_output_derivative(tiny_problem):
    _, embeddings, _, _, candidates, function, hidden, _ = tiny_problem
    direct = torch.autograd.functional.jacobian(
        lambda inputs: center_outputs(function(inputs)), embeddings,
    )[:, 0]
    for position in range(3):
        centered = center_outputs(catalogue_jacobian(hidden, candidates, position))
        torch.testing.assert_close(centered, direct[:, position], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(centered.mean(dim=0), torch.zeros(4, dtype=torch.float64),
                                   rtol=0, atol=1e-12)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_real_hstu_directional_derivatives_agree_with_central_differences(tiny_problem, position):
    _, embeddings, _, _, candidates, function, hidden, _ = tiny_problem
    generator = torch.Generator().manual_seed(918 + position)
    directions = torch.randn((3, 4), dtype=torch.float64, generator=generator)
    rows = directional_errors(
        function, embeddings, position,
        catalogue_jacobian(hidden, candidates, position), directions,
        [1e-2, 1e-3, 1e-4, 1e-5],
    )
    assert len(rows) == 12
    for direction_index in range(3):
        selected = [row for row in rows if row["direction_index"] == direction_index]
        for kind in ("raw", "centered"):
            assert min(row[kind + "_relative_l2_error"] for row in selected) < 1e-6
            assert all(row[kind + "_derivative_l2_norm"] > 0 for row in selected)
    assert all(row["absolute_step"] > 0 for row in rows)


def test_unused_padding_has_zero_input_derivative(tiny_problem):
    _, _, lengths, _, _, _, hidden, direct = tiny_problem
    length = int(lengths[0])
    assert torch.count_nonzero(hidden[:, length:]) == 0
    assert torch.count_nonzero(direct[:, length:]) == 0


def test_centering_removes_input_dependent_common_logit_shift():
    weights = torch.tensor([[1., 2.], [-3., 4.], [5., -6.]], dtype=torch.float64)
    common = torch.tensor([7., -8.], dtype=torch.float64)
    point = torch.tensor([0.2, -0.3], dtype=torch.float64)
    plain = lambda x: weights @ x
    shifted = lambda x: plain(x) + common @ x
    torch.testing.assert_close(center_outputs(plain(point)), center_outputs(shifted(point)))
    first = torch.autograd.functional.jacobian(lambda x: center_outputs(plain(x)), point)
    second = torch.autograd.functional.jacobian(lambda x: center_outputs(shifted(x)), point)
    torch.testing.assert_close(first, second, rtol=0, atol=1e-14)
    # Centering is an orthogonal projection and cannot increase the operator norm.
    assert torch.linalg.svdvals(first)[0] <= torch.linalg.svdvals(weights)[0] + 1e-12
