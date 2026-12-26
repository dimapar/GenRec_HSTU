"""Checks of Stage 4 metrics and input reproducibility."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from generative_recommenders_pl.scripts.jacobian_predictivity import change_metrics
from generative_recommenders_pl.scripts.run_embedding_sensitivity import (
    input_digest,
    verify_stage2_dataset,
    verify_stage2_files,
)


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


@pytest.mark.parametrize("historical_eol", [b"\n", b"\r\n"])
def test_stage2_files_accept_only_unchanged_csv_records(tmp_path, historical_eol):
    rows = (b"user_id,sequence", b'1,"42,43"', b"")
    current_eol = b"\r\n" if historical_eol == b"\n" else b"\n"
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"fixed model")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    data = tmp_path / "history.csv"
    current = current_eol.join(rows)
    data.write_bytes(current)
    stage2 = {
        "status": "complete",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_hash,
        "input_files_sha256": {
            data.name: hashlib.sha256(historical_eol.join(rows)).hexdigest(),
        },
    }

    assert verify_stage2_files(tmp_path, stage2) == (
        checkpoint, checkpoint_hash, {data.name: hashlib.sha256(current).hexdigest()},
    )
    data.write_bytes(current.replace(b"42", b"44"))
    with pytest.raises(ValueError, match="Stage 2 data changed"):
        verify_stage2_files(tmp_path, stage2)
    data.write_bytes(current)
    checkpoint.write_bytes(b"different model")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        verify_stage2_files(tmp_path, stage2)


def test_stage2_dataset_rejects_reordered_catalogue_and_changed_history():
    sample = {
        "user_id": 1,
        "history_lengths": 2,
        "historical_ids": torch.tensor([42, 43]),
        "historical_ratings": torch.tensor([4, 5]),
        "historical_timestamps": torch.tensor([10, 11]),
        "target_ids": 44,
        "target_timestamps": 12,
    }
    stage2_cohort = [
        {"user_index": 0, "user_id": 1, "history_length": 2, "input_sha256": input_digest(sample)},
    ]
    catalogue = [42, 43, 44]
    catalogue_hash = hashlib.sha256(json.dumps(catalogue).encode()).hexdigest()
    stage2 = {"candidate_ids_sha256": catalogue_hash}
    datamodule = SimpleNamespace(all_item_ids=catalogue, test_dataset=[sample])
    assert verify_stage2_dataset(datamodule, stage2_cohort, stage2) == catalogue_hash

    datamodule.all_item_ids = list(reversed(catalogue))
    with pytest.raises(ValueError, match="Candidate catalogue changed"):
        verify_stage2_dataset(datamodule, stage2_cohort, stage2)
    datamodule.all_item_ids = catalogue
    sample["historical_ratings"][1] = 4
    with pytest.raises(ValueError, match="History at user index 0 differs"):
        verify_stage2_dataset(datamodule, stage2_cohort, stage2)
