"""Stage 4: direct Jacobian calculations for the three requested experiments."""

import argparse
import csv
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir

from generative_recommenders_pl.models.utils.inference import logits_from_embeddings, logits_from_features
from generative_recommenders_pl.scripts.audit_robustness import features_for
from generative_recommenders_pl.scripts.embedding_sensitivity import center_outputs, hidden_input_jacobian
from generative_recommenders_pl.scripts.jacobian_predictivity import change_metrics
from generative_recommenders_pl.scripts.run_embedding_sensitivity import (
    sha256, verify_stage2_dataset, verify_stage2_files,
)

ROOT = Path(__file__).resolve().parents[3]
SEED = 42
REPLACEMENT_REPEATS = 5
RANDOM_DIRECTIONS = 5
TOP_K = 10


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_derivative(function, embeddings, jacobian, position):
    """One direction at one position, using two central-difference steps."""
    generator = torch.Generator().manual_seed(SEED)
    direction = torch.randn(embeddings.shape[-1], generator=generator, dtype=torch.float64).to(embeddings)
    direction /= direction.norm()
    expected = jacobian @ direction
    rows = []
    for relative_step in (0.001, 0.0001):
        step = relative_step * float(embeddings[0, position].norm())
        delta = torch.zeros_like(embeddings)
        delta[0, position] = step * direction
        with torch.no_grad():
            numerical = center_outputs((function(embeddings + delta) - function(embeddings - delta)) / (2 * step))
        error = float((numerical - expected).norm() / expected.norm().clamp_min(1e-30))
        rows.append(dict(relative_step=relative_step, relative_l2_error=error))
    if not all(row["relative_l2_error"] < 1e-4 for row in rows):
        raise AssertionError(f"Derivative check failed: {rows}")
    return rows


def run_user(model, sample, record, candidate_t, candidate_ids, results, first_user):
    features = features_for(model, [sample], candidate_t.device)
    inputs = features.past_embeddings.detach()
    lengths, timestamps = features.past_lengths, features.past_payloads["timestamps"]
    length = int(lengths[0])
    function = lambda value: logits_from_embeddings(model, value, lengths, timestamps, candidate_t)[0]
    with torch.no_grad():
        baseline = function(inputs)
        if first_user:
            by_ids = logits_from_features(model, features._replace(past_embeddings=None), candidate_t)[0]
            torch.testing.assert_close(baseline, by_ids, rtol=0, atol=0)

    # A_j is required by the task; the existing autograd helper returns all positions.
    hidden_jacobian = hidden_input_jacobian(model, inputs, lengths, timestamps)
    base = dict(user_index=record["user_index"], user_id=int(sample["user_id"]), history_length=length)
    tail_jacobians, leading_vectors = {}, {}
    derivative_check = None
    for distance in range(length):
        position = length - 1 - distance
        internal = hidden_jacobian[:, position, :]
        jacobian = center_outputs(candidate_t.t() @ internal)
        if distance < 10:
            tail_jacobians[distance] = jacobian
        if distance < 2:
            # Direct SVD of the full [3883,50] centered output Jacobian.
            _, values, right_vectors = torch.linalg.svd(jacobian, full_matrices=False)
            vectors = right_vectors[:TOP_K].clone()
            for rank, vector in enumerate(vectors):
                # The sign of a singular vector is arbitrary; use one fixed convention.
                if vector[vector.abs().argmax()] < 0:
                    vector.neg_()
                results["spectra"].append(dict(**base, position_index=position, distance_from_end=distance,
                    rank=rank+1, singular_value=float(values[rank])))
                for coordinate, value in enumerate(vector.tolist()):
                    results["right_singular_vectors"].append(dict(user_index=record["user_index"],
                        distance_from_end=distance, rank=rank+1, coordinate=coordinate, value=value))
            leading_vectors[distance] = vectors[0]
            output_norm = float(values[0])
        else:
            output_norm = float(torch.linalg.matrix_norm(jacobian, ord=2))
        results["sensitivity_by_position"].append(dict(**base, position_index=position,
            distance_from_end=distance, sigma_hidden=float(torch.linalg.matrix_norm(internal, ord=2)),
            sigma_centered=output_norm))
        if first_user and distance == 0:
            derivative_check = check_derivative(function, inputs, jacobian, position)

    def response(position, delta):
        changed = inputs.clone()
        changed[0, position] += delta
        with torch.no_grad():
            actual = center_outputs(function(changed) - baseline)
        predicted = tail_jacobians[length-1-position] @ delta
        return change_metrics(actual, predicted)

    forbidden = set(sample["historical_ids"][:length].tolist()) | {int(sample["target_ids"])}
    pool = [item for item in candidate_ids if item not in forbidden]
    for distance in range(10):
        position = length - 1 - distance
        for repetition in range(REPLACEMENT_REPEATS):
            seed = SEED + record["user_index"]*1009 + position*31 + repetition
            generator = torch.Generator().manual_seed(seed)
            replacement_id = pool[int(torch.randint(len(pool), (1,), generator=generator))]
            replacement = model.embeddings.get_item_embeddings(torch.tensor(replacement_id, device=inputs.device))
            delta = replacement - inputs[0, position]
            results["replacements"].append(dict(**base, position_index=position, distance_from_end=distance,
                repetition=repetition, original_item_id=int(sample["historical_ids"][position]),
                replacement_item_id=replacement_id, delta_embedding_norm=float(delta.norm()),
                **response(position, delta)))

    for distance in (0, 1):
        position = length - 1 - distance
        generator = torch.Generator().manual_seed(42004 + 1009*record["user_index"] + 31*distance)
        for direction_index in range(RANDOM_DIRECTIONS + 1):
            if direction_index == 0:
                direction = leading_vectors[distance]
            else:
                direction = torch.randn(inputs.shape[-1], generator=generator, dtype=torch.float64).to(inputs)
                direction /= direction.norm()
            # Literal unit perturbations: ||delta e_j||_2 = 1 for both kinds.
            results["direction_responses"].append(dict(**base, position_index=position, distance_from_end=distance,
                direction_kind="top_singular" if direction_index == 0 else "random",
                direction_index=direction_index-1, perturbation_norm=float(direction.norm()),
                **response(position, direction)))
    return derivative_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-users", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/robustness/stage4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")

    stage2_path = ROOT / "outputs/robustness/stage2/manifest.json"
    stage2_bytes = stage2_path.read_bytes()
    stage2 = json.loads(stage2_bytes)
    checkpoint, checkpoint_hash, input_hashes = verify_stage2_files(ROOT, stage2)
    eligible = [r for r in stage2["cohort"] if r["history_length"] >= 10]
    if not 1 <= args.num_users <= len(eligible):
        parser.error(f"num-users must be between 1 and {len(eligible)}")
    cohort = sorted(random.Random(SEED).sample(eligible, args.num_users), key=lambda r: r["user_index"])
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT/"configs")):
        cfg = compose(config_name="eval")
    datamodule = hydra.utils.instantiate(cfg.data, _recursive_=False)
    datamodule.setup("predict")
    catalogue_hash = verify_stage2_dataset(datamodule, cohort, stage2)
    model = hydra.utils.instantiate(cfg.model, datamodule=datamodule, _recursive_=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    missing = set(model.state_dict()) - set(state)
    if missing:
        raise ValueError(f"Missing checkpoint weights: {sorted(missing)}")
    # The project loader keeps catalogue ID buffers initialized from the data.
    model.load_state_dict(state)
    device = torch.device(args.device)
    model.to(device).double().eval().requires_grad_(False)
    ids = torch.tensor(datamodule.all_item_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        candidate_t = model.negatives_sampler.normalize_embeddings(model.embeddings.get_item_embeddings(ids)).t()

    source_dir = ROOT / "src/generative_recommenders_pl"
    sources = (
        Path(__file__).resolve(),
        source_dir / "scripts/jacobian_predictivity.py",
        source_dir / "scripts/embedding_sensitivity.py",
        source_dir / "scripts/run_embedding_sensitivity.py",
        source_dir / "scripts/audit_robustness.py",
        source_dir / "data/reco_dataset.py",
        source_dir / "models/generative_recommenders.py",
        source_dir / "models/negatives_samples/negative_sampler.py",
        source_dir / "models/postprocessors/postprocessors.py",
        source_dir / "models/preprocessors/learnable_positional_embedding.py",
        source_dir / "models/utils/inference.py",
        source_dir / "models/utils/features.py",
        source_dir / "models/utils/ops.py",
        source_dir / "models/sequential_encoders/hstu.py",
        ROOT / "configs/eval.yaml",
        ROOT / "configs/data/ml-1m.yaml",
        ROOT / "configs/model/hstu.yaml",
    )
    info = dict(status="running", checkpoint=stage2["checkpoint"].replace("\\", "/"), num_users=args.num_users,
        cohort_seed=SEED, replacement_repeats=REPLACEMENT_REPEATS,
        replacement_seed="42 + 1009*user_index + 31*position_index + repetition",
        random_directions=RANDOM_DIRECTIONS, direction_seed="42004 + 1009*user_index + 31*distance_from_end",
        perturbation_norm=1.0, top_k=TOP_K, dtype="float64", device=str(device),
        output="catalogue-centered logits", svd="direct torch.linalg.svd of centered J",
        checkpoint_sha256=checkpoint_hash, input_files_sha256=input_hashes,
        stage2_manifest_sha256=hashlib.sha256(stage2_bytes).hexdigest(),
        candidate_ids_sha256=catalogue_hash,
        source_files_sha256={path.relative_to(ROOT).as_posix(): sha256(path) for path in sources},
        environment=dict(python=platform.python_version(), torch=str(torch.__version__),
            numpy=version("numpy"), pandas=version("pandas"), cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
        cohort=cohort)
    args.output_dir.mkdir(parents=True)
    info_path = args.output_dir/"run.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    results = {name: [] for name in ("replacements", "direction_responses", "spectra",
                                    "right_singular_vectors", "sensitivity_by_position")}
    for number, record in enumerate(cohort, 1):
        check = run_user(model, datamodule.test_dataset[record["user_index"]], record, candidate_t,
                         datamodule.all_item_ids, results, first_user=number == 1)
        if number == 1:
            info["derivative_check"] = dict(user_index=record["user_index"], distance_from_end=0, results=check)
        print(f"Stage 4: {number}/{len(cohort)} users; user_index={record['user_index']}", flush=True)
    for name, rows in results.items():
        write_csv(args.output_dir/f"{name}.csv", rows)
    info.update(status="complete", row_counts={name: len(rows) for name, rows in results.items()})
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Stage 4 calculation complete", flush=True)


if __name__ == "__main__":
    main()
