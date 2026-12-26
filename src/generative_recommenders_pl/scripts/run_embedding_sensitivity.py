"""Stage 3: validate first, then exact catalogue Jacobians; never train."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from generative_recommenders_pl.models.utils.inference import logits_from_embeddings, logits_from_features
from generative_recommenders_pl.scripts.audit_robustness import features_for
from generative_recommenders_pl.scripts.embedding_sensitivity import (
    catalogue_jacobian, center_outputs, directional_errors, hidden_input_jacobian,
)

ROOT = Path(__file__).resolve().parents[3]
STEPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
DIRECTION_SEED = 42003


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protected_hashes(checkpoint):
    paths = [checkpoint]
    for directory in ("outputs/robustness/stage1", "outputs/robustness/stage2"):
        paths.extend(p for p in (ROOT/directory).rglob("*") if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def input_digest(sample):
    length = int(sample["history_lengths"])
    data = {key: sample[key][:length].tolist()
            for key in ("historical_ids", "historical_ratings", "historical_timestamps")}
    data.update(target_id=int(sample["target_ids"]), target_timestamp=int(sample["target_timestamps"]))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def csv_line_endings_match(path, expected):
    """Compare the same single-line CSV records with the other platform's EOL."""
    contents = path.read_bytes()
    lf = contents.replace(b"\r\n", b"\n")
    if b"\r" in lf or (lf != contents and lf.count(b"\n") != contents.count(b"\r\n")):
        return False
    alternate = lf if lf != contents else lf.replace(b"\n", b"\r\n")
    if hashlib.sha256(alternate).hexdigest() != expected:
        return False
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        return all(reader.line_num == number for number, _ in enumerate(reader, 1))


def verify_stage2_files(root, stage2):
    if stage2["status"] != "complete":
        raise ValueError("The Stage 2 manifest must describe a complete run")
    checkpoint = root / stage2["checkpoint"].replace("\\", "/")
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != stage2["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since Stage 2")
    input_hashes = {}
    for relative, expected in stage2["input_files_sha256"].items():
        path = root / relative
        actual = sha256(path)
        if actual != expected and (path.suffix != ".csv" or not csv_line_endings_match(path, expected)):
            raise ValueError(f"Stage 2 data changed: {relative}")
        input_hashes[relative] = actual
    return checkpoint, checkpoint_hash, input_hashes


def verify_stage2_dataset(datamodule, cohort, stage2):
    catalogue_hash = hashlib.sha256(json.dumps(datamodule.all_item_ids).encode()).hexdigest()
    if catalogue_hash != stage2["candidate_ids_sha256"]:
        raise ValueError("Candidate catalogue changed since Stage 2")
    dataset = datamodule.test_dataset
    for record in cohort:
        index = record["user_index"]
        if not 0 <= index < len(dataset):
            raise ValueError(f"Stage 2 user index {index} is absent from the dataset")
        sample = dataset[index]
        if (int(sample["user_id"]) != record["user_id"]
                or int(sample["history_lengths"]) != record["history_length"]
                or input_digest(sample) != record["input_sha256"]):
            raise ValueError(f"History at user index {index} differs from Stage 2")
    return catalogue_hash


def method_text():
    return r"""# Протокол третьего этапа: фиксируется до расчёта

$G(E,t)=C^\mathsf{T}h(E,t)\in\mathbb R^{3883}$ для одной истории.
$E\in\mathbb R^{211\times50}$ — raw embeddings из checkpoint до позиционного
препроцессора; $h\in\mathbb R^{50}$ — последнее реальное состояние после
штатного postprocessor; $C\in\mathbb R^{50\times3883}$ — фиксированные векторы
каталога в порядке all_item_ids. Это scores inference без softmax, фильтра
просмотренных и температуры train loss 0.05.

Фиксированы веса, timestamps (включая время target в позиции L), длина,
padding, позиции, остальные embeddings и кандидаты. Вход E не L2-нормируем.
Препроцессор штатно умножает E на sqrt(50) и добавляет positional embeddings.
Dropout отключён через eval(). h и кандидаты нормируются делением на
max(L2-норма, 1e-6); штатные LayerNorm и eps сохраняются.
Параметры имеют requires_grad=False; отдельный вход E требует градиент.

$J_j=\partial G/\partial e_j$ имеет размер 3883 на 50.
Центрируем по фильмам:
$\widetilde G=G-\frac{1}{3883}\sum_i G_i\mathbf1$,
$\widetilde J_j=J_j-\operatorname{mean}_{rows}(J_j)$.
Нормы входа и выхода евклидовы, без деления на sqrt(3883)
и без нормировки столбцов J. sigma_max = max при ||v||2=1 нормы Jv.
Сохраняются raw и centered J и их максимальные сингулярные числа.

Точное ускорение по цепному правилу: J_j=C^T A_j, A_j=dh/de_j.
h получаем тем же logits_from_embeddings с матрицей I_50 вместо кандидатов.
50 обычных autograd.grad дают dh/dE для всех позиций.
Независимый VJP — градиент случайной линейной комбинации настоящих logits —
сверяет факторизацию с прямым вызовом G.

Конечные разности используют полный интерфейс G:
D_h(v)=[G(E+h Delta_j(v))-G(E-h Delta_j(v))]/(2h),
где v — случайный единичный вектор, h=r||e_j||2.
Сохраняем raw/centered абсолютную L2-ошибку, относительную ошибку
||D_h-Jv||2/||Jv||2 и максимальную покомпонентную ошибку.
Направления генерируются на CPU в float64 и переносятся на GPU.
Проверяется float32 inference, затем float64 без autocast/TF32.
Float64 — вычислительная копия тех же весов; checkpoint не записывается.
Переход float32/float64 оценивается отдельно.

До полного расчёта: пользователи с минимальной, медианной и максимальной
длиной среди выбранных; distance_from_end=9,5,1,0; четыре направления;
r = 0.1,0.03,0.01,0.003,0.001,0.0003,0.0001,0.00003,0.00001.
Для каждой пары (пользователь,позиция,направление) не менее двух шагов
r<=0.01 должны дать относительную ошибку <1e-4 для raw и centered;
все числа должны быть конечны. Дополнительно FP32: минимум две ошибки
<0.05 на направлении (учёт округления). Пороги заданы до запуска.
Полный расчёт разрешён только после status=passed у validation.

Выбор: random.Random(cohort_seed).sample из сохранённых 500 пользователей,
затем сортировка user_index; допускаются истории длиной не менее десяти.
Число eligible фиксируется. Выбор пользователей и seeds записаны в manifest.
direction_seed=42003; seed конкретного пользователя = 42003+user_index.
Конечные замены ID и локальные непрерывные возмущения различаются:
равенство профилей Top-10 overlap и sigma_max не предполагается.
"""


def candidates(model, ids):
    with torch.no_grad():
        return model.negatives_sampler.normalize_embeddings(
            model.embeddings.get_item_embeddings(ids)).t().contiguous().detach()


def parity(model, dataset, cohort, candidate_t, device, dtype):
    rows, originals = [], {}
    with torch.no_grad():
        for record in cohort:
            index = record["user_index"]
            features = features_for(model, [dataset[index]], device)
            by_ids = logits_from_features(model, features._replace(past_embeddings=None), candidate_t)
            by_embeddings = logits_from_embeddings(model, features.past_embeddings,
                features.past_lengths, features.past_payloads["timestamps"], candidate_t)
            if not torch.equal(by_ids, by_embeddings):
                raise AssertionError(f"IDs/embeddings differ: {index}, {dtype}")
            rows.append(dict(user_index=index, dtype=dtype, exact_equal=True,
                             max_abs_error=float((by_ids-by_embeddings).abs().max())))
            originals[index] = by_ids.detach().cpu()
    return rows, originals


def check_derivatives(model, dataset, records, candidate_t, device, dtype):
    rows, vjps = [], []
    for record in records:
        index = record["user_index"]
        features = features_for(model, [dataset[index]], device)
        inputs = features.past_embeddings.detach()
        lengths, timestamps = features.past_lengths, features.past_payloads["timestamps"]
        function = lambda value: logits_from_embeddings(model, value, lengths, timestamps, candidate_t)[0]
        hidden_j = hidden_input_jacobian(model, inputs, lengths, timestamps)
        generator = torch.Generator(device="cpu").manual_seed(DIRECTION_SEED+index)
        directions = torch.randn(4, 50, dtype=torch.float64, generator=generator).to(inputs)
        probe = torch.randn(candidate_t.shape[1], dtype=torch.float64, generator=generator).to(inputs)
        probe /= probe.norm()
        leaf = inputs.detach().clone().requires_grad_(True)
        direct, = torch.autograd.grad((function(leaf)*probe).sum(), leaf)
        for distance in (9, 5, 1, 0):
            position = int(lengths[0])-1-distance
            jacobian = catalogue_jacobian(hidden_j, candidate_t, position)
            expected = direct[0, position]
            error = float(((jacobian.t()@probe)-expected).norm()/expected.norm().clamp_min(1e-30))
            if error > (1e-9 if dtype=="float64" else 1e-4):
                raise AssertionError(f"Factorization VJP error={error}")
            vjps.append(dict(user_index=index, dtype=dtype, distance_from_end=distance,
                             relative_l2_error=error))
            for row in directional_errors(function, inputs, position, jacobian, directions, STEPS):
                rows.append(dict(user_index=index, user_id=record["user_id"], dtype=dtype,
                                 distance_from_end=distance, position_index=position, **row))
        print(f"Finite differences {dtype}: user_index={index}", flush=True)
    return rows, vjps


def assess(rows, threshold):
    groups = {}
    for row in rows:
        key = (row["user_index"], row["distance_from_end"], row["direction_index"])
        groups.setdefault(key, []).append(row)
    finite = all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v, float))
    best_raw, best_centered, failed = [], [], []
    for key, group in groups.items():
        small = [r for r in group if r["relative_step"]<=0.01]
        best_raw.append(min(r["raw_relative_l2_error"] for r in small))
        best_centered.append(min(r["centered_relative_l2_error"] for r in small))
        good = [r for r in small if r["raw_relative_l2_error"]<threshold
                and r["centered_relative_l2_error"]<threshold]
        if len(good)<2:
            failed.append(list(key))
    return dict(passed=finite and not failed, finite=finite, threshold=threshold,
                directions_checked=len(groups), failed_directions=failed,
                worst_best_raw_relative_error=max(best_raw),
                worst_best_centered_relative_error=max(best_centered),
                median_best_centered_relative_error=float(np.median(best_centered)))


def main():
    # Required by deterministic CUDA matrix multiplication in a fresh process.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate","full"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--num-users", type=int, default=20)
    parser.add_argument("--cohort-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 10<=args.num_users<=20:
        raise ValueError("Stage 3 pilot uses 10-20 users")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if Path.cwd().resolve()!=ROOT:
        raise ValueError("Run from the repository root")
    stage2 = json.loads((ROOT/"outputs/robustness/stage2/manifest.json").read_text(encoding="utf-8"))
    checkpoint, checkpoint_hash, input_hashes = verify_stage2_files(ROOT, stage2)
    torch.manual_seed(args.cohort_seed)
    np.random.seed(args.cohort_seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT/"configs")):
        cfg = compose(config_name="eval")
    datamodule = hydra.utils.instantiate(cfg.data, _recursive_=False)
    datamodule.setup("predict")
    dataset = datamodule.test_dataset
    eligible = [r for r in stage2["cohort"] if r["history_length"]>=10]
    cohort = sorted(random.Random(args.cohort_seed).sample(eligible,args.num_users),key=lambda r:r["user_index"])
    catalogue_hash = verify_stage2_dataset(datamodule, cohort, stage2)
    model = hydra.utils.instantiate(cfg.model, datamodule=datamodule, _recursive_=False)
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"]
    if set(model.state_dict())-set(state):
        raise ValueError("Checkpoint missing model weights")
    # The project wrapper discards the return value; call its nn.Module base.
    incompatible = torch.nn.Module.load_state_dict(model,state,strict=False)
    for key, value in model.state_dict().items():
        if not torch.equal(value.cpu(),state[key].cpu()):
            raise AssertionError(f"Loaded weight differs from checkpoint: {key}")
    model.to(device).eval().requires_grad_(False)
    ids = torch.tensor(datamodule.all_item_ids,dtype=torch.long,device=device)
    protected = protected_hashes(checkpoint)
    fingerprint = dict(checkpoint_sha256=checkpoint_hash,candidate_ids_sha256=catalogue_hash,
                       cohort=cohort,cohort_seed=args.cohort_seed,direction_seed=DIRECTION_SEED,
                       relative_steps=STEPS,eligible_users=len(eligible))
    source_paths = [Path(__file__),ROOT/"src/generative_recommenders_pl/scripts/embedding_sensitivity.py",
        ROOT/"src/generative_recommenders_pl/models/utils/inference.py",
        ROOT/"src/generative_recommenders_pl/models/sequential_encoders/hstu.py",
        ROOT/"src/generative_recommenders_pl/models/utils/ops.py",
        ROOT/"src/generative_recommenders_pl/models/preprocessors/learnable_positional_embedding.py",
        ROOT/"src/generative_recommenders_pl/models/postprocessors/postprocessors.py"]
    source_hashes = {p.relative_to(ROOT).as_posix():sha256(p) for p in source_paths}
    if args.mode=="full":
        if args.validation_dir is None:
            raise ValueError("--validation-dir is required before full computation")
        validation = json.loads((args.validation_dir/"validation_summary.json").read_text(encoding="utf-8"))
        previous = json.loads((args.validation_dir/"manifest.json").read_text(encoding="utf-8"))
        if validation["status"]!="passed" or previous["fingerprint"]!=fingerprint:
            raise AssertionError("Validation did not pass for this exact protocol")
        if previous["source_files_sha256"]!=source_hashes:
            raise AssertionError("Source changed since validation; validate again")
    args.output_dir.mkdir(parents=True)
    (args.output_dir/"method.md").write_text(method_text(),encoding="utf-8")
    branch = subprocess.check_output(["git","-c",f"safe.directory={ROOT.as_posix()}","branch","--show-current"],text=True).strip()
    head = subprocess.check_output(["git","-c",f"safe.directory={ROOT.as_posix()}","rev-parse","HEAD"],text=True).strip()
    manifest = dict(status="running",mode=args.mode,fingerprint=fingerprint,cohort=cohort,
        git_head=head,git_branch=branch,checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        source_files_sha256=source_hashes,unexpected_checkpoint_keys=sorted(incompatible.unexpected_keys),
        environment=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                         cuda=torch.version.cuda,device=str(device),
                         gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None),
        input_files_sha256=input_hashes,derivative_dtype="float64",inference_dtype="float32",
        tf32=False,deterministic_algorithms=True,relative_steps=STEPS,direction_seed_formula="42003 + user_index",
        normalization="raw input; built-in L2 hidden/candidates; no temperature; Euclidean J norms",
        centering="subtract mean over all 3883 movie outputs",protected_files_before=protected)
    write_json(args.output_dir/"manifest.json",manifest)
    started = time.perf_counter()
    c32 = candidates(model,ids)
    parity_rows,logits32 = parity(model,dataset,cohort,c32,device,"float32")
    if args.mode=="validate":
        ordered = sorted(cohort,key=lambda r:(r["history_length"],r["user_index"]))
        checks = [ordered[0],ordered[len(ordered)//2],ordered[-1]]
        rows32,vjp32 = check_derivatives(model,dataset,checks,c32,device,"float32")
        write_csv(args.output_dir/"finite_differences_float32.csv",rows32)
    model.double()
    c64 = candidates(model,ids)
    more,logits64 = parity(model,dataset,cohort,c64,device,"float64")
    write_csv(args.output_dir/"inference_parity.csv",parity_rows+more)
    precision = [dict(user_index=r["user_index"],
        max_abs_error=float((logits32[r["user_index"]].double()-logits64[r["user_index"]]).abs().max()),
        relative_l2_error=float((logits32[r["user_index"]].double()-logits64[r["user_index"]]).norm()/logits64[r["user_index"]].norm()))
        for r in cohort]
    write_csv(args.output_dir/"float32_vs_float64.csv",precision)
    write_json(args.output_dir/"candidate_ids.json",datamodule.all_item_ids)
    np.save(args.output_dir/"candidate_embeddings_t.npy",c64.cpu().numpy())
    if args.mode=="validate":
        rows64,vjp64 = check_derivatives(model,dataset,checks,c64,device,"float64")
        write_csv(args.output_dir/"finite_differences.csv",rows64)
        write_csv(args.output_dir/"factorization_vjp.csv",vjp32+vjp64)
        fp32,fp64 = assess(rows32,0.05),assess(rows64,1e-4)
        passed = fp32["passed"] and fp64["passed"]
        summary = dict(status="passed" if passed else "failed",float32=fp32,float64=fp64,
                       validation_users=checks,inference_exact_all_users=True)
        write_json(args.output_dir/"validation_summary.json",summary)
        if not passed:
            raise AssertionError(f"Finite differences failed: {summary}")
    else:
        output = args.output_dir/"jacobians"
        output.mkdir()
        singular_rows = []
        for number,record in enumerate(cohort,start=1):
            features = features_for(model,[dataset[record["user_index"]]],device)
            inputs = features.past_embeddings.detach()
            length = int(features.past_lengths[0])
            hidden_j = hidden_input_jacobian(model,inputs,features.past_lengths,features.past_payloads["timestamps"])
            raw_blocks,centered_blocks,small_blocks,positions = [],[],[],[]
            for distance in range(10):
                position = length-1-distance
                jacobian = catalogue_jacobian(hidden_j,c64,position)
                centered = center_outputs(jacobian)
                raw_blocks.append(jacobian.cpu().numpy())
                centered_blocks.append(centered.cpu().numpy())
                small_blocks.append(hidden_j[:,position,:].cpu().numpy())
                positions.append(position)
                singular_rows.append(dict(user_index=record["user_index"],user_id=record["user_id"],
                    history_length=length,distance_from_end=distance,position_index=position,
                    sigma_max_raw=float(torch.linalg.svdvals(jacobian)[0]),
                    sigma_max_centered=float(torch.linalg.svdvals(centered)[0]),
                    embedding_norm=float(inputs[0,position].norm()),
                    centered_column_mean_max_abs=float(centered.mean(dim=0).abs().max())))
            np.savez_compressed(output/f'user_{record["user_index"]:04d}.npz',
                raw=np.stack(raw_blocks),centered=np.stack(centered_blocks),
                hidden_jacobian=np.stack(small_blocks),position_indices=np.array(positions),distance_from_end=np.arange(10))
            print(f"Jacobians {number}/{len(cohort)}; user_index={record['user_index']}; elapsed={time.perf_counter()-started:.1f}s",flush=True)
        write_csv(args.output_dir/"singular_values.csv",singular_rows)
        manifest["validation_directory"] = args.validation_dir.as_posix()
        manifest["validation_summary_sha256"] = sha256(args.validation_dir/"validation_summary.json")
    if protected_hashes(checkpoint)!=protected:
        raise AssertionError("Checkpoint or previous-stage artifacts changed")
    manifest.update(status="complete",elapsed_seconds=time.perf_counter()-started,protected_files_unchanged=True,
        output_files_sha256={p.relative_to(args.output_dir).as_posix():sha256(p)
            for p in args.output_dir.rglob("*") if p.is_file() and p.name!="manifest.json"})
    write_json(args.output_dir/"manifest.json",manifest)
    print(f"Completed {args.mode}: {manifest['elapsed_seconds']:.1f}s; old results unchanged",flush=True)


if __name__=="__main__":
    main()
