"""Exact input Jacobians through the existing differentiable inference API."""
import torch
from generative_recommenders_pl.models.utils.inference import logits_from_embeddings


def center_outputs(values):
    """Center the movie dimension of logits [C] or Jacobians [C,D]."""
    return values - values.mean(dim=0, keepdim=True)


def hidden_input_jacobian(model, embeddings, lengths, timestamps):
    """Return dh/dE [D,N,D]; identity candidates expose the unchanged h(E)."""
    if embeddings.shape[0] != 1:
        raise ValueError("Use one history at a time")
    inputs = embeddings.detach().clone().requires_grad_(True)
    dim = inputs.shape[-1]
    identity = torch.eye(dim, dtype=inputs.dtype, device=inputs.device)
    hidden = logits_from_embeddings(model, inputs, lengths, timestamps, identity)[0]
    rows = []
    for k in range(dim):
        gradient, = torch.autograd.grad(hidden[k], inputs, retain_graph=k < dim - 1)
        rows.append(gradient[0].detach())
    return torch.stack(rows)


def catalogue_jacobian(hidden_jacobian, candidates_t, position):
    """Chain rule: [C,D] @ [D,D], without approximation."""
    return candidates_t.t() @ hidden_jacobian[:, position, :]


def directional_errors(function, embeddings, position, jacobian, directions, relative_steps):
    """Central differences; h = relative_step * ||e_j||, ||v|| = 1."""
    norm = float(embeddings[0, position].norm())
    if norm == 0:
        raise ValueError("Cannot use a relative step at a zero embedding")
    rows = []
    tiny = torch.finfo(embeddings.dtype).tiny
    for direction_index, direction in enumerate(directions):
        direction = direction / direction.norm()
        analytical = jacobian @ direction
        analytical_centered = center_outputs(analytical)
        for relative_step in relative_steps:
            step = relative_step * norm
            delta = torch.zeros_like(embeddings)
            delta[0, position] = step * direction
            with torch.no_grad():
                numerical = (function(embeddings + delta) - function(embeddings - delta)) / (2 * step)
            numerical_centered = center_outputs(numerical)
            row = dict(direction_index=direction_index, relative_step=relative_step,
                       absolute_step=step, embedding_norm=norm)
            for name, expected, actual in (
                ("raw", analytical, numerical),
                ("centered", analytical_centered, numerical_centered),
            ):
                difference = actual - expected
                row[name + "_derivative_l2_norm"] = float(expected.norm())
                row[name + "_absolute_l2_error"] = float(difference.norm())
                row[name + "_relative_l2_error"] = float(
                    difference.norm() / torch.clamp(expected.norm(), min=tiny))
                row[name + "_max_abs_error"] = float(difference.abs().max())
            rows.append(row)
    return rows
