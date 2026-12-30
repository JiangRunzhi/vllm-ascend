# SPDX-License-Identifier: Apache-2.0
"""Explicit target-to-draft auxiliary-state basis recovery for rotated targets."""

import json
from pathlib import Path

import torch

MAX_BASIS_ORTHOGONALITY_ERROR = 0.03
MAX_RELATIVE_EMBEDDING_ERROR = 0.01

BASIS_TRAIN_START = 1024
BASIS_TRAIN_ROWS = 8192
BASIS_VALIDATION_START = 20000
BASIS_VALIDATION_ROWS = 512


def _embedding_rows(root, start, count, hidden_size):
    from safetensors import safe_open

    root = Path(root)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        index_path = root / "quant_model_weights.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"DSpark basis source is not a sharded checkpoint: {root}")
    index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    names = [name for name in ("embed.weight", "model.embed_tokens.weight") if name in index]
    if len(names) != 1:
        raise ValueError(f"Checkpoint must identify exactly one token embedding: {root}")
    shard = (root / index[names[0]]).resolve(strict=True)
    if not shard.is_relative_to(root.resolve()):
        raise ValueError("Embedding shard must be inside its checkpoint")
    with safe_open(shard, framework="pt", device="cpu") as weights:
        view = weights.get_slice(names[0])
        shape = view.get_shape()
        if len(shape) != 2 or shape[1] != hidden_size:
            raise ValueError("Embedding width must match the draft hidden size")
        if start < 0 or count < 1 or start + count > shape[0]:
            raise ValueError("Embedding sample is outside the checkpoint vocabulary")
        return view[start : start + count].float()


def compute_draft_basis_inverse(target_model, draft_model, hidden_size, *, device, dtype):
    """Fit target = original @ basis from the two checkpoints and return basis.T."""
    with torch.device("cpu"):
        source = _embedding_rows(draft_model, BASIS_TRAIN_START, BASIS_TRAIN_ROWS, hidden_size)
        target = _embedding_rows(target_model, BASIS_TRAIN_START, BASIS_TRAIN_ROWS, hidden_size)
        held_source = _embedding_rows(draft_model, BASIS_VALIDATION_START, BASIS_VALIDATION_ROWS, hidden_size)
        held_target = _embedding_rows(target_model, BASIS_VALIDATION_START, BASIS_VALIDATION_ROWS, hidden_size)
        if source.shape != target.shape or not source.shape[0] >= hidden_size:
            raise ValueError("Training embeddings must share [rows>=hidden,hidden] geometry")
        if held_source.shape != held_target.shape or held_source.shape[1] != hidden_size:
            raise ValueError("Held-out embeddings must share the training hidden width")
        values = (source, target, held_source, held_target)
        if not all(bool(torch.isfinite(v).all()) for v in values):
            raise ValueError("Embedding samples must be finite")
        basis = torch.linalg.solve(source.T @ source, source.T @ target)
        residual = held_source @ basis - held_target
        orthogonality = basis.T @ basis - torch.eye(hidden_size, device="cpu")
        relative = float(residual.square().mean().sqrt() / held_target.square().mean().sqrt())
        error = float(orthogonality.abs().max())
        if not bool(torch.isfinite(basis).all()) or not relative < MAX_RELATIVE_EMBEDDING_ERROR:
            raise ValueError(f"In-code DSpark basis failed held-out check: relative_rmse={relative}")
        if not error < MAX_BASIS_ORTHOGONALITY_ERROR:
            raise ValueError(f"In-code DSpark basis failed orthogonality check: max_abs={error}")
        from vllm.logger import logger

        logger.info(
            "DSPARK_BASIS_FIT relative_rmse=%.6f orthogonality_max_abs=%.6f hidden_size=%d",
            relative,
            error,
            hidden_size,
        )
        return basis.T.contiguous().to(device=device, dtype=dtype)


def load_draft_basis_inverse(path, hidden_size, *, device, dtype):
    """Load Q where target embeddings = original embeddings @ Q."""
    from safetensors.torch import load_file

    if not isinstance(path, str) or not Path(path).is_absolute() or not Path(path).is_file():
        raise ValueError("dspark_draft_basis requires an existing absolute safetensors path")
    fields = load_file(path, device="cpu")
    if set(fields) != {"basis"}:
        raise ValueError("DSpark basis file must contain only the original-to-target 'basis' matrix")
    basis = fields["basis"]
    if basis.shape != (hidden_size, hidden_size) or not basis.is_floating_point():
        raise ValueError("DSpark basis must be a floating hidden_size by hidden_size matrix")
    basis = basis.float()
    if not bool(torch.isfinite(basis).all()):
        raise ValueError("DSpark basis must be finite")
    error = (basis.T @ basis - torch.eye(hidden_size, device="cpu", dtype=torch.float32)).abs().max()
    if float(error) > MAX_BASIS_ORTHOGONALITY_ERROR:
        raise ValueError("DSpark basis must be orthogonal within the documented tolerance")
    return basis.T.contiguous().to(device=device, dtype=dtype)


def recover_draft_auxiliary_states(aux, inverse):
    """Recover each concatenated target-layer vector independently."""
    if inverse is None or not aux.numel():
        return aux
    width = inverse.shape[0]
    if aux.ndim != 2 or aux.shape[1] % width:
        raise ValueError("DSpark auxiliary width must contain complete hidden-size vectors")
    return (aux.reshape(-1, width) @ inverse).reshape(aux.shape)
