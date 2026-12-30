# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from vllm_ascend.models.deepseek_v4.draft_basis import (
    compute_draft_basis_inverse,
    recover_draft_auxiliary_states,
)


class TestDSparkDraftBasis(unittest.TestCase):
    def test_fit_and_recover_auxiliary_states(self):
        rows = torch.arange(1, 20513, dtype=torch.float32)
        source = torch.stack((rows, (rows % 97) * 0.5), dim=1)
        basis = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        target = source @ basis

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            draft_root = root / "draft"
            target_root = root / "target"
            draft_root.mkdir()
            target_root.mkdir()
            for checkpoint_root, values in ((draft_root, source), (target_root, target)):
                save_file({"model.embed_tokens.weight": values}, str(checkpoint_root / "weights.safetensors"))
                (checkpoint_root / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.embed_tokens.weight": "weights.safetensors"}})
                )

            inverse = compute_draft_basis_inverse(
                str(target_root), str(draft_root), 2, device=torch.device("cpu"), dtype=torch.float32
            )

        torch.testing.assert_close(inverse, basis.T)
        aux = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        expected = (aux.reshape(-1, 2) @ basis.T).reshape(aux.shape)
        torch.testing.assert_close(recover_draft_auxiliary_states(aux, inverse), expected)

    def test_recovery_passthrough(self):
        empty = torch.empty((0, 4))
        self.assertIs(recover_draft_auxiliary_states(empty, None), empty)
        source = torch.randn(3, 4)
        self.assertIs(recover_draft_auxiliary_states(source, None), source)
        with self.assertRaises(ValueError):
            recover_draft_auxiliary_states(source, torch.eye(3))
