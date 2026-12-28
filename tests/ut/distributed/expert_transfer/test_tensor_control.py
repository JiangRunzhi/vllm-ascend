# SPDX-License-Identifier: Apache-2.0
"""Exercise the callback protocol with CPU Gloo and no device transfers."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from vllm_ascend.distributed.expert_transfer.eager_coordinator import EagerExpertCoordinator, ExpertOffloadControl
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding
from vllm_ascend.distributed.expert_transfer.global_store.types import ExpertLayerKey
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.distributed.expert_transfer.multi_card_planner import ExpertResidency
from vllm_ascend.distributed.expert_transfer.tensor_control import TensorControl


def _binding(rank, name, slots, router_weight):
    key = ExpertLayerKey("test", "backbone", name)
    return SimpleNamespace(
        layer_key=key, layer_name=name, num_slots=slots, top_k=2, num_experts=16,
        owner_layout=SimpleNamespace(ep_rank=rank, ep_size=2), topology=SimpleNamespace(tensor_parallel_size=2),
        manager=None, log_transfer_wait=True, log_callback_timing=False, balance_transfers=True,
        lrc=LRCExpertCachePolicy(1, 16, 2 * slots, 2, router_weight=router_weight),
        materialize_resident=Mock(), commit_resident=Mock(), mapping=Mock(), resident={},
    )


def _exercise(rank, fault, expected, router_weight=0.5):
    bindings = [_binding(rank, "a", 3, router_weight), _binding(rank, "b", 5, router_weight)]
    control = ExpertOffloadControl(dist.group.WORLD)
    runtime = EagerExpertCoordinator(bindings, control)
    runtime.packets = TensorControl(control, bindings)
    binding = bindings[int(fault == "layer" and rank == 1)]
    old = ExpertResidency.from_owner_shards(binding.layer_key, 16, 2, binding.num_slots)
    if rank and fault == "previous":
        old = replace(old, per_rank_experts=(old.per_rank_experts[0][::-1], old.per_rank_experts[1]))
    runtime.previous[binding.layer_name] = old
    binding.slot_to_expert = old.per_rank_experts[rank]

    def propose(*args):
        plan = LayerOffloadBinding.plan_global_expert_loads(binding, *args)
        if rank and fault == "plan":
            return replace(plan, residency=old)
        return plan

    binding.plan_global_expert_loads = propose
    ids = torch.tensor([[6, 6], [7, 5]] if rank == 0 else [[15, 4], [-9, 999]], dtype=torch.int32)
    scores = torch.tensor([[0.1, 0.9], [0.2, 0.8]], dtype=torch.float32) if router_weight else None
    if rank and fault == "routes":
        ids[0, 0] = -1
    if rank and fault == "scores":
        scores[0, 0] = float("nan")
    if rank and fault == "sequence":
        control.sequence += 1
    if rank and fault == "ready":
        binding.materialize_resident.side_effect = RuntimeError("copy failed")

    def run():
        if rank and fault == "phase":
            runtime.packets.ready(binding, None, None)
        else:
            tokens = 2 if rank and fault == "tokens" else 3
            runtime._coordinate(binding, ids, scores, tokens, False, resident_only=True, captured=True)

    with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
        if fault:
            with pytest.raises(RuntimeError, match=expected):
                run()
            assert control.failed and runtime.previous[binding.layer_name] is old
            binding.commit_resident.assert_not_called()
            binding.mapping.update_global.assert_not_called()
            if fault != "ready":
                binding.materialize_resident.assert_not_called()
            if fault not in ("ready", "plan"):
                assert binding.lrc.layer_step(0) == 0
        else:
            run()
            assert gather.call_count == 3
            assert all(call.args[1] is runtime.packets.send for call in gather.call_args_list)
            assert runtime.packets.send.dtype == torch.int32 and runtime.packets.send.device.type == "cpu"
            state = binding.lrc.layer_states[0]
            assert state.step == 3 and state.freq[6] == 2 and sum(state.freq) == 6
            assert state.router_score[6] == (float(scores[0, 1]) if router_weight else 0.0)
            assert state.last_used[15] == 3
            binding.materialize_resident.assert_called_once()
            binding.commit_resident.assert_called_once()
            binding.mapping.update_global.assert_called_once()


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        with torch.inference_mode(), patch.object(dist, "all_gather_object", side_effect=AssertionError):
            _exercise(rank, None, None)
            _exercise(rank, None, None, router_weight=0.0)
            for fault, expected in (
                ("sequence", "protocol rounds"), ("layer", "different layers"), ("phase", "protocol rounds"),
                ("previous", "committed global residency"), ("tokens", "MC2 descriptors"),
                ("scores", "finite router scores"),
                ("routes", "invalid logical expert"), ("plan", "plans disagree"), ("ready", "copy failed"),
            ):
                _exercise(rank, fault, expected)
    finally:
        dist.destroy_process_group()


def test_fixed_callback_rounds_and_collective_failures(tmp_path):
    torch.multiprocessing.start_processes(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, start_method="fork")
