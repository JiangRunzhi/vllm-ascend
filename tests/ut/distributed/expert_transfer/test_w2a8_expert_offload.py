# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer import w2a8_expert_offload as offload
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.distributed.expert_transfer.w2a8_expert_offload import (
    W2A8BankLayout,
    W2A8FullExpertPool,
    W2A8HostBank,
    W2A8HostField,
    W2A8LayerOffloadBinding,
)
from vllm_ascend.quantization.methods.w2a8.w2a8 import W2A8LayerSpec, W2A8ProjectionSpec
from vllm_ascend.quantization.quant_type import QuantType


def make_spec():
    return W2A8LayerSpec(
        0,
        (0, 1, 2),
        {"gate_up": W2A8ProjectionSpec(128, 64), "down": W2A8ProjectionSpec(64, 64)},
        {"gate_up": {0: "w2", 1: "w2", 2: "mxfp4"}, "down": {0: "w2", 1: "mxfp4", 2: "mxfp4"}},
    )


def make_native_layer(spec):
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(swiglu_limit=10.0)
    names = []
    for kind, prefix in (("gate_up", "w13"), ("down", "w2")):
        projection_spec = spec.specs[kind]
        rows, columns = projection_spec.rows, projection_spec.columns
        for quant_type in ("w2", "mxfp4"):
            count = sum(value == quant_type for value in spec.quant_types[kind].values())
            if quant_type == "w2":
                fields = {
                    "packed_indices": torch.zeros((count, rows // 32, columns // 16, 16, 8), dtype=torch.uint8),
                    "codebooks": torch.zeros((count, rows // 32, columns // 32, 32), dtype=torch.uint8),
                    "out_dim_scale": torch.full((count, rows), 0x3F800000, dtype=torch.int64),
                }
            else:
                fields = {
                    "weight": torch.zeros((count, rows, columns // 2), dtype=torch.uint8),
                    "weight_scale": torch.zeros((count, rows, columns // 32), dtype=torch.uint8),
                }
            for field, value in fields.items():
                name = f"{prefix}_{field}"
                names.append(name)
                setattr(layer, name, value)
    return layer, names


def make_bank(layout, seed=0):
    spec = make_spec()
    fields = {}
    for name, field in layout.fields.items():
        if field.total_bytes == 0:
            fields[name] = None
            continue
        value = torch.arange(seed, seed + field.total_bytes, dtype=torch.int32).to(torch.uint8)
        if name.endswith("row_scale"):
            rows = spec.specs["gate_up" if name.startswith("gate") else "down"].rows
            value = value.reshape(-1, rows)
        fields[name] = value.contiguous()
    return {"expert_ids": layout.expert_ids, "fields": fields}


def test_chunked_host_field_preserves_offset_copies():
    source = torch.arange(37, dtype=torch.uint8)
    field = W2A8HostField(source, pin_memory=False, chunk_bytes=8)
    destination = torch.zeros(19, dtype=torch.uint8)

    field.copy_to(destination, source_offset=7)

    assert [chunk.numel() for chunk in field.chunks] == [8, 8, 8, 8, 5]
    torch.testing.assert_close(destination, source[7:26])


def test_mixed_precision_bank_sizes_match_native_packing():
    layout = W2A8BankLayout.from_spec(make_spec(), (0, 1, 2))
    assert {name: field.sizes for name, field in layout.fields.items()} == {
        "gate_weight": (2048, 2048, 4096),
        "gate_table": (256, 256, 0),
        "gate_row_scale": (1024, 1024, 256),
        "down_weight": (1024, 2048, 2048),
        "down_table": (128, 0, 0),
        "down_row_scale": (512, 128, 128),
    }
    layout.validate_bank(make_bank(layout))


def test_layout_accepts_the_native_full_bank():
    from vllm_ascend.quantization.methods.w2a8.w2a8 import build_full_ffn_bank

    spec = make_spec()
    layer, _ = make_native_layer(spec)
    layer.w2a8_anchor = torch.empty(0, dtype=torch.bfloat16)
    bank = build_full_ffn_bank(layer, spec, swiglu_limit=10.0)
    W2A8BankLayout.from_spec(spec, (0, 1, 2)).validate_bank(bank)


def test_allocate_bank_matches_layout_and_static_precision_bitmaps():
    spec = make_spec()
    layout = W2A8BankLayout.from_spec(spec, (2, 0, 1))
    bank = layout.allocate_bank(spec, "cpu", swiglu_limit=10.0)
    layout.validate_bank(bank)
    assert bank["gate_w4"].tolist() == [0b001]
    assert bank["down_w4"].tolist() == [0b101]
    assert bank["activation_type"] == "swiglu_clamped"
    for name, field in layout.fields.items():
        if name.endswith("row_scale"):
            rows = spec.specs["gate_up" if name.startswith("gate") else "down"].rows
            assert bank["fields"][name].shape == (field.total_bytes // rows, rows)


def test_pair_preserving_copy_uses_independent_field_offsets():
    source = W2A8BankLayout.from_spec(make_spec(), (0, 1, 2))
    destination = W2A8BankLayout.from_spec(make_spec(), (2, 1))
    source_bank = make_bank(source)
    destination_bank = make_bank(destination, seed=20000)
    before = {name: value.clone() for name, value in destination_bank["fields"].items() if value is not None}

    destination.copy_expert(source, 1, 1, source_bank, destination_bank)

    for name, field in destination.fields.items():
        if field.total_bytes == 0:
            continue
        actual = destination_bank["fields"][name].view(torch.uint8).reshape(-1)
        previous = before[name].view(torch.uint8).reshape(-1)
        torch.testing.assert_close(actual[: field.offsets[1]], previous[: field.offsets[1]])
        source_field = source.fields[name]
        expected = (
            source_bank["fields"][name].view(torch.uint8).reshape(-1)[source_field.offsets[1] : source_field.offsets[2]]
        )
        torch.testing.assert_close(actual[field.offsets[1] : field.offsets[2]], expected)


def test_slot_copy_rejects_precision_pair_change():
    source = W2A8BankLayout.from_spec(make_spec(), (0, 1, 2))
    destination = W2A8BankLayout.from_spec(make_spec(), (2, 0))
    with pytest.raises(ValueError, match="precision pair"):
        destination.copy_expert(source, 1, 0, make_bank(source), make_bank(destination))


def test_host_bank_releases_raw_parameters_and_builds_resident_view():
    spec = make_spec()
    layer, names = make_native_layer(spec)
    scheme = SimpleNamespace(
        layer_spec=spec,
        parameter_experts=dict.fromkeys(names),
        validate_loaded=lambda: None,
    )
    host = W2A8HostBank(layer, scheme, pin_memory=False)
    assert all(not hasattr(layer, name) for name in names)

    layout, resident = host.build_resident((2, 0), "cpu")

    layout.validate_bank(resident)
    for name, field in layout.fields.items():
        if field.total_bytes == 0:
            continue
        actual = resident["fields"][name].view(torch.uint8).reshape(-1)
        expected = host.full_bank["fields"][name].view(torch.uint8).reshape(-1)
        for slot, expert in enumerate((2, 0)):
            source_field = host.full_layout.fields[name]
            torch.testing.assert_close(
                actual[field.offsets[slot] : field.offsets[slot + 1]],
                expected[source_field.offsets[expert] : source_field.offsets[expert + 1]],
            )


def make_binding(monkeypatch, substitution=False):
    class FakeWeights:
        def __init__(self, layer, spec, physical_slots=False, _test_ops=None):
            self.full_ffn_bank = layer.w2a8_full_ffn_bank
            self.num_experts = len(self.full_ffn_bank["expert_ids"])

    monkeypatch.setattr(offload, "W2A8ExpertWeights", FakeWeights)
    spec = make_spec()
    layer, names = make_native_layer(spec)
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.local_num_experts = 3
    layer.top_k = 1
    layer.activation = "silu"
    layer.moe_config = SimpleNamespace(
        device="cpu",
        is_sequence_parallel=False,
        has_bias=False,
        swiglu_limit=10.0,
        num_local_experts=3,
    )
    scheme = SimpleNamespace(
        layer_spec=spec,
        parameter_experts=dict.fromkeys(names),
        validate_loaded=lambda: None,
        quant_type=QuantType.W2A8,
    )
    binding = W2A8LayerOffloadBinding(
        layer,
        scheme,
        ExpertOffloadConfig(
            enabled=True,
            num_device_experts=2,
            resident_substitution=substitution,
            substitution_band=0.1,
        ),
        cache_router_weight=0.0,
        cache_stats_log_interval=1,
    )
    layer._expert_offload_binding = binding
    return layer, binding


def test_binding_prefill_resident_decode_and_precision_fallback(monkeypatch):
    from unittest.mock import Mock

    layer, binding = make_binding(monkeypatch)
    binding.initialize_storage(layer)
    assert binding.slot_to_expert == (2, 1)
    manager = ExpertOffloadManager()
    manager.initialize(torch.nn.ModuleList((layer,)))
    manager.get_comm = Mock(return_value=None)
    assert isinstance(manager.full_pool, W2A8FullExpertPool)

    manager.prepare_cache_observation(0, has_prefill=True)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    view, physical, _, _ = binding.prepare(layer, ids)
    assert physical is ids
    assert manager.get_comm.call_args.args[-1] == 3
    full_bank = view.w2a8_full_ffn_bank
    for name, value in full_bank["fields"].items():
        if value is not None:
            torch.testing.assert_close(value, binding.host_store.full_bank["fields"][name])
    assert binding._last_h2d_bytes > 0

    manager.prepare_cache_observation(0, has_prefill=True)
    cached_view, _, _, _ = binding.prepare(layer, ids)
    assert cached_view.w2a8_full_ffn_bank is full_bank
    assert binding._last_h2d_bytes == 0

    manager.prepare_cache_observation(1, has_prefill=False)
    ids = torch.tensor([[1, 2]], dtype=torch.int32)
    view, physical, _, _ = binding.prepare(layer, ids)
    torch.testing.assert_close(physical, torch.tensor([[1, 0]], dtype=torch.int32))
    assert manager.get_comm.call_args.args[-1] == 2
    assert view.w2a8_full_ffn_bank is binding.resident_bank

    manager.prepare_cache_observation(1, has_prefill=False)
    ids = torch.tensor([[0, 0]], dtype=torch.int32)
    view, physical, _, _ = binding.prepare(layer, ids)
    assert physical is ids
    assert manager.get_comm.call_args.args[-1] == 3
    assert binding.cache_fallbacks == 1
    assert view.w2a8_full_ffn_bank["expert_ids"] == (0, 1, 2)


def test_substitution_executes_resident_id_and_observes_ground_truth(monkeypatch):
    from unittest.mock import Mock

    layer, binding = make_binding(monkeypatch, substitution=True)
    layer.router = SimpleNamespace(scoring_func="softmax", e_score_correction_bias=None)
    binding.initialize_storage(layer)
    manager = ExpertOffloadManager()
    manager.initialize(torch.nn.ModuleList((layer,)))
    manager.get_comm = Mock(return_value=None)
    manager.prepare_cache_observation(1, has_prefill=False)
    router_logits = torch.log(torch.tensor([[0.28, 0.27, 0.26]]))
    original_weights = torch.tensor([[1.0]])
    original_ids = torch.tensor([[0]], dtype=torch.int32)
    layer.ascend_router_logits = router_logits

    view, physical, weights, _ = binding.prepare(layer, original_ids, original_weights)

    assert weights is original_weights
    assert physical.tolist() == [[1]]
    assert view.w2a8_full_ffn_bank is binding.resident_bank
    assert binding.resident_substitution is not None
    assert binding.cache_substituted_misses == 1
    assert binding.cache_loads == 0
    assert binding.cache_misses == 1
    assert binding.cache_reference_misses == 1
    assert binding.slot_to_expert == (2, 1)


def test_graph_substitution_without_loads_does_not_reuse_previous_h2d(monkeypatch):
    from unittest.mock import Mock

    layer, binding = make_binding(monkeypatch, substitution=True)
    binding.initialize_storage(layer)
    manager = ExpertOffloadManager()
    manager.initialize(torch.nn.ModuleList((layer,)))
    manager.prepare_cache_observation(1, has_prefill=False)
    binding.topk_ids_cpu[0] = 2
    binding.observe_lrc = Mock(return_value={2})
    binding.plan_expert_loads = Mock(return_value=(binding.slot_to_expert, ()))
    binding.load_resident = Mock()
    binding.resident_substitution = SimpleNamespace(
        plan_staged=Mock(return_value=None),
        stage_slot_ids=Mock(),
    )
    binding._last_h2d_bytes = 999

    binding.update_graph(1)

    binding.load_resident.assert_not_called()
    assert binding.cache_loads == 0
    assert binding.cache_h2d_bytes == 0


def test_initial_slots_follow_layer_precision_population():
    spec = W2A8LayerSpec(
        0,
        tuple(range(8)),
        {"gate_up": W2A8ProjectionSpec(128, 64), "down": W2A8ProjectionSpec(64, 64)},
        {
            "gate_up": {**{expert: "w2" for expert in range(6)}, **{expert: "mxfp4" for expert in range(6, 8)}},
            "down": {**{expert: "w2" for expert in range(4)}, **{expert: "mxfp4" for expert in range(4, 8)}},
        },
    )
    binding = object.__new__(W2A8LayerOffloadBinding)
    binding.quant_scheme = SimpleNamespace(layer_spec=spec)
    binding.num_slots = 4

    selected = binding.initial_expert_ids()
    pairs = [tuple(spec.quant_types[kind][expert] for kind in ("gate_up", "down")) for expert in selected]

    assert pairs.count(("w2", "w2")) == 2
    assert pairs.count(("w2", "mxfp4")) == 1
    assert pairs.count(("mxfp4", "mxfp4")) == 1


def test_initial_slots_keep_rare_precision_pair_replaceable():
    spec = W2A8LayerSpec(
        0,
        tuple(range(256)),
        {"gate_up": W2A8ProjectionSpec(128, 64), "down": W2A8ProjectionSpec(64, 64)},
        {
            "gate_up": {expert: "w2" if expert < 252 else "mxfp4" for expert in range(256)},
            "down": {expert: "w2" if expert < 195 else "mxfp4" for expert in range(256)},
        },
    )
    binding = object.__new__(W2A8LayerOffloadBinding)
    binding.quant_scheme = SimpleNamespace(layer_spec=spec)
    binding.num_slots = 48

    selected = binding.initial_expert_ids()
    pairs = [tuple(spec.quant_types[kind][expert] for kind in ("gate_up", "down")) for expert in selected]

    assert pairs.count(("w2", "w2")) > pairs.count(("w2", "mxfp4"))
    assert pairs.count(("w2", "mxfp4")) >= 1
    assert pairs.count(("mxfp4", "mxfp4")) >= 1


def test_w2a8_graph_descriptors_respect_slot_capacity(monkeypatch):
    _, binding = make_binding(monkeypatch)
    manager = ExpertOffloadManager()
    manager.bindings = {"layer": binding}

    assert manager._supports_graph_descriptor(SimpleNamespace(num_tokens=2, uniform_token_count=2))
    assert not manager._supports_graph_descriptor(SimpleNamespace(num_tokens=3, uniform_token_count=3))


def test_initial_slots_reserve_each_precision_pair_for_graph():
    small = ("w2", "w2")
    large = ("mxfp4", "mxfp4")
    spec = W2A8LayerSpec(
        0,
        tuple(range(120)),
        {"gate_up": W2A8ProjectionSpec(128, 64), "down": W2A8ProjectionSpec(64, 64)},
        {
            "gate_up": {expert: "w2" if expert < 80 else "mxfp4" for expert in range(120)},
            "down": {expert: "w2" if expert < 80 else "mxfp4" for expert in range(120)},
        },
    )
    precision_pairs = {
        expert: (spec.quant_types["gate_up"][expert], spec.quant_types["down"][expert]) for expert in spec.expert_ids
    }
    binding = object.__new__(W2A8LayerOffloadBinding)
    binding.quant_scheme = SimpleNamespace(layer_spec=spec)
    binding.expert_precision_pairs = precision_pairs
    binding.lrc_pools = dict.fromkeys((small, large))
    binding.num_slots = 96
    binding.top_k = 6
    binding._verify_width = lambda: 6

    selected = binding.initial_expert_ids()
    binding.slot_to_expert = selected

    assert sum(precision_pairs[expert] == small for expert in selected) == 60
    assert sum(precision_pairs[expert] == large for expert in selected) == 36
    assert binding.supports_graph_shape(6)
    assert not binding.supports_graph_shape(7)


def test_full_pool_prefetch_config_applies_after_w2a8_pool_selection(monkeypatch):
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import initialize_expert_offload

    layer, binding = make_binding(monkeypatch)
    binding.initialize_storage(layer)
    runner = SimpleNamespace(
        model=torch.nn.ModuleList((layer,)),
        ascend_config=SimpleNamespace(
            expert_offload_config=ExpertOffloadConfig(
                enabled=True,
                num_device_experts=2,
                full_pool_decode_prefetch_enabled=True,
            )
        ),
        device=torch.device("cpu"),
        model_memory_usage=0,
    )
    monkeypatch.setattr(torch.npu, "memory_allocated", lambda _: 0, raising=False)

    initialize_expert_offload(runner)

    pool = runner.model._expert_offload_manager.full_pool
    assert isinstance(pool, W2A8FullExpertPool)
    assert pool.decode_prefetch is True


def test_full_pool_allocate_creates_copy_ready_for_npu(monkeypatch, native_runtime):
    layer, binding = make_binding(monkeypatch)
    binding.initialize_storage(layer)
    binding.device = SimpleNamespace(type="npu")
    pool = W2A8FullExpertPool()
    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: original_empty(*args, **{**kwargs, "device": "cpu"}))

    pool.allocate([binding])

    assert pool.copy_ready is native_runtime.event
    assert pool.replay_h2d_bytes == sum(
        layout.total_bytes for layout in binding.host_store.full_layout.fields.values()
    )


def test_classified_lrc_observes_and_counts_failures_per_pool(monkeypatch):
    layer, binding = make_binding(monkeypatch)
    binding.initialize_storage(layer)

    binding.observe_lrc(torch.tensor([[0], [1]], dtype=torch.int32), None, 2)

    assert binding.lrc_pools[("w2", "w2")].hotness(0, 0) > 0
    assert binding.lrc_pools[("w2", "mxfp4")].hotness(0, 1) > 0
    assert binding.lrc_pools[("mxfp4", "mxfp4")].hotness(0, 2) == 0
    binding.slot_to_expert = (0, 1)
    with pytest.raises(ValueError, match="pool"):
        binding.plan_expert_loads({1, 2})
    assert binding.cache_pair_plan_failures[("mxfp4", "mxfp4")] == 1
