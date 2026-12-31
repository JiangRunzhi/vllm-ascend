# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_offload_manager import HostExpertStore
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import shared_prepare_scope
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.global_store.owner import ExpertOwnerLayout
from vllm_ascend.distributed.expert_transfer.global_store.types import ExpertLayerKey


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_native_storage_chunking_transfer_and_full_pool(expert_factory, manager_factory, native_runtime, kind):
    layer, _ = expert_factory(kind, experts=71)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    store = binding.host_store
    expected = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    raw = store.tensors["w13_weight"]
    store.pin_memory = True
    store.convert_to_native_layout(binding.adapter, "cpu")
    assert not store.tensors
    expected_allocations = [
        rows * store.prepared[name].expert_bytes
        for name in binding.adapter.output_names
        for rows in (32, 32, 7)
    ]
    assert native_runtime.native_allocations == expected_allocations
    assert all(prepared.num_experts == 71 for prepared in store.prepared.values())
    raw.zero_()
    for expert_ids in ((0, 1), (31, 32), (64, 70)):
        native_runtime.calls.clear()
        TorchExpertTransfer.copy_experts(
            binding.adapter, store, binding.resident, tuple(zip(expert_ids, (0, 1))), "cpu"
        )
        binding.slot_to_expert = expert_ids
        assert native_runtime.calls[-1] == "sync"
        assert sum(size for _, size in native_runtime.calls[:-1]) == 2 * sum(
            prepared.expert_bytes for prepared in store.prepared.values()
        )
        for name in binding.adapter.output_names:
            torch.testing.assert_close(binding.resident[name].float(), expected[name][list(expert_ids)].float())
    addresses = {name: tensor.data_ptr() for name, tensor in manager.full_pool.tensors.items()}
    for _ in range(2):
        for tensor in manager.full_pool.tensors.values():
            tensor.zero_()
        # Simulate an overwritten pool; immutable pool contents are otherwise reused.
        manager.full_pool.owners[0] = None
        actual, host_loads = manager.full_pool.load_layer(binding)
        assert host_loads == 69
        for name, tensor in actual.items():
            torch.testing.assert_close(tensor.float(), expected[name].float())
            assert tensor.data_ptr() == addresses[name]


def test_native_pinned_store_retains_and_frees_allocations(native_runtime, monkeypatch):
    source = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
    layer = SimpleNamespace(local_num_experts=1, weight=source)
    store = HostExpertStore(layer, ("weight",))
    monkeypatch.setattr(
        torch.Tensor,
        "pin_memory",
        lambda *_: (_ for _ in ()).throw(AssertionError("raw checkpoint must not use a second pinned copy")),
    )
    store.copy_from_layer(layer, pin_memory=True)
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": source})

    store.convert_to_native_layout(adapter, "cpu")

    expected_bytes = source.numel() * source.element_size()
    assert native_runtime.native_allocations == [expected_bytes]
    assert len(store.mappings) == 1
    assert store.pinned_chunks[0].data_ptr() == store.prepared["weight"].data.data_ptr()
    torch.testing.assert_close(store.prepared["weight"].data.reshape(-1).view(torch.float32), source.reshape(-1))
    mapping = store.mappings[0]
    pointer = mapping._ptr
    store.close()
    assert not store.prepared and mapping._ptr is None
    assert native_runtime.native_freed == [pointer]
    store.close()
    assert native_runtime.native_freed == [pointer]


def test_nz_transfer_counts_physical_padding_and_slot_offset(native_runtime):
    source = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)[..., :3]
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": source})
    store = HostExpertStore(SimpleNamespace(local_num_experts=1), ("weight",))
    store.tensors["weight"] = source.clone()
    store.convert_to_native_layout(adapter, "cpu")
    assert source.numel() * source.element_size() == 24
    assert store.prepared["weight"].expert_bytes == 48
    destination = torch.zeros(3, 2, 6, dtype=torch.float32)
    TorchExpertTransfer.copy_experts(adapter, store, {"weight": destination}, ((0, 2),), "cpu")
    assert not destination[:2].count_nonzero()
    torch.testing.assert_close(destination[2].reshape(-1), torch.arange(12, dtype=torch.float32))


def test_native_storage_rejects_offset_views_before_copy(native_runtime, monkeypatch):
    source = torch.arange(16, dtype=torch.float32)[4:].reshape(1, 2, 6)
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": source})
    store = HostExpertStore(SimpleNamespace(local_num_experts=1), ("weight",))
    store.tensors["weight"] = source.clone()
    copy = Mock(return_value=0)
    monkeypatch.setattr(sys.modules["acl"].rt, "memcpy", copy)

    with pytest.raises(ValueError, match="zero-offset.*weight.*expert 0"):
        store.convert_to_native_layout(adapter, "cpu")

    copy.assert_not_called()
    assert store.prepared == {}
    assert "weight" in store.tensors


@pytest.mark.parametrize("storage_elements", [0, 13])
def test_native_storage_rejects_invalid_copy_size_before_copy(native_runtime, monkeypatch, storage_elements):
    source = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": source})
    store = HostExpertStore(SimpleNamespace(local_num_experts=1), ("weight",))
    store.tensors["weight"] = source.clone()
    copy = Mock(return_value=0)
    monkeypatch.setattr(sys.modules["acl"].rt, "memcpy", copy)
    monkeypatch.setattr(sys.modules["torch_npu"], "get_storage_size", lambda _: storage_elements)

    with pytest.raises(ValueError, match="invalid native storage size.*weight.*expert 0"):
        store.convert_to_native_layout(adapter, "cpu")

    copy.assert_not_called()
    assert store.prepared == {}
    assert "weight" in store.tensors


def test_native_storage_rejects_inconsistent_expert_sizes_before_copy(native_runtime, monkeypatch):
    sources = (
        torch.arange(12, dtype=torch.float32).reshape(1, 2, 6),
        torch.arange(10, dtype=torch.float32).reshape(1, 2, 5),
    )
    adapter = SimpleNamespace(load_experts=lambda _, ids, device: {"weight": sources[ids[0]]})
    store = HostExpertStore(SimpleNamespace(local_num_experts=2), ("weight",))
    store.tensors["weight"] = torch.zeros(2, 2, 6)
    copy = Mock(return_value=0)
    monkeypatch.setattr(sys.modules["acl"].rt, "memcpy", copy)

    with pytest.raises(ValueError, match="inconsistent native expert storage size.*weight.*expert 1"):
        store.convert_to_native_layout(adapter, "cpu")

    assert copy.call_count == 1
    assert copy.call_args.args[1] == 48
    assert store.prepared == {}
    assert "weight" in store.tensors


def test_native_preparation_rejects_equal_bytes_with_different_expert_layouts(native_runtime):
    sources = (
        torch.arange(12, dtype=torch.float32).reshape(1, 2, 6),
        torch.arange(12, dtype=torch.float32).reshape(1, 3, 4),
    )
    adapter = SimpleNamespace(load_experts=lambda _, ids, device: {"weight": sources[ids[0]]})
    store = HostExpertStore(SimpleNamespace(local_num_experts=2), ("weight",))
    store.tensors["weight"] = sources[0].expand(2, -1, -1).clone()
    native_runtime.calls.clear()
    with pytest.raises(ValueError, match="inconsistent native expert layout.*weight.*expert 1"):
        store.convert_to_native_layout(adapter, "cpu")
    assert store.prepared == {} and store.prototypes == {}
    assert "weight" in store.tensors
    # Only the first, validated expert was copied; no malformed source was published.
    assert sum(isinstance(call, tuple) for call in native_runtime.calls) == 1


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_shared_prepare_matches_private_bytes_across_chunk_boundary(expert_factory, native_runtime, kind):
    layer, _ = expert_factory(kind, experts=70, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    private = binding.host_store
    shared = HostExpertStore(layer, private.names, owner_layout=binding.owner_layout)
    for store in (private, shared):
        store.copy_from_layer(layer, pin_memory=False)
    private.convert_to_native_layout(binding.adapter, "cpu")
    with shared_prepare_scope():
        shared.convert_to_native_layout(binding.adapter, "cpu", shared_layer_key=binding.layer_key)
        for name, item in private.prepared.items():
            assert shared.prepared[name].layout == item.layout
            assert torch.equal(shared.prototypes[name], private.prototypes[name])
            for expert_id in binding.owner_layout.expert_ids:
                assert torch.equal(shared.source(expert_id, name).byte_view, private.source(expert_id, name).byte_view)


def test_shared_prepare_reuses_one_buffer_preserves_padding_and_closes_unclaimed_shards(native_runtime, monkeypatch):
    module = "vllm_ascend.distributed.expert_transfer.expert_offload_manager"
    monkeypatch.setattr(f"{module}.SHARED_PREPARE_BUFFER_BYTES", 17)
    owner = ExpertOwnerLayout(4, 2, 1)
    source = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)[..., :3]
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": source})
    with shared_prepare_scope() as state:
        for i in range(2):
            store = HostExpertStore(SimpleNamespace(local_num_experts=2), ("weight",), owner_layout=owner)
            store.tensors["weight"] = source.expand(2, -1, -1).clone()
            key = ExpertLayerKey("model", "backbone", f"layer.{i}")
            store.convert_to_native_layout(adapter, "cpu", shared_layer_key=key)
            assert not store.tensors and store.prototypes["weight"].shape == source.shape
            for expert_id in owner.expert_ids:
                actual = store.source(expert_id, "weight").byte_view.view(torch.float32)
                torch.testing.assert_close(actual, torch.arange(12, dtype=torch.float32))
            del actual
        shards = list(state.pending.values())
        assert len(shards) == 2 and native_runtime.allocations == [17]
        assert [call[1] for call in native_runtime.calls if isinstance(call, tuple)] == [17, 17, 14] * 4
    assert state.scratch is None and not state.pending
    assert all(shard.fd is None and shard.region is None for shard in shards)


def test_shared_prepare_copy_failure_closes_mapping(native_runtime, monkeypatch):
    owner = ExpertOwnerLayout(4, 2, 0)
    store = HostExpertStore(SimpleNamespace(local_num_experts=2), ("weight",), owner_layout=owner)
    store.tensors["weight"] = torch.zeros(2, 8)
    adapter = SimpleNamespace(load_experts=lambda *_: {"weight": torch.zeros(1, 8)})
    monkeypatch.setattr(sys.modules["acl"].rt, "memcpy", Mock(side_effect=[0, 99]))
    with pytest.raises(RuntimeError, match="ACL error 99"), shared_prepare_scope() as state:
        try:
            store.convert_to_native_layout(adapter, "cpu", shared_layer_key=ExpertLayerKey("m", "backbone", "l"))
        finally:
            shard = state.pending[store]
    assert not store.prepared and "weight" in store.tensors
    assert shard.fd is None and shard.region is None
