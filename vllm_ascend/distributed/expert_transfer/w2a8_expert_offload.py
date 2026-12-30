# SPDX-License-Identifier: Apache-2.0
"""Physical bank layout for mixed-precision W2A8 expert offload."""

from __future__ import annotations

from contextlib import nullcontext, suppress
from dataclasses import dataclass
from typing import Any, cast

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import logger

from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    ExpertOffloadManager,
    FullExpertPool,
    LayerOffloadBinding,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import (
    ExpertMapBuffer,
    ExpertWeightView,
    NativePinnedHostBuffer,
)
from vllm_ascend.distributed.expert_transfer.expert_substitution import (
    substitute_experts_device,
)
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.quantization.methods.w2a8.w2a8 import (
    W2A8ExpertWeights,
    W2A8LayerSpec,
    activation_type_for_limit,
    build_full_ffn_bank,
    pack_precision_bitmap,
    validate_full_ffn_spec,
)

PINNED_HOST_CHUNK_BYTES = 256 * 1024 * 1024


class W2A8HostField:
    def __init__(
        self,
        value: torch.Tensor,
        *,
        pin_memory: bool,
        chunk_bytes: int = PINNED_HOST_CHUNK_BYTES,
    ):
        flat = value.view(torch.uint8).reshape(-1)
        if chunk_bytes <= 0:
            raise ValueError("W2A8 host chunk size must be positive")
        self.chunk_bytes = chunk_bytes
        self.chunks = []
        self.mappings = []
        self.pinned_chunks = []
        for start in range(0, flat.numel(), chunk_bytes):
            size = min(chunk_bytes, flat.numel() - start)
            if pin_memory:
                allocation = NativePinnedHostBuffer(size)
                chunk = allocation.tensor
                self.mappings.append(allocation)
                self.chunks.append(chunk)
            else:
                chunk = torch.empty(size, dtype=torch.uint8, device="cpu")
                self.chunks.append(chunk)
            chunk.copy_(flat.narrow(0, start, size))
            if pin_memory:
                self.pinned_chunks.append(chunk)

    def close(self):
        self.pinned_chunks.clear()
        self.chunks.clear()
        mappings = self.mappings
        self.mappings = []
        for mapping in mappings:
            mapping.close()

    def __del__(self, _suppress=suppress):
        with _suppress(Exception):
            self.close()

    def copy_to(self, destination: torch.Tensor, source_offset: int = 0) -> None:
        if source_offset < 0 or source_offset + destination.numel() > self.num_bytes:
            raise ValueError("W2A8 host field copy exceeds its physical storage")
        written = 0
        chunk_index, chunk_offset = divmod(source_offset, self.chunk_bytes)
        while written < destination.numel():
            chunk = self.chunks[chunk_index]
            size = min(destination.numel() - written, chunk.numel() - chunk_offset)
            destination.narrow(0, written, size).copy_(
                chunk.narrow(0, chunk_offset, size),
                non_blocking=destination.device.type == "npu",
            )
            written += size
            chunk_index += 1
            chunk_offset = 0

    @property
    def num_bytes(self) -> int:
        return sum(chunk.numel() for chunk in self.chunks)


@dataclass(frozen=True)
class W2A8FieldLayout:
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]

    @property
    def total_bytes(self) -> int:
        return self.offsets[-1]


@dataclass(frozen=True)
class W2A8BankLayout:
    expert_ids: tuple[int, ...]
    fields: dict[str, W2A8FieldLayout]
    precision_pairs: tuple[tuple[str, str], ...]

    @classmethod
    def from_spec(cls, layer_spec: W2A8LayerSpec, expert_ids: tuple[int, ...]) -> W2A8BankLayout:
        validate_full_ffn_spec(layer_spec)
        if len(expert_ids) != len(set(expert_ids)) or any(expert not in layer_spec.expert_ids for expert in expert_ids):
            raise ValueError("W2A8 offload bank experts must be unique and belong to the layer")
        fields: dict[str, W2A8FieldLayout] = {}
        for kind, native_name in (("gate_up", "gate"), ("down", "down")):
            spec = layer_spec.specs[kind]
            sizes = {"weight": [], "table": [], "row_scale": []}
            for expert in expert_ids:
                quant_type = layer_spec.quant_types[kind][expert]
                if quant_type == "w2":
                    sizes["weight"].append(spec.rows * spec.columns // 4)
                    sizes["table"].append(spec.rows * spec.columns // 32)
                    sizes["row_scale"].append(spec.rows * 8)
                else:
                    sizes["weight"].append(spec.rows * spec.columns // 2)
                    sizes["table"].append(0)
                    sizes["row_scale"].append(spec.rows * (spec.columns // 32))
            for field, values in sizes.items():
                offsets = [0]
                for value in values:
                    offsets.append(offsets[-1] + value)
                fields[f"{native_name}_{field}"] = W2A8FieldLayout(tuple(offsets), tuple(values))
        return cls(
            expert_ids,
            fields,
            tuple(tuple(layer_spec.quant_types[kind][expert] for kind in ("gate_up", "down")) for expert in expert_ids),
        )

    def validate_bank(self, bank: dict[str, Any]) -> None:
        if bank["expert_ids"] != self.expert_ids:
            raise ValueError("W2A8 bank expert order does not match its physical layout")
        for name, layout in self.fields.items():
            value = bank["fields"].get(name)
            if layout.total_bytes == 0:
                if value is not None and value.numel() != 0:
                    raise ValueError(f"W2A8 {name} must be empty for this precision selection")
                continue
            if value is None or value.dtype != torch.uint8 or not value.is_contiguous():
                raise ValueError(f"W2A8 {name} must be contiguous uint8 physical storage")
            if value.numel() != layout.total_bytes:
                raise ValueError(f"W2A8 {name} has {value.numel()} bytes, expected {layout.total_bytes}")

    def allocate_bank(
        self,
        layer_spec: W2A8LayerSpec,
        device: str | torch.device,
        *,
        swiglu_limit: float | None,
    ) -> dict[str, Any]:
        fields: dict[str, torch.Tensor | None] = {}
        for name, layout in self.fields.items():
            if layout.total_bytes == 0:
                fields[name] = None
                continue
            value = torch.empty(layout.total_bytes, dtype=torch.uint8, device=device)
            if name.endswith("row_scale"):
                rows = layer_spec.specs["gate_up" if name.startswith("gate") else "down"].rows
                value = value.reshape(-1, rows)
            fields[name] = value
        limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        return {
            "expert_ids": self.expert_ids,
            "fields": fields,
            "gate_w4": pack_precision_bitmap(tuple(pair[0] == "mxfp4" for pair in self.precision_pairs), device),
            "down_w4": pack_precision_bitmap(tuple(pair[1] == "mxfp4" for pair in self.precision_pairs), device),
            "swiglu_limit": limit,
            "activation_type": activation_type_for_limit(limit),
        }

    @staticmethod
    def _bytes(bank: dict[str, Any], name: str) -> torch.Tensor:
        return bank["fields"][name].view(torch.uint8).reshape(-1)

    def copy_expert(
        self,
        source: W2A8BankLayout,
        source_slot: int,
        destination_slot: int,
        source_bank: dict[str, Any],
        destination_bank: dict[str, Any],
    ) -> None:
        if self.precision_pairs[destination_slot] != source.precision_pairs[source_slot]:
            raise ValueError("W2A8 slot replacement must preserve the Gate/Down precision pair")
        for name, destination_layout in self.fields.items():
            source_layout = source.fields[name]
            size = destination_layout.sizes[destination_slot]
            if size != source_layout.sizes[source_slot]:
                raise ValueError(f"W2A8 {name} source and destination expert sizes differ")
            if size == 0:
                continue
            source_start = source_layout.offsets[source_slot]
            destination_start = destination_layout.offsets[destination_slot]
            source_value = source_bank["fields"][name]
            destination_bytes = self._bytes(destination_bank, name).narrow(0, destination_start, size)
            if isinstance(source_value, W2A8HostField):
                source_value.copy_to(destination_bytes, source_start)
            else:
                source_bytes = source_value.view(torch.uint8).reshape(-1).narrow(0, source_start, size)
                destination_bytes.copy_(source_bytes, non_blocking=destination_bytes.device.type == "npu")


class W2A8HostBank:
    def __init__(self, layer, quant_scheme, *, pin_memory: bool):
        quant_scheme.validate_loaded()
        device = next(getattr(layer, name).device for name in quant_scheme.parameter_experts)
        if device.type != "cpu":
            raise ValueError("W2A8 offload checkpoint parameters must be loaded on CPU")
        layer.register_buffer(
            "w2a8_anchor",
            torch.empty(0, dtype=torch.bfloat16, device=device),
            persistent=False,
        )
        limit = getattr(layer.moe_config, "swiglu_limit", getattr(layer, "swiglu_limit", None))
        self.layer_spec = quant_scheme.layer_spec
        self.full_layout = W2A8BankLayout.from_spec(self.layer_spec, self.layer_spec.expert_ids)
        self.full_bank = build_full_ffn_bank(layer, self.layer_spec, swiglu_limit=limit)
        self.full_layout.validate_bank(self.full_bank)
        if pin_memory:
            for name, value in self.full_bank["fields"].items():
                if value is not None:
                    self.full_bank["fields"][name] = W2A8HostField(value, pin_memory=True)
        for name in tuple(quant_scheme.parameter_experts):
            delattr(layer, name)
        self.swiglu_limit = self.full_bank["swiglu_limit"]

    def build_resident(self, expert_ids: tuple[int, ...], device: str | torch.device):
        layout = W2A8BankLayout.from_spec(self.layer_spec, expert_ids)
        bank = layout.allocate_bank(self.layer_spec, device, swiglu_limit=self.swiglu_limit)
        for slot, expert in enumerate(expert_ids):
            layout.copy_expert(self.full_layout, expert, slot, self.full_bank, bank)
        if torch.device(device).type == "npu" and expert_ids:
            torch.npu.current_stream(device).synchronize()
        return layout, bank

    def copy_expert(self, expert: int, slot: int, resident_layout, resident_bank) -> None:
        resident_layout.copy_expert(self.full_layout, expert, slot, self.full_bank, resident_bank)

    def expert_bytes(self, expert: int) -> int:
        return sum(field.sizes[expert] for field in self.full_layout.fields.values())


class W2A8LayerOffloadBinding(LayerOffloadBinding):
    supports_graph = True

    def __init__(self, layer, quant_scheme, expert_offload_config, **cache_options):
        super().__init__(layer, quant_scheme, expert_offload_config, **cache_options)
        self.layer = layer
        self.quant_scheme = quant_scheme
        self.resident_layout = None
        self.resident_bank = None
        self._last_h2d_bytes = 0
        self.cache_reference_hits = self.cache_reference_misses = 0
        self.expert_substitution_threshold = (
            expert_offload_config.expert_substitution_threshold
            if expert_offload_config.expert_substitution_enabled
            else None
        )
        self.ground_truth_topk_ids = None
        self.substitution_steps = 0
        self.substituted_routes = 0
        self.decode_copy_overlap = expert_offload_config.decode_copy_overlap_enabled
        self.decode_copy_calls = 0
        self.expert_precision_pairs = {
            expert: (
                quant_scheme.layer_spec.quant_types["gate_up"][expert],
                quant_scheme.layer_spec.quant_types["down"][expert],
            )
            for expert in quant_scheme.layer_spec.expert_ids
        }
        self.lrc_pools = {}
        self.cache_pair_unique = {}
        self.cache_pair_reference = {}
        self.cache_pair_plan_failures = {}
        self.cache_pair_loads = {}
        self.cache_pair_h2d_bytes = {}
        for pair in sorted(set(self.expert_precision_pairs.values())):
            population = sum(value == pair for value in self.expert_precision_pairs.values())
            self.lrc_pools[pair] = LRCExpertCachePolicy(
                num_layers=1,
                num_experts=self.num_experts,
                cache_size=population,
                topk=self.top_k,
                recent_window=self.lrc.recent_window,
                ema_beta=self.lrc.ema_beta,
                recent_weight=self.lrc.recent_weight,
                ema_weight=self.lrc.ema_weight,
                router_weight=self.lrc.router_weight,
                age_weight=self.lrc.age_weight,
            )
            self.cache_pair_unique[pair] = [0, 0]
            self.cache_pair_reference[pair] = [0, 0]
            self.cache_pair_plan_failures[pair] = 0
            self.cache_pair_loads[pair] = 0
            self.cache_pair_h2d_bytes[pair] = 0

    def initialize_storage(self, layer) -> None:
        self.host_store = W2A8HostBank(
            layer,
            self.quant_scheme,
            pin_memory=self.device.type == "npu",
        )
        self.slot_to_expert = self.initial_expert_ids()
        self.resident_layout, self.resident_bank = self.host_store.build_resident(self.slot_to_expert, self.device)
        layer.w2a8_anchor = layer.w2a8_anchor.to(self.device)
        layer.w2a8_full_ffn_bank = self.resident_bank
        layer.w2a8_weights = W2A8ExpertWeights(
            layer,
            self.quant_scheme.layer_spec,
            physical_slots=True,
        )
        self.resident = {
            "w2a8_full_ffn_bank": self.resident_bank,
            "w2a8_weights": layer.w2a8_weights,
        }
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        self.mapping.update(self.slot_to_expert)
        self.mapping.device_map.copy_(self.mapping.host_map, non_blocking=True)
        if self.expert_substitution_threshold is not None:
            layer.router._expert_pool_binding = self
        self.topk_ids_cpu = torch.empty(
            self.num_slots,
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.device.type == "npu",
        )
        self.observation_tokens_cpu = torch.empty(
            1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.device.type == "npu",
        )
        if self.lrc.router_weight:
            self.topk_weights_cpu = torch.empty(
                self.num_slots,
                dtype=torch.float32,
                device="cpu",
                pin_memory=self.device.type == "npu",
            )

    @staticmethod
    def _verify_width() -> int:
        try:
            config = get_current_vllm_config()
        except (RuntimeError, AssertionError):
            return 1
        speculative = getattr(config, "speculative_config", None)
        if speculative is None:
            return 1
        return 1 + getattr(speculative, "num_speculative_tokens", 0)

    def initial_expert_ids(self) -> tuple[int, ...]:
        precision_pairs = getattr(self, "expert_precision_pairs", None)
        if precision_pairs is None:
            spec = self.quant_scheme.layer_spec
            precision_pairs = {
                expert: (
                    spec.quant_types["gate_up"][expert],
                    spec.quant_types["down"][expert],
                )
                for expert in spec.expert_ids
            }
        groups: dict[tuple[str, str], list[int]] = {}
        for expert, pair in precision_pairs.items():
            groups.setdefault(pair, []).append(expert)
        top_k = getattr(self, "top_k", 1)
        reserve_tokens = top_k * self._verify_width()
        positions = {pair: min(len(experts), reserve_tokens) for pair, experts in groups.items()}
        if sum(positions.values()) > self.num_slots:
            if reserve_tokens > self.top_k:
                raise ValueError(
                    f"W2A8 graph requires at least {sum(positions.values())} slots for {reserve_tokens} "
                    f"verification tokens and top_k={top_k}, got {self.num_slots}"
                )
            positions = {pair: 1 if self.num_slots >= len(groups) else 0 for pair in groups}
        selected = []
        for pair in sorted(groups):
            selected.extend(groups[pair][: positions[pair]])
        while len(selected) < self.num_slots:
            available = [pair for pair in sorted(groups) if positions[pair] < len(groups[pair])]
            if not available:
                break
            pair = max(available, key=lambda item: len(groups[item]) / (positions[item] + 1))
            selected.append(groups[pair][positions[pair]])
            positions[pair] += 1
        if len(selected) != self.num_slots:
            raise ValueError("W2A8 could not initialize the requested resident slots")
        self.pool_slot_counts = {pair: 0 for pair in groups}
        for expert in selected:
            self.pool_slot_counts[precision_pairs[expert]] += 1
        return tuple(selected)

    def supports_graph_shape(self, num_tokens: int) -> bool:
        if not hasattr(self, "pool_slot_counts"):
            return True
        required_tokens = self.top_k * num_tokens
        for pair in self.lrc_pools:
            population = sum(value == pair for value in self.expert_precision_pairs.values())
            required = min(population, required_tokens)
            if self.pool_slot_counts.get(pair, 0) < required:
                return False
        return True

    def observe_lrc(self, ids_cpu, scores_cpu, num_tokens):
        observed = super().observe_lrc(ids_cpu, scores_cpu, num_tokens)
        if not num_tokens:
            return observed
        ids = ids_cpu[:num_tokens].reshape(-1, self.top_k)
        scores = None if scores_cpu is None else scores_cpu[:num_tokens].reshape(-1, self.top_k)
        for pair, policy in self.lrc_pools.items():
            mask = torch.tensor(
                [[self.expert_precision_pairs[int(expert)] == pair for expert in row] for row in ids.tolist()],
                dtype=torch.bool,
            )
            policy.observe(
                0,
                torch.where(mask, ids, -1).tolist(),
                None if scores is None else torch.where(mask, scores, 0.0).tolist(),
            )
        return observed

    def substitute_routing(self, router_logits, routed):
        if self.expert_substitution_threshold is None or self.manager is None or self.manager.has_prefill:
            return routed
        weights, topk_ids = routed
        self.ground_truth_topk_ids = topk_ids
        router = self.layer.router
        substituted = substitute_experts_device(
            router_logits,
            topk_ids,
            cast(ExpertMapBuffer, self.mapping).device_map,
            expert_substitution_threshold=self.expert_substitution_threshold,
            scoring_func=router.scoring_func,
            e_score_correction_bias=router.e_score_correction_bias,
        )
        return weights, substituted

    def prepare(self, layer, topk_ids, topk_weights=None):
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            return super().prepare(layer, topk_ids, topk_weights)
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        ground_truth_topk_ids = self.ground_truth_topk_ids
        self.ground_truth_topk_ids = None
        if not manager.has_prefill:
            ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.long)
            observed_ids_cpu = ids_cpu
            if ground_truth_topk_ids is not None:
                observed_ids_cpu = ground_truth_topk_ids.detach().to(device="cpu", dtype=torch.long)
                self.substitution_steps += 1
                changed = int((observed_ids_cpu != ids_cpu).sum().item())
                self.substituted_routes += changed
                if changed and self.substituted_routes == changed:
                    logger.info(
                        "W2A8_SUBSTITUTION_FIRST layer=%s changed=%d routes=%d",
                        self.layer_name,
                        changed,
                        ids_cpu.numel(),
                    )
            selected_expert_ids = set(ids_cpu.reshape(-1).tolist())
            observed = None
            observed_references = None
            num_tokens = manager.num_observed_tokens
            if num_tokens:
                observed_references = observed_ids_cpu[:num_tokens]
            scores_cpu = (
                None
                if topk_weights is None or not self.lrc.router_weight
                else topk_weights.detach().to(device="cpu", dtype=torch.float32)
            )
            observed = self.observe_lrc(observed_ids_cpu, scores_cpu, num_tokens)
            if len(selected_expert_ids) <= self.num_slots:
                try:
                    slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                except ValueError:
                    pass
                else:
                    previous_residents = self.slot_to_expert
                    self.load_resident(slot_to_expert, expert_loads)
                    self.record_cache_stats(
                        observed,
                        previous_residents,
                        len(expert_loads),
                        reference_ids=observed_references,
                    )
                    return (
                        ExpertWeightView(layer, self.resident),
                        mapping.remap(topk_ids),
                        topk_weights,
                        manager.get_comm(self, layer.moe_config, self.num_slots),
                    )
        full_weights, host_loads = manager.full_pool.load_layer(self)
        if not manager.has_prefill:
            self.record_cache_stats(observed, self.slot_to_expert, host_loads, full_pool=True)
        return (
            ExpertWeightView(layer, full_weights),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]):
        slot_to_expert = list(self.slot_to_expert)
        missing_by_pair = {}
        for expert in sorted(selected_expert_ids - set(slot_to_expert)):
            pair = self.expert_precision_pairs[expert]
            missing_by_pair.setdefault(pair, []).append(expert)
        used_slots = set()
        expert_loads = []
        for pair, missing in sorted(missing_by_pair.items()):
            residents = {
                slot: expert
                for slot, expert in enumerate(slot_to_expert)
                if self.expert_precision_pairs[expert] == pair
            }
            victims = self.lrc_pools[pair].choose_victims(0, residents, selected_expert_ids, len(missing))
            victim_rank = {expert: rank for rank, expert in enumerate(victims)}
            candidates = sorted(
                (
                    slot
                    for slot, expert in residents.items()
                    if slot not in used_slots and expert in victim_rank and expert not in selected_expert_ids
                ),
                key=lambda slot: (victim_rank[slot_to_expert[slot]], slot),
            )
            if len(candidates) < len(missing):
                self.cache_pair_plan_failures[pair] += 1
                raise ValueError(f"no precision-compatible W2A8 slot in pool {pair} for {len(missing)} experts")
            for expert, slot in zip(missing, candidates):
                slot_to_expert[slot] = expert
                used_slots.add(slot)
                expert_loads.append((expert, slot))
        return tuple(slot_to_expert), tuple(expert_loads)

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        self._last_h2d_bytes = 0
        manager = cast(ExpertOffloadManager, self.manager)
        copy_stream = manager.decode_copy_stream if self.decode_copy_overlap and not manager.graph_streams else None
        context = torch.npu.stream(copy_stream) if copy_stream is not None and expert_loads else nullcontext()
        with context:
            for expert, slot in expert_loads:
                self.host_store.copy_expert(expert, slot, self.resident_layout, self.resident_bank)
                expert_bytes = self.host_store.expert_bytes(expert)
                self._last_h2d_bytes += expert_bytes
                pair = self.expert_precision_pairs[expert]
                self.cache_pair_loads[pair] += 1
                self.cache_pair_h2d_bytes[pair] += expert_bytes
        if self.device.type == "npu" and expert_loads:
            if copy_stream is None:
                torch.npu.current_stream(self.device).synchronize()
            else:
                self.decode_copy_calls += 1
                if self.decode_copy_calls == 1:
                    logger.info(
                        "W2A8_DECODE_COPY_OVERLAP_FIRST layer=%s loads=%d h2d_bytes=%d",
                        self.layer_name,
                        len(expert_loads),
                        self._last_h2d_bytes,
                    )
                torch.npu.current_stream(self.device).wait_stream(copy_stream)
        self.slot_to_expert = slot_to_expert
        self.pool_slot_counts = {pair: 0 for pair in self.lrc_pools}
        for expert in slot_to_expert:
            self.pool_slot_counts[self.expert_precision_pairs[expert]] += 1
        self.resident_bank["expert_ids"] = slot_to_expert
        cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)

    def record_cache_stats(
        self,
        observed,
        previous_residents,
        loads: int,
        *,
        reference_ids=None,
        full_pool: bool = False,
    ) -> None:
        if observed is None or self.cache_stats_log_interval == 0:
            return
        self.cache_calls += 1
        if full_pool:
            self.cache_fallbacks += 1
        else:
            hits = len(observed.intersection(previous_residents))
            self.cache_hits += hits
            self.cache_misses += len(observed) - hits
            if reference_ids is not None:
                references = reference_ids.reshape(-1).tolist()
                reference_hits = sum(expert in previous_residents for expert in references)
                self.cache_reference_hits += reference_hits
                self.cache_reference_misses += len(references) - reference_hits
        self.cache_loads += loads
        self.cache_h2d_bytes += self._last_h2d_bytes
        if not full_pool:
            for pair in self.lrc_pools:
                observed_pair = {expert for expert in observed if self.expert_precision_pairs[expert] == pair}
                previous_pair = {expert for expert in previous_residents if self.expert_precision_pairs[expert] == pair}
                self.cache_pair_unique[pair][0] += len(observed_pair & previous_pair)
                self.cache_pair_unique[pair][1] += len(observed_pair)
                if reference_ids is not None:
                    references = reference_ids.reshape(-1).tolist()
                    pair_references = [expert for expert in references if self.expert_precision_pairs[expert] == pair]
                    self.cache_pair_reference[pair][0] += sum(expert in previous_pair for expert in pair_references)
                    self.cache_pair_reference[pair][1] += len(pair_references)
        if self.cache_calls % self.cache_stats_log_interval == 0:
            logger.info(
                "[EXPERT-OFFLOAD-CACHE] layer=%s policy=lrc calls=%d policy_step=%d "
                "hits=%d misses=%d reference_hits=%d reference_misses=%d "
                "fallback_calls=%d loads=%d h2d_bytes=%d",
                self.layer_name,
                self.cache_calls,
                self.lrc.layer_step(0),
                self.cache_hits,
                self.cache_misses,
                self.cache_reference_hits,
                self.cache_reference_misses,
                self.cache_fallbacks,
                self.cache_loads,
                self.cache_h2d_bytes,
            )
            for pair in self.lrc_pools:
                unique_hits, unique_total = self.cache_pair_unique[pair]
                reference_hits, reference_total = self.cache_pair_reference[pair]
                unique_ratio = 100.0 * unique_hits / unique_total if unique_total else 0.0
                reference_ratio = 100.0 * reference_hits / reference_total if reference_total else 0.0
                logger.info(
                    "[W2A8-LRC-POOL] layer=%s pair=%s U=%.4f%% R=%.4f%% unique_hits=%d unique_total=%d "
                    "reference_hits=%d reference_total=%d plan_failures=%d loads=%d h2d_bytes=%d",
                    self.layer_name,
                    pair,
                    unique_ratio,
                    reference_ratio,
                    unique_hits,
                    unique_total,
                    reference_hits,
                    reference_total,
                    self.cache_pair_plan_failures[pair],
                    self.cache_pair_loads[pair],
                    self.cache_pair_h2d_bytes[pair],
                )


class W2A8FullExpertPool(FullExpertPool):
    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        if not self.bindings:
            raise ValueError("W2A8 full pool requires at least one binding")
        max_bytes = {
            name: max(binding.host_store.full_layout.fields[name].total_bytes for binding in self.bindings)
            for name in self.bindings[0].host_store.full_layout.fields
        }
        device = self.bindings[0].device
        self.buffers = [
            {name: torch.empty(size, dtype=torch.uint8, device=device) for name, size in max_bytes.items()}
            for _ in range(2)
        ]
        self.views = [{}, {}]
        self.pending_h2d_bytes = {}
        self.tensors = self.buffers[0]
        if device.type == "npu":
            self.load_stream = torch.npu.Stream(device=device)
        self.owners = [None, None]

    def _view(self, binding, slot):
        if binding in self.views[slot]:
            return self.views[slot][binding]
        host = binding.host_store
        fields = {}
        for name, layout in host.full_layout.fields.items():
            if layout.total_bytes == 0:
                fields[name] = None
                continue
            value = self.buffers[slot][name][: layout.total_bytes]
            if name.endswith("row_scale"):
                rows = host.layer_spec.specs["gate_up" if name.startswith("gate") else "down"].rows
                value = value.reshape(-1, rows)
            fields[name] = value
        bank = {
            "expert_ids": host.full_layout.expert_ids,
            "fields": fields,
            "gate_w4": host.full_bank["gate_w4"].to(binding.device),
            "down_w4": host.full_bank["down_w4"].to(binding.device),
            "swiglu_limit": host.swiglu_limit,
            "activation_type": host.full_bank["activation_type"],
        }
        layer = ExpertWeightView(binding.layer, {"w2a8_full_ffn_bank": bank})
        weights = W2A8ExpertWeights(layer, host.layer_spec, physical_slots=True)
        result = {"w2a8_full_ffn_bank": bank, "w2a8_weights": weights}
        self.views[slot][binding] = result
        return result

    def _load(self, binding, slot, *, stream=None) -> int:
        if self.owners[slot] is binding:
            return 0
        self.owners[slot] = None
        result = self._view(binding, slot)
        bank = result["w2a8_full_ffn_bank"]
        context = torch.npu.stream(stream) if stream is not None else nullcontext()
        with context:
            for name, layout in binding.host_store.full_layout.fields.items():
                if layout.total_bytes == 0:
                    continue
                source = binding.host_store.full_bank["fields"][name]
                destination = bank["fields"][name].view(torch.uint8).reshape(-1)
                if isinstance(source, W2A8HostField):
                    source.copy_to(destination)
                else:
                    source = source.view(torch.uint8).reshape(-1)
                    destination.copy_(source, non_blocking=binding.device.type == "npu")
        if binding.device.type == "npu" and stream is None:
            torch.npu.current_stream(binding.device).synchronize()
        transferred = sum(layout.total_bytes for layout in binding.host_store.full_layout.fields.values())
        self.pending_h2d_bytes[binding] = transferred
        binding._last_h2d_bytes = transferred
        self.owners[slot] = binding
        return binding.num_experts

    def load_layer(self, binding):
        _, host_loads = super().load_layer(binding)
        slot = self.bindings.index(binding) % len(self.buffers)
        binding._last_h2d_bytes = self.pending_h2d_bytes.pop(binding, 0)
        return self.views[slot][binding], host_loads
