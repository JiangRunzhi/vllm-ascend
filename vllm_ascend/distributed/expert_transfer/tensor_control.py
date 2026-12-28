# SPDX-License-Identifier: Apache-2.0
"""Fixed CPU packets for the serialized offload control group."""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist

from .global_routing import RankRoutingSnapshot

_ROUTES, _PLAN, _READY = range(3)
_FAILURES = ("global expert routing failed", "global expert plans disagree or failed", "expert materialization failed")
# The common int64 prefix is sequence, phase, bootstrap layer index, error bytes.
# Six phase-specific int64 fields follow. Payload units are int32 (or float32 bits).
_PREFIX = 4
_FIELDS = 6
_HEADER_WORDS = 2 * (_PREFIX + _FIELDS)
_MIN_ERROR_BYTES = 256


class TensorControl:
    """One reusable send/receive set per coordinator, shared by ALL layers and phases.

    Equal shapes even on errors and order mismatches let peers check headers
    before interpreting any payload. Only immutable snapshots escape a round.
    """

    def __init__(self, control, bindings):
        self.control = control
        self.layers = {b.layer_key: index for index, b in enumerate(bindings)}
        self.capacity = max(((b.num_slots + b.top_k - 1) // b.top_k) * b.top_k for b in bindings)
        slots = control.size * max(b.num_slots for b in bindings)
        words = max(slots + 2 * self.capacity, _MIN_ERROR_BYTES // 4)
        # Gloo may write from outside the callback's inference mode.
        with torch.inference_mode(False):
            self.send = torch.zeros(_HEADER_WORDS + words, dtype=torch.int32, device="cpu")
            self.receive = [torch.empty_like(self.send) for _ in range(control.size)]
        self.tx = self.send.numpy()
        self.header = self.tx[:_HEADER_WORDS].view(np.int64)
        self.data = self.tx[_HEADER_WORDS:]
        self.headers = [p.numpy()[:_HEADER_WORDS].view(np.int64) for p in self.receive]
        self.payloads = [p.numpy()[_HEADER_WORDS:] for p in self.receive]

    def _gather(self, receive, send):
        if self.control.failed:
            raise RuntimeError("expert offload control is failed; restart the workers")
        try:
            dist.all_gather(receive, send, group=self.control.group)
        except BaseException:
            self.control.failed = True
            raise

    def _exchange(self, binding, stage, failure):
        layer = self.layers.get(binding.layer_key, -1)
        if layer < 0:
            failure = f"rank={self.control.rank}: layer missing from offload bootstrap"
        length = 0
        if failure:
            message = failure.encode("utf-8", errors="replace")[:self.data.nbytes]
            length = len(message)
            self.data.view(np.uint8)[:length] = np.frombuffer(message, dtype=np.uint8)
        self.header[:_PREFIX] = self.control.sequence, stage, layer, length
        self.control.sequence += 1
        self._gather(self.receive, self.send)
        headers = [h.tolist() for h in self.headers]
        if any(h[:3] != headers[0][:3] for h in headers):
            self.control.failed = True
            raise RuntimeError("expert offload ranks entered different layers or protocol rounds")
        errors = [
            data.view(np.uint8)[:h[3]].tobytes().decode("utf-8", errors="replace")
            for h, data in zip(headers, self.payloads)
            if h[3]
        ]
        if errors:
            self.control.failed = True
            raise RuntimeError(_FAILURES[stage] + ": " + "; ".join(errors))
        return [h[_PREFIX:] for h in headers]

    def _pack_slots(self, binding, residency):
        # Bootstrap fixes vocabulary and geometry. log2phy is uniquely derived
        # by ExpertResidency.__post_init__, so compare every slot, without hashes.
        if (
            residency.layer_key != binding.layer_key
            or residency.num_experts != binding.num_experts
            or residency.ep_size != self.control.size
            or residency.num_slots != binding.num_slots
        ):
            raise ValueError("global residency differs from bound layer or geometry")
        count = self.control.size * binding.num_slots
        self.data[:count].reshape(self.control.size, binding.num_slots)[:] = residency.per_rank_experts
        return count

    def _agree_slots(self, count, message):
        if any(not np.array_equal(data[:count], self.data[:count]) for data in self.payloads):
            self.control.failed = True
            raise RuntimeError(message)

    @staticmethod
    def _write_routes(data, snapshot, count):
        if count:
            data[:count].reshape(len(snapshot.topk_ids), -1)[:] = snapshot.topk_ids
            if snapshot.router_scores is not None:
                data[count : 2 * count].view(np.float32).reshape(len(snapshot.topk_ids), -1)[:] = snapshot.router_scores

    def routes(self, binding, failure, previous, snapshot, *, prefill, captured, resident_only, tokens, rows):
        """Gather the committed map and real rows in EP rank order.

        ROUTES metadata: capture mode, resident-only mode, MC2 token count,
        MC2 padded rows per rank, real rows on this rank, local prefill flag.
        Eager DP batches may have different lengths on each rank.
        """
        self.tx.fill(0)
        slots = count = 0
        if not failure:
            try:
                slots = self._pack_slots(binding, previous)
                real = len(snapshot.topk_ids)
                count = real * binding.top_k
                if any(len(row) != binding.top_k for row in snapshot.topk_ids):
                    raise ValueError("route row width differs from the layer top-k")
                if (snapshot.router_scores is not None) != (not captured or bool(binding.lrc.router_weight)):
                    raise ValueError("route scores differ from the offload configuration")
                if resident_only and count > self.capacity:
                    raise ValueError("MC2 route count exceeds the admitted descriptor capacity")
                self.header[_PREFIX:] = (
                    captured,
                    resident_only,
                    tokens if resident_only else -1,
                    rows if resident_only else -1,
                    real,
                    prefill,
                )
                if count <= self.capacity:
                    self._write_routes(self.data[slots:], snapshot, count)
            except Exception as exc:
                failure = f"rank={self.control.rank}: {type(exc).__name__}: {exc}"
        fields = self._exchange(binding, _ROUTES, failure)
        if any(row[:4] != fields[0][:4] for row in fields) or (
            resident_only and any(row[4] != max(0, min(rows, tokens - rank * rows)) for rank, row in enumerate(fields))
        ):
            self.control.failed = True
            raise RuntimeError("expert offload ranks entered different execution modes or MC2 descriptors")
        self._agree_slots(slots, "expert offload ranks disagree on the committed global residency")
        if any(row[5] for row in fields):
            # Owner weights bypass LRC and all resident updates for global prefill.
            return [], True

        counts = [row[4] * binding.top_k for row in fields]
        largest = max(counts)
        if largest > self.capacity:
            # Only unbounded non-MC2 eager batches can exceed the fixed packet.
            # The common header determines the same extension size on every rank.
            with torch.inference_mode(False):
                send = torch.zeros(2 * largest, dtype=torch.int32, device="cpu")
                receive = [torch.empty_like(send) for _ in fields]
            self._write_routes(send.numpy(), snapshot, count)
            self._gather(receive, send)
            routes = [p.numpy() for p in receive]
        else:
            routes = [p[slots:] for p in self.payloads]
        snapshots = []
        for rank, (data, size) in enumerate(zip(routes, counts)):
            if rank == self.control.rank:
                snapshots.append(snapshot)
                continue
            ids = data[:size].reshape(-1, binding.top_k).tolist()
            scores = None
            if not captured or binding.lrc.router_weight:
                scores = data[size : 2 * size].view(np.float32).reshape(-1, binding.top_k).tolist()
            snapshots.append(
                RankRoutingSnapshot(rank, tuple(map(tuple, ids)), None if scores is None else tuple(map(tuple, scores)))
            )
        return snapshots, False

    def plan(self, binding, failure, use_full, placement):
        self.tx.fill(0)
        slots = 0
        if not failure:
            try:
                if placement is not None:
                    slots = self._pack_slots(binding, placement.residency)
                self.header[_PREFIX : _PREFIX + 2] = use_full, slots
            except Exception as exc:
                failure = f"rank={self.control.rank}: {type(exc).__name__}: {exc}"
        fields = self._exchange(binding, _PLAN, failure)
        if any(row != fields[0] for row in fields):
            self.control.failed = True
            raise RuntimeError("global expert plans disagree or failed")
        self._agree_slots(slots, "global expert plans disagree or failed")

    def ready(self, binding, failure, arrival):
        self.tx.fill(0)
        if arrival is not None:
            self.header[_PREFIX : _PREFIX + 2] = arrival
        fields = self._exchange(binding, _READY, failure)
        return [(row[0], row[1]) for row in fields] if arrival is not None else None
