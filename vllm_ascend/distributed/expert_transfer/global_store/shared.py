# SPDX-License-Identifier: Apache-2.0
"""Single-container canonical byte mappings, without network weight copies."""

from __future__ import annotations

import ctypes
import mmap
import os
from dataclasses import dataclass

import torch

from ..expert_offload_utils import PreparedExpertTensor
from .owner import ExpertOwnerLayout
from .provider import GlobalExpertSourceProvider
from .types import ExpertLayerKey, NativeExpertLayout


# Linux UAPI (asm-generic/mman-common.h). Python 3.12 may omit the constant.
_MADV_POPULATE_READ = getattr(mmap, "MADV_POPULATE_READ", 22)


@dataclass(frozen=True)
class SharedShardDescriptor:
    layer_key: ExpertLayerKey
    owner_layout: ExpertOwnerLayout
    path: str
    nbytes: int
    fields: tuple[tuple[str, NativeExpertLayout, int], ...]


class MappedExpertShard:
    """Retain an OS mapping and exact native fields until all DMA is drained."""

    def __init__(self, descriptor, fd, region):
        self.descriptor = descriptor
        self.owner_layout = descriptor.owner_layout
        self.fd = fd
        self.region = region
        self._pinned_region: torch.Tensor | None = None
        self.prepared = {}
        data = torch.frombuffer(region, dtype=torch.uint8, count=descriptor.nbytes)
        intervals = []
        for name, layout, offset in descriptor.fields:
            size = self.owner_layout.num_owned_experts * layout.expert_bytes
            if name in self.prepared or offset < 0 or offset + size > descriptor.nbytes:
                raise ValueError("shared canonical fields exceed their region or repeat a name")
            intervals.append((offset, offset + size))
            rows = data.narrow(0, offset, size).view(self.owner_layout.num_owned_experts, layout.expert_bytes)
            self.prepared[name] = PreparedExpertTensor(rows, layout.expert_bytes, layout=layout)
        intervals.sort()
        if not intervals or any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("shared canonical fields must be nonempty and disjoint")

    @classmethod
    def allocate(cls, layer_key, owner_layout, layouts):
        """Allocate the final owner mapping without publishing any uninitialized bytes."""
        fields = []
        size = 0
        for name, layout in layouts.items():
            if layout is None:
                raise ValueError("shared publication requires prepared native layouts")
            fields.append((name, layout, size))
            size += owner_layout.num_owned_experts * layout.expert_bytes
        if not size:
            raise ValueError("shared publication requires a prepared owner shard")
        fd = os.memfd_create("vllm-expert-owner", os.MFD_CLOEXEC)
        region = None
        try:
            os.ftruncate(fd, size)
            region = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            descriptor = SharedShardDescriptor(
                layer_key, owner_layout, f"/proc/{os.getpid()}/fd/{fd}", size, tuple(fields)
            )
            return cls(descriptor, fd, region)
        except BaseException:
            if region is not None:
                region.close()
            os.close(fd)
            raise

    @classmethod
    def publish(cls, layer_key, store, *, local_touch=False):
        layouts = {name: item.layout for name, item in store.prepared.items()}
        mapped = cls.allocate(layer_key, store.owner_layout, layouts)
        try:
            for name, item in mapped.prepared.items():
                for row, expert_id in enumerate(store.owner_layout.expert_ids):
                    source = store.source(expert_id, name)
                    if local_touch:
                        # Keep first writes on the affinity-scoped owner thread, outside
                        # PyTorch's process-wide intra-op pool. Both spans are CPU bytes.
                        target = item.source_span(row)
                        if source.nbytes != target.nbytes:
                            raise ValueError("canonical expert byte counts differ")
                        ctypes.memmove(target.data_ptr, source.data_ptr, source.nbytes)
                    else:
                        item.data[row].copy_(source.byte_view)
            return mapped
        except BaseException:
            mapped.close()
            raise

    @classmethod
    def open(cls, descriptor, *, shared_write=False):
        flags = os.O_RDWR if shared_write else os.O_RDONLY
        fd = os.open(descriptor.path, flags | os.O_CLOEXEC)
        region = None
        try:
            if os.fstat(fd).st_size != descriptor.nbytes:
                raise ValueError("shared canonical region length differs from its manifest")
            # Pinning may fault pages for write. Use MAP_SHARED in that case
            # so registration cannot create a private copy of every peer shard.
            # After publication all workers treat these bytes as immutable.
            access = mmap.ACCESS_WRITE if shared_write else mmap.ACCESS_COPY
            region = mmap.mmap(fd, descriptor.nbytes, access=access)
            return cls(descriptor, fd, region)
        except BaseException:
            if region is not None:
                region.close()
            os.close(fd)
            raise

    def pin(self) -> None:
        """Register the complete mapping once in this worker's NPU context."""
        if self._pinned_region is None:
            data = torch.frombuffer(self.region, dtype=torch.uint8, count=self.descriptor.nbytes)
            torch.ops._C_ascend.register_pinned_host_mmap(data)
            self._pinned_region = data

    def prefault_read(self) -> bool:
        """Populate this process's peer PTEs without writing the private mapping."""
        try:
            self.region.madvise(_MADV_POPULATE_READ)
            return True
        except (AttributeError, OSError, ValueError):
            # Older kernels or restricted containers may reject the advice.
            # Read one byte per page, including any partial last page, without
            # materializing the shard or triggering a private copy on write.
            for offset in range(0, len(self.region), mmap.PAGESIZE):
                _ = self.region[offset]
            return False

    def source(self, expert_id, name):
        return self.prepared[name].source_span(self.owner_layout.local_row(expert_id))

    def close(self):
        if self._pinned_region is not None:
            torch.ops._C_ascend.unregister_pinned_host_mmap(self._pinned_region)
            self._pinned_region = None
        self.prepared.clear()
        if self.region is not None:
            self.region.close()
            self.region = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class StagedExpertSourceProvider(GlobalExpertSourceProvider):
    """Mapped bytes with the coordinator's double-buffered NPU transfer."""

    def __init__(self, directory, batch_transfer):
        super().__init__(directory)
        self.batch_transfer = batch_transfer
