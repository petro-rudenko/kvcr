# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction and integration configuration for KVCR."""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import msgspec

from .identity import _storage_prefix
from .types import (
    BlockKey,
    InventoryEvent,
    LocalDramRegions,
    PoolBlockLayouts,
    RegionDescriptor,
)

InventorySink = Callable[[InventoryEvent], None]


def _validate_pool_layouts(pool_layouts: PoolBlockLayouts) -> None:
    if not pool_layouts:
        raise ValueError("pool_layouts must contain at least one pool")
    names = []
    for pool_name, block_size_bytes in pool_layouts:
        if not isinstance(pool_name, str):
            raise ValueError("pool_layouts pool name must be a string")
        if ":" in pool_name:
            raise ValueError("pool_layouts pool names cannot contain a colon")
        if type(block_size_bytes) is not int or block_size_bytes <= 0:
            raise ValueError("pool_layouts block size must be a positive integer")
        names.append(pool_name)
    if len(names) != len(set(names)):
        raise ValueError("pool_layouts pool names must be unique")
    if len(names) > 1 and "" in names:
        raise ValueError("pool_layouts cannot use an empty name with multiple pools")


def _string_map(options: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(options, Mapping) or any(
        type(key) is not str or type(value) is not str for key, value in options.items()
    ):
        raise TypeError("backend options must map strings to strings")
    return dict(options)


class LocalDramOptions(msgspec.Struct, frozen=True):
    pools: LocalDramRegions
    backend: str = "UCX"


# Early pinning optimization was considered, but its complexity outweighed the benefit.
class RemoteFWDramOptions(msgspec.Struct, frozen=True):
    eager_ctrl_connect: bool = True
    opportunistic_query: bool = False
    metadata_retry_interval_ms: int = 100
    backend: str = "UCX"


class G3Options(msgspec.Struct, frozen=True, kw_only=True):
    """Bounded file-backed cache storage owned by this KVCR process.

    Per-file capacity is rounded down to complete slots and must fit at least one.
    """

    paths: tuple[Path, ...]
    capacity_bytes_per_file: int
    backend: str = "GDS_MT"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)


class G4FileOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Shared filesystem G4 reads through a NIXL file backend.

    ``root`` is the mounted directory. Block hashes are mapped under it and are
    not the file path. The required ``prefix`` becomes ``SharedBlockId.prefix``
    and the first directory under ``root``. Files hold the raw
    payload under
    ``<prefix>/<version>/<block size>/<4 hex>/<4 hex>/<hash tail>``, with no
    header. The runner obtains the size from its pool; standalone G4Storage
    requires ``block_size_bytes``. POSIX is the verified backend.
    """

    root: Path
    prefix: str
    backend: str = "POSIX"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)
    # O_DIRECT for both POSIX reads and writes. Other file backends reject it.
    use_direct_io: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError("G4 file root must be a path")
        _storage_prefix(self.prefix)
        if type(self.backend) is not str or not self.backend:
            raise ValueError("G4 file backend must be non-empty")
        _string_map(self.backend_options)
        if type(self.use_direct_io) is not bool:
            raise ValueError("use_direct_io must be a boolean")
        if self.use_direct_io and self.backend != "POSIX":
            raise ValueError("use_direct_io requires the POSIX file backend")
        if self.use_direct_io and not getattr(os, "O_DIRECT", 0):
            raise ValueError("use_direct_io requires O_DIRECT support")


class G4ObjectOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Raw object-storage G4 payloads through the NIXL OBJ backend.

    ``endpoint`` is passed as NIXL ``endpoint_override``. ``accelerated`` is
    forwarded as the OBJ ``accelerated`` flag and is not probed from here.
    The required ``prefix`` becomes ``SharedBlockId.prefix`` and the first
    object-key segment. Keys include a format version and block
    size. The runner obtains the size from its pool; standalone G4Storage
    requires ``block_size_bytes``.
    """

    bucket: str
    endpoint: str
    access_key: str
    secret_key: str
    prefix: str
    region: str = ""
    session_token: str = ""
    accelerated: bool = False
    backend: str = "OBJ"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        _storage_prefix(self.prefix)

    def __repr__(self) -> str:
        # Keep credentials out of logs, traces and error messages.
        return (
            f"G4ObjectOptions(bucket={self.bucket!r}, endpoint={self.endpoint!r}, "
            "access_key='***', secret_key='***', "
            f"region={self.region!r}, prefix={self.prefix!r})"
        )


class G4DocaMemosOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Raw G4 payloads on an NVMe KV device through the NIXL DOCA_MEMOS backend.

    ``device_name`` is the NVMe KV device path. The required ``prefix`` is the first
    segment of the block name. Device keys are 16 bytes: kvcr derives each key
    from the block name, so ``convert_key_to_128bit`` is not needed.
    ``DRAM_SEG`` buffers (the G2 pool and framework CPU destinations) must be
    hugepage-backed. ``num_tasks`` and ``nguid`` are forwarded when set.
    """

    device_name: str
    prefix: str
    num_tasks: int | None = None
    nguid: str = ""
    backend: str = "DOCA_MEMOS"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        _storage_prefix(self.prefix)


class G4Options(msgspec.Struct, frozen=True, kw_only=True):
    """Shared G4 storage. Each block is identified by its hash.

    Reads, writes and presence checks use separate agents and workers. Queue
    limits bound admitted work; native transfers retain their buffers until done.
    """

    file: G4FileOptions | None = None
    obj: G4ObjectOptions | None = None
    memos: G4DocaMemosOptions | None = None
    max_query_keys: int = 64
    # Blocks read by one NIXL transfer. A larger load is split into transfers.
    max_read_batch: int = 64
    max_inflight_reads: int = 4
    max_cached_keys: int = 4096
    max_persisted_keys: int = 65536
    max_pending_queries: int = 16
    max_pending_query_keys: int = 65536
    max_pending_fills: int = 16
    max_pending_read_bytes: int = 64 * 1024**3
    # shortcut: fixed write depth, raise when a backend reports its queue depth.
    max_inflight_writes: int = 16
    # Keep several spills moving when a full G2 pool needs capacity.
    spill_ahead_blocks: int = 16
    direct_delivery: bool = True
    # Requires files/objects to remain immutable and retained by their owner.
    trust_own_writes: bool = False
    poll_interval_seconds: float = 0.001

    def __post_init__(self) -> None:
        if sum(source is not None for source in (self.file, self.obj, self.memos)) != 1:
            raise ValueError("configure exactly one G4 file, object or memos source")
        for name in (
            "max_query_keys",
            "max_read_batch",
            "max_inflight_reads",
            "max_cached_keys",
            "max_persisted_keys",
            "max_pending_queries",
            "max_pending_query_keys",
            "max_pending_fills",
            "max_pending_read_bytes",
            "max_inflight_writes",
            "spill_ahead_blocks",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"G4 {name} must be a positive integer")
        for name in ("direct_delivery", "trust_own_writes"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"G4 {name} must be a boolean")
        interval = self.poll_interval_seconds
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not 0 < interval < float("inf")
        ):
            raise ValueError("G4 poll_interval_seconds must be positive and finite")


class KVCRBackendConfigs(msgspec.Struct, frozen=True):
    framework_regions: list[RegionDescriptor] = msgspec.field(default_factory=list)
    local_dram: LocalDramOptions | None = None
    g3: G3Options | None = None
    remote_fw_dram: RemoteFWDramOptions = msgspec.field(
        default_factory=RemoteFWDramOptions
    )
    g4: G4Options | None = None


class TelemetryStats(Protocol):
    """Telemetry seam between KVCR and a framework-specific wrapper."""

    def increase_counter(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    def set_gauge(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    def observe_histogram(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    # Wrappers call these on returned interval snapshots. They aggregate
    # snapshots and reset their accumulator; KVCR only records and replaces
    # its current snapshot.
    def reduce(self) -> dict[str, int | float]: ...

    def is_empty(self) -> bool: ...


class FrameworkControl(Protocol):
    endpoint: str | None

    def send(self, endpoint: str, message: bytes) -> bool: ...

    def recv(self) -> list[tuple[bytes, float]]:
        """Return messages with their local time.monotonic() receipt timestamps."""
        ...

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        """Wait up to ``timeout`` for input or ``wake_fd``; True if either is ready."""
        ...


class KeyAdapter(Protocol):
    """Convert between KVCR storage keys and external key representations.

    ``BlockKey`` is the key KVCR uses for storage. A framework key is the key
    the framework uses to identify its stored blocks. Here, a router key means
    the external block hash published to the router (e.g. in Dynamo router, this
    is currently an unsigned 64-bit integer). Router's internal keys can be
    separate from this published hash.
    """

    def encode_to_framework(self, key: BlockKey) -> object: ...

    def decode_from_framework(self, framework_key: object) -> BlockKey: ...

    def encode_to_router(self, key: BlockKey) -> int | bytes: ...

    def decode_from_router(self, router_key: int | bytes) -> BlockKey: ...


class KVCRConfig(msgspec.Struct, frozen=True):
    nixl_agent_name: str
    pool_layouts: PoolBlockLayouts
    enable_telemetry: bool = False
    operation_timeout_ms: int = 1000
    abandon_timeout_ms: int = 5000
    capacity_low_watermark_percent: float = 0
    nixl_listen_port: int | None = None
    startup_timeout_seconds: int | None = None


class KVCRGuardConfig(msgspec.Struct, frozen=True):
    kvcr_service_socket_path: str
    guard_index: int
    compatibility_digest: str
