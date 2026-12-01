# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import hashlib
import logging
import os
import socket
import threading
import time
import uuid
import weakref
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
    _use_nixl_agent,
    _wait_until,
)
from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from kvcr import (
    DURATION_METRIC,
    KVCR,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    KVCRBindings,
)
from kvcr.backends import unmanaged_storage as g4_module
from kvcr.backends.unmanaged_storage import (
    G4Availability,
    G4LoadStatus,
    G4Storage,
)
from kvcr.config import (
    G4DocaMemosOptions,
    G4FileOptions,
    G4ObjectOptions,
    G4Options,
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
)
from kvcr.identity import KV_VERSION, SharedBlockId
from kvcr.policy import G4FIFOPolicy, G4LRUPolicy
from kvcr.runtime import progress as progress_module
from kvcr.runtime.core import _KVCRCore
from kvcr.types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    InventoryEvent,
    KVCRStartupError,
    MemoryRef,
    PlacementAction,
    QueryStatus,
    RegionDescriptor,
)


def _stored_name(meta: object) -> str:
    text = str(meta)
    mode, sep, path = text.partition(":")
    if sep and path.startswith("/") and mode.replace(",", "").isalpha():
        return path
    return text


_PAYLOAD = b"01234567"


class _FakeAgent:
    def __init__(self, objects: dict[str, bytes], name: str) -> None:
        self.name = name
        self.objects = objects
        self.backends: dict[str, dict[str, str]] = {}
        self.queries: list[int] = []
        self.xfers: list[str] = []
        self.registrations: list[tuple[str, list[tuple]]] = []
        self.fail_if_longer_than: int | None = None
        self.fail_keys: set[str] = set()
        self.fail_register = False
        self.fail_writes = False
        self._operation = "READ"
        self._next_reg = 1
        self._local: tuple = ()
        self._remote: tuple = ()
        self._handles: dict[int, tuple] = {}
        self._active_meta = ""

    def get_plugin_list(self) -> list[str]:
        return ["POSIX", "OBJ", "DOCA_MEMOS"]

    def create_backend(self, backend: str, params: dict[str, str]) -> None:
        self.backends[backend] = dict(params)

    def get_backend_params(self, backend: str) -> dict[str, str]:
        return self.backends[backend]

    def query_memory(self, descs, backend: str, mem_type: str | None = None):
        del backend
        self.queries.append(len(descs))
        if (
            self.fail_if_longer_than is not None
            and len(descs) > self.fail_if_longer_than
        ):
            raise nixlBackendError("batch")
        if any(desc[3] in self.fail_keys for desc in descs):
            raise nixlBackendError("key")
        infos = []
        for desc in descs:
            blob = self._blob(desc[3])
            if blob is None:
                infos.append(None)
            elif mem_type == "OBJ":
                infos.append({})
            else:
                infos.append({"size": str(len(blob)), "mode": "0", "mtime": "0"})
        return infos

    def register_memory(self, descs, mem_type: str = "DRAM", backends=None):
        del backends
        if mem_type in ("FILE", "OBJ") and self.fail_register:
            self.objects.pop(_stored_name(descs[0][3]), None)
            raise RuntimeError("open failed")
        self.registrations.append((mem_type, list(descs)))
        handle = self._next_reg
        self._next_reg += 1
        return handle

    def deregister_memory(self, handle: int, backends=None) -> None:
        del handle, backends

    def get_xfer_descs(self, descs, mem_type: str | None = None):
        return ("xfer", mem_type, list(descs))

    def initialize_xfer(
        self,
        operation: str,
        local,
        remote,
        remote_agent: str,
        notif_msg: bytes = b"",
        backends=None,
    ) -> int:
        del remote_agent, notif_msg, backends
        self._operation = operation
        self._local = local
        self._remote = remote
        handle = len(self._handles) + 1
        meta = next(
            descs[0][3]
            for mem_type, descs in reversed(self.registrations)
            if mem_type in ("FILE", "OBJ")
        )
        self._handles[handle] = (operation, local, remote, meta)
        return handle

    def transfer(self, handle: int) -> str:
        operation = self._bind_handle(handle)
        self.xfers.append(operation)
        if operation == "WRITE" and self.fail_writes:
            return "ERR"
        return "DONE" if self._perform_copy() else "ERR"

    def check_xfer_state(self, handle: int) -> str:
        operation = self._bind_handle(handle)
        if operation == "WRITE" and self.fail_writes:
            return "ERR"
        return "DONE" if self._perform_copy() else "ERR"

    def _bind_handle(self, handle: int) -> str:
        operation, local, remote, meta = self._handles[handle]
        self._operation = operation
        self._local = local
        self._remote = remote
        self._active_meta = meta
        return operation

    def _blob(self, name: str) -> bytes | None:
        # A file write lands on a temp path and is renamed. The filesystem is
        # what a reader sees; the dict still serves object keys and fixtures.
        if type(name) is str and name.startswith("/"):
            try:
                return Path(name).read_bytes()
            except FileNotFoundError:
                pass
        return self.objects.get(name)

    def release_xfer_handle(self, handle: int) -> None:
        del handle

    def _perform_copy(self) -> bool:
        _tag, _mem, remote = self._remote
        _tag, _dram, local = self._local
        if len(local) != len(remote):
            return False
        lookup = _stored_name(self._active_meta)
        if self._operation == "WRITE":
            # S3 PUT replaces an object; it cannot write a range within one.
            if _mem == "OBJ" and any(offset != 0 for offset, _, _ in remote):
                return False
            blob = bytearray()
            for (addr, _dest_len, _dev), (offset, length, _remote) in zip(
                local, remote
            ):
                chunk = ctypes.string_at(addr, length)
                if offset == 0 and not blob:
                    blob = bytearray(chunk)
                    continue
                if len(blob) < offset + length:
                    blob.extend(b"\0" * (offset + length - len(blob)))
                blob[offset : offset + length] = chunk
            self.objects[lookup] = bytes(blob)
            if lookup.startswith("/"):
                Path(lookup).write_bytes(self.objects[lookup])
            return True
        stored = self._blob(lookup)
        if stored is None:
            return False
        for (addr, dest_len, _dev), (offset, length, _remote) in zip(local, remote):
            if dest_len < length or offset + length > len(stored):
                return False
            ctypes.memmove(addr, stored[offset : offset + length], length)
        return True


def _file_store(root: Path, agent: _FakeAgent, **kwargs: object) -> G4Storage:
    return G4Storage(
        block_size_bytes=kwargs.pop("block_size_bytes", 8),  # type: ignore[arg-type]
        file=G4FileOptions(prefix="kvcr", root=root),
        agent=agent,
        **kwargs,  # type: ignore[arg-type]
    )


def test_file_locator_names_the_block(tmp_path: Path) -> None:
    locator = g4_module._FileLocator(tmp_path, 16, "kvcr")
    key = BlockKey(b"block-hash")
    digest = hashlib.sha256(key).digest()
    assert Path(locator.location(key)) == (
        tmp_path
        / "kvcr"
        / str(KV_VERSION)
        / "16"
        / digest[:2].hex()
        / digest[2:4].hex()
        / digest[4:].hex()
    )


def test_prefix_becomes_the_shared_block_id_prefix(tmp_path: Path) -> None:
    key = BlockKey(b"block-hash")
    prefix = "tenant-a"
    expected = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=16, prefix=prefix
    )
    file_locator = g4_module._FileLocator(tmp_path, 16, prefix)
    object_locator = g4_module._ObjectLocator(prefix, 16)
    assert file_locator.block_id(key) == object_locator.block_id(key) == expected
    digest = hashlib.sha256(key).digest()
    assert Path(file_locator.location(key)) == (
        tmp_path
        / prefix
        / str(expected.version)
        / "16"
        / digest[:2].hex()
        / digest[2:4].hex()
        / digest[4:].hex()
    )
    assert object_locator.location(key) == expected.object_key(raw=True)


@pytest.mark.parametrize("prefix", ["", "ten/ant", "tenant a", ".."])
def test_storage_prefix_must_match_shared_block_id(prefix: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="prefix"):
        G4FileOptions(root=tmp_path, prefix=prefix)
    with pytest.raises(ValueError, match="prefix"):
        G4ObjectOptions(
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
            prefix=prefix,
        )
    with pytest.raises(ValueError, match="prefix"):
        G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix=prefix)


def test_g4_storage_options_require_a_prefix(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="prefix"):
        G4FileOptions(root=tmp_path)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="prefix"):
        G4ObjectOptions(  # type: ignore[call-arg]
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
        )
    with pytest.raises(TypeError, match="prefix"):
        G4DocaMemosOptions(device_name="/dev/nvme0n1")  # type: ignore[call-arg]


def _object_store(agent: _FakeAgent, **kwargs: object) -> G4Storage:
    return G4Storage(
        block_size_bytes=kwargs.pop("block_size_bytes", 8),
        obj=G4ObjectOptions(
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
            prefix="kvcr",
            **kwargs.pop("obj_options", {}),  # type: ignore[arg-type]
        ),
        agent=agent,
        **kwargs,  # type: ignore[arg-type]
    )


def _put(
    store: G4Storage,
    agent: _FakeAgent,
    block_hash: bytes,
    record: bytes,
) -> BlockKey:
    key = BlockKey(block_hash)
    agent.objects[store.location(key)] = record
    return key


def _runner(
    monkeypatch, *, slots=2, g4: G4Options | None = None, telemetry: bool = False
):
    reader = _FakeAgent({}, "reader")
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(8 * slots)
    destination = ctypes.create_string_buffer(8)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    options = g4 or G4Options(
        obj=G4ObjectOptions(
            prefix="kvcr",
            bucket="blocks",
            endpoint="http://unused",
            access_key="key",
            secret_key="secret",
        ),
    )
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 8)],
            enable_telemetry=telemetry,
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(destination), size=8)
        ],
        g4=options,
    )
    return runner, store, reader, local, destination


def test_fetch_populates_g2_and_delivery_reads_directly(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    key = _put(store, reader, b"block", b"01234567")
    assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    _poll_until(
        runner,
        lambda _: runner.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
    )
    handle = runner.fetch((key,))
    completed = _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    result = dict(completed)[handle][key]
    assert result.success
    assert local.raw[:8] == b"01234567"
    assert runner.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    runner.release((result.release_handle,))

    # A second cold key exercises G4 delivery without a preceding public fetch.
    cold = _put(store, reader, b"cold", b"abcdefgh")
    handle = runner.deliver(
        {cold: [MemoryRef(end_point_name="target", element_index=0)]}
    )
    completed = _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    assert dict(completed)[handle][cold].success
    assert destination.raw[:8] == b"abcdefgh"
    assert [h for h, _ in completed] == [handle]
    assert runner._core._g4_deliveries == {}
    assert cold not in runner._core._block_record_map
    assert local.raw[:8] == b"01234567"
    assert runner._core._outstanding_operations == 0


def test_g4_policy_keeps_g4_and_moves_local_dram() -> None:
    meta = BlockMeta(
        block_key=BlockKey(b"block"),
        size_bytes=8,
        access_count=0,
        last_access=None,
        resident_tiers=frozenset({CacheTier.LOCAL_G2, CacheTier.G4}),
    )
    for policy in (G4FIFOPolicy(), G4LRUPolicy()):
        assert policy.decide_eviction(meta, CacheTier.G4) == (
            PlacementAction.KEEP,
            None,
        )
        assert policy.decide_eviction(meta, CacheTier.LOCAL_G2) == (
            PlacementAction.MOVE_TO,
            CacheTier.G4,
        )


def _spill_runner(
    monkeypatch,
    *,
    policy=None,
    slots: int = 2,
    framework_slots: int = 4,
    max_cached_keys: int = 4096,
    telemetry: bool = False,
):
    reader = _FakeAgent({}, "reader")
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(8 * slots)
    primary = ctypes.create_string_buffer(8 * framework_slots)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    events: list[InventoryEvent] = []
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 8)],
            enable_telemetry=telemetry,
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, 8)],
        g4=G4Options(
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://unused",
                access_key="key",
                secret_key="secret",
            ),
            max_cached_keys=max_cached_keys,
        ),
        inventory_sink=events.append,
        policy=policy,
    )
    return runner, store, reader, local, primary, events


def _deposit(runner, key: BlockKey, index: int):
    handle = runner.deposit({key: [_mem_descriptor(index)]})
    return dict(_poll_until(runner, bool))[handle][key]


@pytest.mark.parametrize(
    ("policy", "moved_index"),
    [(G4FIFOPolicy(), 1), (G4LRUPolicy(), 0), (None, 0)],
    ids=["fifo", "lru", "default-lru"],
)
def test_g2_eviction_writes_g4_and_keeps_it(monkeypatch, policy, moved_index) -> None:
    runner, store, reader, local, primary, events = _spill_runner(
        monkeypatch, policy=policy
    )
    payloads = (b"aaaaaaaa", b"bbbbbbbb", b"cccccccc")
    primary.raw = b"".join(payloads)
    now = 0.0
    runner._core._clock = lambda: now
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))

    for index, key in enumerate(keys[:2]):
        assert _deposit(runner, key, index).success

    now = 1.0
    first_fetch = runner.fetch((keys[0],))
    first_claim = dict(_poll_until(runner, lambda done: first_fetch in dict(done)))[
        first_fetch
    ][keys[0]].release_handle
    now = 2.0
    second_fetch = runner.fetch((keys[1],))
    second_claim = dict(_poll_until(runner, lambda done: second_fetch in dict(done)))[
        second_fetch
    ][keys[1]].release_handle
    assert first_claim is not None and second_claim is not None
    runner.release((second_claim, first_claim))

    now = 3.0
    assert _deposit(runner, keys[2], 2).success
    moved = keys[moved_index]
    statuses = runner.query(keys)
    assert statuses.pop(moved_index) == (QueryStatus.FETCHABLE, CacheTier.G4)
    assert statuses == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert InventoryEvent((moved,), CacheTier.G4, False) in events
    assert reader.objects[store.location(moved)] == payloads[moved_index]

    # Filling the spilled block back into a full pool spills another G2 block.
    # The first G4 object stays.
    fetched = runner.fetch((moved,))
    result = dict(_poll_until(runner, lambda done: fetched in dict(done)))[fetched][
        moved
    ]
    assert result.success
    slot = result.descriptors[0].element_index
    assert local.raw[slot * 8 : (slot + 1) * 8] == payloads[moved_index]
    assert store.location(moved) in reader.objects
    assert sum(store.location(key) in reader.objects for key in keys) >= 2


def test_spills_trim_availability_without_queries(monkeypatch) -> None:
    runner, _store, reader, _local, primary, _events = _spill_runner(
        monkeypatch, framework_slots=8, max_cached_keys=2
    )
    primary.raw = b"abcdefgh" * 8
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(8))
    for index, key in enumerate(keys):
        assert _deposit(runner, key, index).success
    g4 = runner._core._g4
    assert len(reader.objects) == 6
    assert len(g4._available) == 2
    assert not g4._queries
    assert not g4._stores


def test_full_write_queue_sleeps_between_polls(monkeypatch):
    backend = object.__new__(g4_module._G4)
    backend._max_inflight_writes = 1
    backend._poll_interval_seconds = 0.001
    backend._write_lock = threading.Lock()
    backend._telemetry_lock = threading.Lock()
    backend._events = Counter()
    backend._timings = deque()
    backend._write_queue = [object()]
    backend._writing = True
    posted = SimpleNamespace(outcome=None, results=[True])
    item = SimpleNamespace(
        posted=posted,
        started_at=time.monotonic(),
        items=[SimpleNamespace(future=g4_module.Future())],
        deadline=time.monotonic() + 1,
        future=g4_module.Future(),
    )
    polls = []
    sleeps = []

    def post(inflight):
        if not inflight:
            inflight.append(item)

    def advance(writes):
        polls.append(writes)
        if len(polls) == 2:
            posted.outcome = True
            backend._write_queue.clear()

    backend._write_store = SimpleNamespace(_advance_writes=advance)
    backend._inflight_writes = []
    submitted: list = []
    backend._write_executor = SimpleNamespace(submit=lambda fn: submitted.append(fn))
    monkeypatch.setattr(backend, "_post_queued_writes", post)
    monkeypatch.setattr(g4_module.time, "sleep", sleeps.append)
    backend._run_writes()
    assert len(sleeps) == 1
    assert submitted == [backend._run_writes]
    submitted.pop()()
    assert item.items[0].future.result() is True


def test_immediate_spills_yield_before_the_queue_drains() -> None:
    backend = object.__new__(g4_module._G4)
    backend._max_inflight_writes = 1
    backend._poll_interval_seconds = 0.001
    backend._write_lock = threading.Lock()
    backend._telemetry_lock = threading.Lock()
    backend._events = Counter()
    backend._timings = deque()
    backend._writing = True
    backend._inflight_writes = []
    futures = [g4_module.Future() for _ in range(3)]
    backend._write_queue = [
        g4_module._QueuedWrite(
            BlockKey(f"k{index}".encode()),
            1,
            8,
            time.monotonic() + 5,
            future,
        )
        for index, future in enumerate(futures)
    ]
    calls: list[int] = []

    def post_writes(entries, deadline):
        calls.append(len(entries))
        posted = g4_module._PostedWrite(
            g4_module._ReadResources(None, None, None), deadline
        )
        posted.outcome = True
        posted.results = [True] * len(entries)
        return posted, list(range(len(entries)))

    backend._write_store = SimpleNamespace(
        _post_writes=post_writes, _advance_writes=lambda writes: None
    )
    submitted: list = []
    backend._write_executor = SimpleNamespace(submit=lambda fn: submitted.append(fn))
    backend._run_writes()
    assert calls == [1]
    assert len(backend._write_queue) == 2
    assert futures[0].result() is True
    assert not futures[1].done()
    assert submitted == [backend._run_writes]


class _HoldingWrites(_FakeAgent):
    def __init__(self) -> None:
        super().__init__({}, "reader")
        self.hold = True
        self.max_inflight = 0
        self._pending: set[int] = set()
        self.both = threading.Event()
        self.posted = threading.Event()

    def transfer(self, handle: int) -> str:
        operation = self._handles[handle][0]
        if operation == "WRITE" and self.hold:
            self._pending.add(handle)
            self.posted.set()
            self.max_inflight = max(self.max_inflight, len(self._pending))
            if len(self._pending) >= 2:
                self.both.set()
            self.xfers.append(operation)
            return "PROC"
        return super().transfer(handle)

    def check_xfer_state(self, handle: int) -> str:
        if self.hold and handle in self._pending:
            return "PROC"
        self._pending.discard(handle)
        return super().check_xfer_state(handle)


def test_concurrent_spills_post_both_writes_before_either_finishes(monkeypatch) -> None:
    reader = _HoldingWrites()
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(32)
    primary.raw = b"aaaaaaaa" + b"bbbbbbbb" + b"cccccccc" + b"dddddddd"
    agent = FakeNixlAgent()
    agent.state = "DONE"
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 8)],
            operation_timeout_ms=5000,
            abandon_timeout_ms=10000,
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, 8)],
        g4=G4Options(
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://unused",
                access_key="key",
                secret_key="secret",
            )
        ),
    )
    held = tuple(BlockKey(f"k{index}".encode()) for index in range(2))
    wide = BlockKey(b"wide")
    for index, key in enumerate(held):
        assert _deposit(runner, key, index).success

    # One admission needs both slots, so both resident blocks spill together.
    handle = runner.deposit({wide: [_mem_descriptor(2), _mem_descriptor(3)]})
    try:
        assert reader.both.wait(2)
        assert reader.max_inflight >= 2
    finally:
        reader.hold = False
    result = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle]
    assert result[wide].success
    for key, payload in zip(held, (b"aaaaaaaa", b"bbbbbbbb")):
        assert reader.objects[store.location(key)] == payload


def test_foreground_query_runs_during_a_held_spill(monkeypatch) -> None:
    reader = _HoldingWrites()
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(24)
    primary.raw = b"aaaaaaaa" + b"bbbbbbbb" + b"cccccccc"
    agent = FakeNixlAgent()
    agent.state = "DONE"
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 8)]),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, 8)],
        g4=G4Options(
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://unused",
                access_key="key",
                secret_key="secret",
            )
        ),
    )
    resident = (BlockKey(b"k0"), BlockKey(b"k1"))
    for index, key in enumerate(resident):
        assert _deposit(runner, key, index).success
    spill = runner.deposit({BlockKey(b"k2"): [_mem_descriptor(2)]})
    try:
        assert reader.posted.wait(2)
        before = len(reader.queries)
        assert runner.query((BlockKey(b"foreground"),)) == [
            (QueryStatus.FETCHING, CacheTier.G4)
        ]
        _wait_until(lambda: len(reader.queries) > before)
        assert reader.hold
        assert spill not in dict(runner.poll_completed())
    finally:
        reader.hold = False
    assert dict(_poll_until(runner, lambda done: spill in dict(done)))[spill][
        BlockKey(b"k2")
    ].success


def test_active_write_error_keeps_the_source_slot(monkeypatch) -> None:
    reader = _PendingObjectWriteAgent({}, "writer")
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(8)
    primary = ctypes.create_string_buffer(16)
    primary.raw = b"aaaaaaaa" + b"bbbbbbbb"
    agent = FakeNixlAgent()
    agent.state = "DONE"
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 8)],
            operation_timeout_ms=5000,
            abandon_timeout_ms=10000,
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, 8)],
        g4=G4Options(
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://unused",
                access_key="key",
                secret_key="secret",
            ),
            poll_interval_seconds=0.01,
        ),
    )
    kept = BlockKey(b"kept")
    assert _deposit(runner, kept, 0).success
    raised = threading.Event()
    original_advance = store._advance_writes

    def explode(posted):
        if posted:
            raised.set()
            raise RuntimeError("cached native write error")

    store._advance_writes = explode
    incoming = runner.deposit({BlockKey(b"incoming"): [_mem_descriptor(1)]})
    try:
        assert raised.wait(2)
        runner.poll_completed()
        assert local.raw[:8] == b"aaaaaaaa"
        residency = runner._core._block_record_map[kept].local_dram
        assert residency is not None and residency.claim_count > 0
        assert not runner._core._g4._stores[kept].done()
        assert incoming not in dict(runner.poll_completed())
    finally:
        store._advance_writes = original_advance
        reader.pending = False
    assert dict(_poll_until(runner, lambda done: incoming in dict(done)))[incoming][
        BlockKey(b"incoming")
    ].success
    assert reader.objects[store.location(kept)] == b"aaaaaaaa"


def test_failed_g4_spill_drops_the_local_copy(monkeypatch) -> None:
    runner, store, reader, _local, primary, _events = _spill_runner(monkeypatch)
    primary.raw = b"aaaaaaaa" + b"bbbbbbbb" + b"cccccccc"
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))
    runner._core._clock = lambda: 0.0
    reader.fail_writes = True
    for index, key in enumerate(keys[:2]):
        assert _deposit(runner, key, index).success
    assert _deposit(runner, keys[2], 2).success
    assert runner.query(keys) == [
        (QueryStatus.FETCHING, CacheTier.G4),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert reader.objects == {}
    assert store.location(keys[0]) not in reader.objects


@pytest.mark.parametrize("policy", [G4FIFOPolicy(), G4LRUPolicy()])
def test_g4_policy_requires_configured_g4(policy) -> None:
    local = ctypes.create_string_buffer(8)
    with pytest.raises(ValueError, match="requires configured G4"):
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            None,
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 8)]),
            local_dram=LocalDramOptions([("", ctypes.addressof(local), 8)]),
            policy=policy,
        )


def test_query_does_not_block_on_storage(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    key = BlockKey(b"missing")
    entered = threading.Event()
    release = threading.Event()
    original = store.query

    def blocked(keys):
        entered.set()
        assert release.wait(2)
        return original(keys)

    monkeypatch.setattr(store, "query", blocked)
    try:
        assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
        assert entered.wait(1)
        # A pending check is deduplicated and polling stays responsive.
        assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
        assert runner.poll_completed() == []
        assert len(runner._core._g4._queries) == 1
    finally:
        release.set()


def test_expired_g4_read_holds_the_pool_slot_until_the_transfer_stops(
    monkeypatch,
) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch, slots=1)
    key = _put(store, reader, b"slow", b"01234567")
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocked(slots, deadline=None):
        del slots, deadline
        entered.set()
        assert release.wait(2)
        finished.set()
        return g4_module.G4Load(
            (g4_module.G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline"),),
            0,
        )

    monkeypatch.setattr(store, "load_into", blocked)
    now = [0.0]
    runner._core._clock = lambda: now[0]
    try:
        handle = runner.fetch((key,))
        assert entered.wait(1)
        now[0] = 2.0
        assert runner.poll_completed() == []
        assert runner._core._g4._fills
        assert local.raw[:8] == bytes(8)
        release.set()
        completed = _poll_until(
            runner, lambda items: any(h == handle for h, _ in items)
        )
        assert finished.is_set()
        assert not dict(completed)[handle][key].success
        assert local.raw[:8] == bytes(8)
        assert runner._core._g4._fills == []
    finally:
        release.set()


def test_g4_missing_key_and_mixed_delivery_report_only_public_handle(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    missing = BlockKey(b"missing")
    malformed = BlockKey(b"bad")
    # Short on its own, so the missing key ahead of it is not what fails it.
    _put(store, reader, b"bad", b"short")
    handle = runner.deliver(
        {
            missing: [MemoryRef(end_point_name="target", element_index=0)],
            malformed: [MemoryRef(end_point_name="target", element_index=0)],
        }
    )
    completed = _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    assert [h for h, _ in completed] == [handle]
    assert not any(result.success for result in dict(completed)[handle].values())
    assert runner._core._outstanding_operations == 0
    _wait_until(lambda: not runner._core._g4._fills)


def test_mixed_g2_g4_delivery_joins_when_g4_finishes_first(monkeypatch) -> None:
    reader = _FakeAgent({}, "reader")
    store = _object_store(reader)
    monkeypatch.setattr(g4_module, "G4Storage", lambda *args, **kwargs: store)
    local = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(16)
    primary.raw = b"aaaaaaaa" + b"zzzzzzzz"
    agent = FakeNixlAgent()
    agent.state = "DONE"
    runner = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 8)]),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, 8)],
        g4=G4Options(
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://unused",
                access_key="key",
                secret_key="secret",
            )
        ),
    )
    local_key = BlockKey(b"local")
    assert _deposit(runner, local_key, 0).success
    g4_key = _put(store, reader, b"g4", b"bbbbbbbb")
    before = len(agent.transfers)
    agent.state = "PROC"
    handle = runner.deliver(
        {local_key: [_mem_descriptor()], g4_key: [_mem_descriptor(1)]}
    )
    _wait_until(
        lambda: (
            bool(runner._core._g4._deliveries)
            and runner._core._g4._deliveries[0][0].future.done()
        )
    )
    assert list(runner.poll_completed()) == []
    _wait_until(lambda: len(agent.transfers) >= before + 1)
    agent.state = "DONE"
    completed = _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    assert [h for h, _ in completed] == [handle]
    results = dict(completed)[handle]
    assert results[local_key].success
    assert results[g4_key].success
    assert primary.raw == b"aaaaaaaabbbbbbbb"
    assert runner._core._outstanding_operations == 0


def test_g4_rejects_multiple_pools(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    options = G4Options(
        obj=G4ObjectOptions(
            prefix="kvcr",
            bucket="blocks",
            endpoint="http://unused",
            access_key="key",
            secret_key="secret",
        ),
    )
    runner._core.pool_layouts = [("", 8), ("other", 8)]
    with pytest.raises(ValueError, match="one pool"):
        g4_module._G4(runner._core, options)
    runner._core.pool_layouts = [("", 8)]


def test_block_removed_between_query_and_fetch_fails_cleanly(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    key = _put(store, reader, b"gone", b"01234567")
    runner.query((key,))
    _poll_until(
        runner,
        lambda _: runner.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
    )
    del reader.objects[store.location(key)]

    handle = runner.fetch((key,))
    completed = _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    result = dict(completed)[handle][key]
    assert not result.success
    assert local.raw[:8] != b"01234567"
    _wait_until(lambda: not runner._core._g4._fills)
    # No stale availability or ready residency survives the failed read.
    assert key not in runner._core._g4._available
    assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    assert runner._core._outstanding_operations == 0


def test_g4_limits_follow_options(monkeypatch, tmp_path: Path) -> None:
    obj = G4ObjectOptions(
        prefix="kvcr",
        bucket="blocks",
        endpoint="http://unused",
        access_key="key",
        secret_key="secret",
    )
    with pytest.raises(ValueError, match="max_pending_queries"):
        G4Options(obj=obj, max_pending_queries=0)
    with pytest.raises(ValueError, match="poll_interval_seconds"):
        G4Options(obj=obj, poll_interval_seconds=0)
    with pytest.raises(ValueError, match="poll_interval_seconds"):
        G4Storage(
            obj=obj,
            agent=_FakeAgent({}, "fake"),
            poll_interval_seconds=False,  # type: ignore[arg-type]
        )

    options = G4Options(
        obj=obj,
        max_cached_keys=8,
        max_pending_queries=2,
        max_pending_fills=1,
        max_inflight_writes=4,
        max_read_batch=3,
        poll_interval_seconds=0.05,
    )
    runner, *_ = _runner(monkeypatch, g4=options)
    g4 = runner._core._g4
    assert (
        g4._max_cached_keys,
        g4._max_pending_queries,
        g4._max_pending_fills,
        g4._max_inflight_writes,
        g4._poll_interval_seconds,
    ) == (8, 2, 1, 4, 0.05)
    assert options.max_read_batch == 3
    store = _file_store(
        tmp_path,
        _FakeAgent({}, "fake"),
        poll_interval_seconds=0.2,
        max_read_batch=5,
    )
    assert store._poll_interval_seconds == 0.2
    assert store._max_read_batch == 5


def test_g4_bounds_queued_queries_and_fills(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    release = threading.Event()
    entered = threading.Event()
    original = store.query

    def blocked(keys):
        entered.set()
        assert release.wait(2)
        return original(keys)

    monkeypatch.setattr(store, "query", blocked)
    g4._max_pending_queries = 2
    g4._max_pending_fills = 1
    g4._executor.submit(lambda: release.wait(2))
    try:
        runner.query((BlockKey(b"q0"),))
        assert entered.wait(1)
        for index in range(1, 5):
            runner.query((BlockKey(b"q%d" % index),))
        # The running check keeps its key. The rest share the call that is waiting.
        assert [len(batch) for batch in g4._queries.values()] == [1, 4]

        key = BlockKey(b"fill")
        ref = [g4_module._TransferRef("target", 0, "", framework=False)]
        assert g4.start_fill({key: ref}, float("inf"))
        assert not g4.start_fill({key: ref}, float("inf"))
        assert len(g4._fills) == 1
    finally:
        release.set()
        g4._fills.clear()


def test_fill_without_residency_fails_only_that_key(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    key = BlockKey(b"orphan")
    block = g4_module.G4LoadedBlock(key, g4_module.G4LoadStatus.LOADED, b"01234567")
    completed = []
    monkeypatch.setattr(
        runner._core,
        "_complete_local_dram_fill",
        lambda keys, **kwargs: completed.append((keys, kwargs["success"])),
    )
    assert key not in runner._core._block_record_map
    g4._finish_key(key, block, False)
    assert completed == [((key,), False)]


def test_pinned_round_trip_reuses_the_payload_registration() -> None:
    agent = _FakeAgent({}, "pinned")
    store = _object_store(agent)
    slot = ctypes.create_string_buffer(len(_PAYLOAD))
    address = ctypes.addressof(slot)
    store.attach_pinned(address, len(_PAYLOAD), (0,))
    slot.raw = _PAYLOAD
    key = BlockKey(b"pinned")
    assert store.store_from(key, address, len(_PAYLOAD))
    assert agent.objects[store.location(key)] == _PAYLOAD
    slot.raw = bytes(len(_PAYLOAD))
    loaded = store.load_into(((key, address, len(_PAYLOAD)),))
    assert loaded.blocks[0].status is G4LoadStatus.LOADED
    assert loaded.blocks[0].data is None
    assert slot.raw == _PAYLOAD
    assert [
        local[2][0]
        for operation, local, remote, _meta in agent._handles.values()
        if operation == "READ" and remote[2][0][1] == len(_PAYLOAD)
    ] == [(address, len(_PAYLOAD), 0)]
    assert [
        descs
        for kind, descs in agent.registrations
        if kind == "DRAM" and descs[0][0] == address
    ] == [[(address, len(_PAYLOAD), 0, "")]]
    store.close()


class _PendingObjectWriteAgent(_FakeAgent):
    pending = True

    def transfer(self, handle):
        if self.pending:
            self.xfers.append(self._bind_handle(handle))
            return "PROC"
        return super().transfer(handle)

    def check_xfer_state(self, handle):
        if self.pending:
            return "PROC"
        return super().check_xfer_state(handle)


@pytest.mark.parametrize("fail_write", [False, True])
def test_pinned_object_write_reads_directly_from_g2(fail_write, monkeypatch):
    agent = _PendingObjectWriteAgent({}, "object-writer")
    store = _object_store(agent)
    slot = ctypes.create_string_buffer(_PAYLOAD, len(_PAYLOAD))
    address = ctypes.addressof(slot)
    store.attach_pinned(address, len(slot), (0,))
    key = BlockKey(b"raw-object")

    def no_staging(*args, **kwargs):
        pytest.fail("pinned OBJ writes must not stage or copy the payload")

    monkeypatch.setattr(ctypes, "string_at", no_staging)
    monkeypatch.setattr(ctypes, "memmove", no_staging)
    posted, _accepted = store._post_writes([(key, address, len(slot))], None)
    assert posted is not None
    try:
        assert posted.outcome is None
        assert posted.holds_pinned
        assert posted.resources.buffer is None
        assert agent._remote[1] == "OBJ"
        assert len(agent._remote[2]) == 1
        assert agent._remote[2][0][:2] == (0, len(_PAYLOAD))
        assert agent._local[2] == [(address, len(_PAYLOAD), 0)]
    finally:
        monkeypatch.undo()
        agent.fail_writes = fail_write
        agent.pending = False
        assert store._wait_write(posted) == (not fail_write)
        store.detach_pinned()
        store.close()
    if fail_write:
        assert store.location(key) not in agent.objects
    else:
        assert agent.objects[store.location(key)] == _PAYLOAD


def test_expired_object_write_keeps_g2_pinned_until_native_completion():
    agent = _PendingObjectWriteAgent({}, "object-timeout")
    store = _object_store(agent)
    slot = ctypes.create_string_buffer(_PAYLOAD, len(_PAYLOAD))
    address = ctypes.addressof(slot)
    store.attach_pinned(address, len(slot), (0,))
    key = BlockKey(b"timeout")
    posted, _accepted = store._post_writes([(key, address, len(slot))], None)
    assert posted is not None
    try:
        posted.deadline = time.monotonic() - 1
        store._advance_write(posted)
        assert posted.outcome is None
        assert posted.holds_pinned
        assert posted.resources.buffer is None
        assert posted.resources.registrations
        assert store._pinned is not None
    finally:
        agent.pending = False
        assert store._wait_write(posted)
        store.detach_pinned()
        store.close()
    assert agent.objects[store.location(key)] == _PAYLOAD
    assert posted.resources.registrations == []


def test_load_into_rejects_a_short_object_before_touching_the_slot() -> None:
    agent = _FakeAgent({}, "pinned")
    store = _object_store(agent)
    slot = ctypes.create_string_buffer(b"retained", 8)
    address = ctypes.addressof(slot)
    store.attach_pinned(address, 8, (0,))
    key = _put(store, agent, b"short", b"abcd")
    loaded = store.load_into(((key, address, 8),))
    assert loaded.blocks[0].status is G4LoadStatus.FAILED
    assert slot.raw == b"retained"
    store.detach_pinned()
    store.close()


def test_query_reports_each_key_without_reading_payload(tmp_path: Path) -> None:
    agent = _FakeAgent({}, "fake")
    store = _file_store(tmp_path, agent, max_query_keys=2)
    present = [_put(store, agent, f"b{i}".encode(), _PAYLOAD) for i in range(4)]
    missing = BlockKey(b"gone")
    found = store.query([*present, missing])

    assert [item.status for item in found] == [
        G4Availability.AVAILABLE,
        G4Availability.AVAILABLE,
        G4Availability.AVAILABLE,
        G4Availability.AVAILABLE,
        G4Availability.MISSING,
    ]
    assert found[-1].reason == "not_found"
    assert agent.queries == [2, 2, 1]
    assert agent.xfers == []
    assert store.query(()) == []
    with pytest.raises(TypeError):
        store.query(b"abc")  # type: ignore[arg-type]


def test_query_splits_storage_errors_away_from_missing_objects() -> None:
    agent = _FakeAgent({}, "fake")
    store = _object_store(agent, max_query_keys=4)
    keys = [
        _put(
            store,
            agent,
            f"b{i}".encode(),
            _PAYLOAD,
        )
        for i in range(3)
    ]
    agent.fail_if_longer_than = 1
    found = store.query(keys)

    assert [item.status for item in found] == [G4Availability.AVAILABLE] * 3
    assert agent.queries == [3, 1, 2, 1, 1]
    agent.fail_if_longer_than = None
    agent.fail_keys.add(store.location(keys[1]))
    mixed = store.query([keys[0], keys[1]])
    assert mixed[0].status is G4Availability.AVAILABLE
    assert mixed[1].status is G4Availability.CHECK_FAILED
    assert mixed[1].reason == "storage_error"


def test_load_keeps_only_the_usable_prefix_and_rejects_bad_records(
    tmp_path: Path,
) -> None:
    agent = _FakeAgent({}, "fake")
    store = _file_store(tmp_path, agent)
    first = _put(store, agent, b"a", _PAYLOAD)
    hole = BlockKey(b"b")
    third = _put(store, agent, b"c", _PAYLOAD)
    loaded = store.load((first, hole, third))

    assert loaded.prefix_length == 1
    assert loaded.blocks[0].data == _PAYLOAD
    assert loaded.blocks[1].status is G4LoadStatus.MISSING
    assert loaded.blocks[2].status is G4LoadStatus.LOADED
    assert loaded.blocks[2].data == _PAYLOAD
    assert agent.xfers == ["READ"]

    # The name carries the block size, so a longer file is not this block.
    bad_key = BlockKey(b"bad")
    agent.objects[store.location(bad_key)] = _PAYLOAD + b"extra"
    rejected = store.load((bad_key,))
    assert rejected.prefix_length == 0
    assert rejected.blocks[0].status is G4LoadStatus.INCOMPATIBLE
    assert rejected.blocks[0].data is None

    short_key = BlockKey(b"short")
    agent.objects[store.location(short_key)] = b"abcd"
    short = store.load((short_key,))
    assert short.blocks[0].status is G4LoadStatus.INCOMPLETE
    assert short.blocks[0].data is None

    queries_before = len(agent.queries)
    malformed = store.query((BlockKey(b""),))
    assert malformed[0].reason == "malformed_key"
    assert len(agent.queries) == queries_before


def test_object_workers_share_raw_payloads_under_versioned_keys() -> None:
    shared = {}
    left = _object_store(_FakeAgent(shared, "writer"))
    reader = _FakeAgent(shared, "reader")
    right = _object_store(reader)
    key = BlockKey(b"shared")
    assert left.location(key) == right.location(key)
    assert "/raw-v1/8/" in left.location(key)
    shared[left.location(key)] = _PAYLOAD
    loaded = right.load((key,))
    assert loaded.prefix_length == 1
    assert loaded.blocks[0].data == _PAYLOAD
    assert len(reader.xfers) == 2
    other_size = _object_store(_FakeAgent(shared, "other"), block_size_bytes=16)
    assert other_size.location(key) != left.location(key)
    assert other_size.query((key,))[0].status is G4Availability.MISSING
    # The legacy framed-object location is never queried as a raw payload.
    legacy = BlockKey(b"legacy")
    shared["kvcr/" + hashlib.sha256(legacy).hexdigest()] = _PAYLOAD
    assert right.query((legacy,))[0].status is G4Availability.MISSING
    assert reader.backends["OBJ"]["accelerated"] == "false"


@pytest.mark.parametrize("size", [None, 0, -1, True, 1.5])
def test_object_storage_requires_a_known_positive_block_size(size):
    with pytest.raises(ValueError, match="block_size_bytes"):
        _object_store(_FakeAgent({}, "invalid"), block_size_bytes=size)


def test_object_size_metadata_rejects_mismatches_before_reading():
    agent = _FakeAgent({}, "size")
    store = _object_store(agent)
    key = BlockKey(b"size")
    result = store._one_info(key, {"size": "7"})
    assert result.status is G4Availability.CHECK_FAILED
    assert result.reason == "incompatible"
    assert agent.xfers == []


@pytest.mark.parametrize("size", [1, 7, 8])
def test_raw_objects_can_be_smaller_than_the_legacy_header(size):
    agent = _FakeAgent({}, "small")
    store = _object_store(agent, block_size_bytes=size)
    key = BlockKey(b"small")
    data = bytes(range(size))
    assert store.store(key, data)
    assert agent.objects[store.location(key)] == data
    assert store.load((key,)).blocks[0].data == data
    assert not store.store(key, data + b"x")
    store.close()


def test_object_options_forward_acceleration_and_file_root_must_be_a_directory(
    tmp_path: Path,
) -> None:
    agent = _FakeAgent({}, "fake")
    G4Storage(
        block_size_bytes=8,
        obj=G4ObjectOptions(
            prefix="kvcr",
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
            accelerated=True,
            region="us-east-1",
        ),
        agent=agent,
    )
    assert agent.backends["OBJ"]["accelerated"] == "true"
    assert agent.backends["OBJ"]["endpoint_override"] == "http://127.0.0.1:9000"
    assert agent.backends["OBJ"]["region"] == "us-east-1"
    with pytest.raises(ValueError, match="exactly one"):
        G4Options(
            file=G4FileOptions(prefix="kvcr", root=tmp_path),
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://127.0.0.1:9000",
                access_key="key",
                secret_key="secret",
            ),
        )
    with pytest.raises(ValueError, match="exactly one"):
        G4Storage(
            block_size_bytes=8,
            file=G4FileOptions(prefix="kvcr", root=tmp_path),
            obj=G4ObjectOptions(
                prefix="kvcr",
                bucket="blocks",
                endpoint="http://127.0.0.1:9000",
                access_key="key",
                secret_key="secret",
            ),
            agent=agent,
        )

    root = tmp_path / "file-root"
    root.write_bytes(b"x")
    file_agent = _FakeAgent({}, "file")
    files = _file_store(root, file_agent)
    assert files.query((BlockKey(b"a"),))[0].reason == ("inaccessible")
    assert file_agent.queries == []
    assert file_agent.backends["POSIX"]["use_aio"] == "true"


def test_missing_file_root_fails_store_without_creating_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing-root"
    agent = _FakeAgent({}, "fake")
    store = _file_store(missing, agent)
    assert store.store(BlockKey(b"block"), _PAYLOAD) is False
    assert not missing.exists()
    assert store.store_from(BlockKey(b"block"), 1, len(_PAYLOAD)) is False
    assert not missing.exists()


@pytest.mark.parametrize(
    ("backend_options", "params"),
    [
        ({}, {"use_aio": "true"}),
        ({"use_uring": "true"}, {"use_uring": "true"}),
    ],
)
def test_file_storage_registers_the_root_in_path_mode(
    tmp_path: Path, backend_options: dict[str, str], params: dict[str, str]
) -> None:
    agent = _FakeAgent({}, "file")
    store = G4Storage(
        block_size_bytes=8,
        file=G4FileOptions(
            root=tmp_path, prefix="kvcr", backend_options=backend_options
        ),
        agent=agent,
    )
    mount = tmp_path.expanduser().resolve()
    assert agent.registrations[0] == ("FILE", [(0, 0, 0, f"ro:{mount}")])
    assert agent.backends["POSIX"] == params
    store.close()


class _ProbeAgent:
    def __init__(self, name: str, config: object, *, deregister_result: object = None):
        self.name = name
        self.config = config
        self.backends: dict[str, dict[str, str]] = {}
        self.queries: list[tuple] = []
        self.registrations: list[tuple] = []
        self.deregistered: list[tuple] = []
        self.deregister_result = deregister_result
        self._plugins = ["POSIX"]

    def get_plugin_list(self) -> list[str]:
        return self._plugins

    def create_backend(self, name: str, params: dict[str, str]) -> None:
        self.backends[name] = dict(params)

    def get_backend_params(self, name: str) -> dict[str, str]:
        return self.backends[name]

    def query_memory(self, reg_list, backend, mem_type=None):
        self.queries.append((tuple(reg_list), backend, mem_type))
        return [{"size": "1"} if Path(item[3]).exists() else None for item in reg_list]

    def register_memory(self, reg_list, mem_type=None, backends=()):
        handle = object()
        self.registrations.append((tuple(reg_list), mem_type, list(backends), handle))
        return handle

    def deregister_memory(self, handle, backends=()):
        self.deregistered.append((handle, list(backends)))
        return self.deregister_result


def _patch_probe_agent(monkeypatch, *, deregister_result: object = None) -> dict:
    holder: dict[str, _ProbeAgent] = {}

    def create(name, config):
        agent = _ProbeAgent(name, config, deregister_result=deregister_result)
        holder["agent"] = agent
        return agent

    monkeypatch.setattr(g4_module, "nixl_agent", create)
    monkeypatch.setattr(g4_module, "nixl_agent_config", lambda **kwargs: kwargs)
    return holder


def _g4_file_client(tmp_path: Path, *, use_direct_io: bool = False) -> g4_module._G4:
    block_size = os.sysconf("SC_PAGE_SIZE") if use_direct_io else 8
    core = SimpleNamespace(
        _memory_regions=({}, {}),
        nixl_agent_name="worker",
        pool_layouts=[("", block_size)],
        config=KVCRConfig("worker", [("", block_size)]),
        _local_dram=None,
    )
    options = G4FileOptions(prefix="kvcr", root=tmp_path, use_direct_io=use_direct_io)
    return g4_module._G4(core, G4Options(file=options))


@pytest.mark.parametrize(
    ("use_direct_io", "mode"), [(False, "rw,create"), (True, "rw,create,direct")]
)
def test_g4_initialize_progress_opens_the_file_backend(
    tmp_path: Path, monkeypatch, use_direct_io: bool, mode: str
) -> None:
    holder = _patch_probe_agent(monkeypatch)
    client = _g4_file_client(tmp_path, use_direct_io=use_direct_io)
    progress = _FakeAgent({}, "progress")
    try:
        client.initialize_progress(SimpleNamespace(nixl_agent=progress))
        assert progress.backends["POSIX"] == {"use_aio": "true"}
        probe = (
            tmp_path.expanduser().resolve() / f"worker-g4_{threading.get_ident()}_test"
        )
        agent = holder["agent"]
        handle = agent.registrations[0][3]
        assert agent.name == "worker-g4"
        assert agent.config == {"backends": []}
        assert agent.backends["POSIX"] == {"use_aio": "true"}
        assert agent.queries == [(((0, 0, 0, str(probe)),), "POSIX", "FILE")]
        assert agent.registrations == [
            (((0, 0, 0, f"{mode}:{probe}"),), "FILE", ["POSIX"], handle)
        ]
        assert agent.deregistered == [(handle, ["POSIX"])]
        assert not any(
            mem_type == "FILE" for mem_type, _descs in progress.registrations
        )
        assert not probe.exists()
    finally:
        client.close()

    progress.backends["POSIX"] = {}
    client = _g4_file_client(tmp_path, use_direct_io=use_direct_io)
    try:
        with pytest.raises(ValueError, match="incompatible options"):
            client.initialize_progress(SimpleNamespace(nixl_agent=progress))
    finally:
        client.close()


def test_g4_probe_preserves_a_preexisting_file(tmp_path: Path, monkeypatch) -> None:
    holder = _patch_probe_agent(monkeypatch)
    probe = tmp_path / f"worker-g4_{threading.get_ident()}_test"
    probe.write_bytes(b"existing data")
    with pytest.raises(RuntimeError, match="already exists"):
        g4_module._probe_backend("POSIX", "worker-g4", {}, root=tmp_path)
    assert probe.read_bytes() == b"existing data"
    assert holder["agent"].registrations == []


def test_g4_probe_reports_a_registration_that_did_not_close(
    tmp_path: Path, monkeypatch
) -> None:
    holder = _patch_probe_agent(monkeypatch, deregister_result=False)
    client = _g4_file_client(tmp_path)
    probe = tmp_path.expanduser().resolve() / f"worker-g4_{threading.get_ident()}_test"
    progress = SimpleNamespace(nixl_agent=_FakeAgent({}, "progress"))
    with pytest.raises(RuntimeError, match="G4 probe registration did not close"):
        client.initialize_progress(progress)
    agent = holder["agent"]
    assert agent.deregistered == [(agent.registrations[0][3], ["POSIX"])]
    assert not probe.exists()


def test_g4_posix_probe_creates_and_removes_its_file(tmp_path: Path) -> None:
    opened = nixl_agent(
        f"g4-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "POSIX" not in opened.get_plugin_list():
        pytest.skip("NIXL POSIX plugin is unavailable")
    root = tmp_path / "probe-root"
    root.mkdir()
    name = f"worker-g4-{uuid.uuid4().hex[:8]}"
    g4_module._probe_backend("POSIX", name, {"use_aio": "true"}, root=root)
    assert not (root / f"{name}_{threading.get_ident()}_test").exists()


def test_g4_posix_probe_fails_for_an_unwritable_root(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("the superuser can create files in a mode 0555 directory")
    opened = nixl_agent(
        f"g4-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "POSIX" not in opened.get_plugin_list():
        pytest.skip("NIXL POSIX plugin is unavailable")
    root = tmp_path / "locked"
    root.mkdir()
    root.chmod(0o555)
    name = f"worker-g4-{uuid.uuid4().hex[:8]}"
    try:
        with pytest.raises(nixlBackendError):
            g4_module._probe_backend("POSIX", name, {"use_aio": "true"}, root=root)
        assert not (root / f"{name}_{threading.get_ident()}_test").exists()
    finally:
        root.chmod(0o755)


def test_g4_nixl_client_fails_for_an_unreachable_root(tmp_path: Path) -> None:
    probe = nixl_agent(
        f"g4-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "POSIX" not in probe.get_plugin_list():
        pytest.skip("NIXL POSIX plugin is unavailable")
    with pytest.raises(nixlBackendError):
        G4Storage(
            agent_name=f"worker-g4-missing-{uuid.uuid4().hex[:8]}",
            block_size_bytes=8,
            file=G4FileOptions(prefix="kvcr", root=tmp_path / "missing"),
        )


def test_g4_file_root_must_be_a_path() -> None:
    with pytest.raises(TypeError, match="must be a path"):
        G4FileOptions(prefix="kvcr", root="not-a-path")  # type: ignore[arg-type]


def test_g4_file_options_validate_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="backend must be non-empty"):
        G4FileOptions(prefix="kvcr", root=tmp_path, backend="")
    with pytest.raises(TypeError, match="backend options must map strings to strings"):
        G4FileOptions(prefix="kvcr", root=tmp_path, backend_options={"use_aio": True})


def test_use_direct_io_is_posix_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="POSIX file backend"):
        G4FileOptions(prefix="kvcr", root=tmp_path, backend="GDS", use_direct_io=True)
    with pytest.raises(ValueError, match="boolean"):
        G4FileOptions(prefix="kvcr", root=tmp_path, use_direct_io=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="page aligned"):
        G4Storage(
            file=G4FileOptions(prefix="kvcr", root=tmp_path, use_direct_io=True),
            block_size_bytes=8,
            agent=_FakeAgent({}, "direct"),
        )


def test_g4_file_delivery_with_framework_dram_only(tmp_path: Path) -> None:
    destination = ctypes.create_string_buffer(len(_PAYLOAD))
    options = G4FileOptions(prefix="kvcr", root=tmp_path)
    name = f"file-source-{uuid.uuid4().hex[:8]}"
    source = G4Storage(agent_name=name, file=options, block_size_bytes=len(_PAYLOAD))
    key = BlockKey(b"framework-delivery")
    try:
        assert source.store(key, _PAYLOAD)
    finally:
        source.close()

    runner = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig("target", [("", len(_PAYLOAD))]),
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(destination), size=len(_PAYLOAD))
        ],
        g4=G4Options(file=options),
    )
    try:
        assert runner._core._local_dram is None
        assert not (tmp_path / "target-g4_test").exists()
        handle = runner.deliver(
            {key: [MemoryRef(end_point_name="target", element_index=0)]}
        )
        completed = _poll_until(
            runner, lambda items: any(h == handle for h, _ in items)
        )
        assert dict(completed)[handle][key].success
        assert destination.raw == _PAYLOAD
    finally:
        runner.close()
    assert runner._core._g4.is_quiescent()


def test_g4_startup_failure_releases_the_unopened_agent(
    tmp_path: Path, monkeypatch
) -> None:
    agents: list[weakref.ReferenceType] = []

    def create(name, config):
        agent = nixl_agent(name, config)
        agents.append(weakref.ref(agent))
        return agent

    monkeypatch.setattr(g4_module, "nixl_agent", create)
    with pytest.raises(KVCRStartupError, match="NIXL_ERR_BACKEND"):
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            g4=G4Options(file=G4FileOptions(prefix="kvcr", root=tmp_path / "missing")),
        )
    assert len(agents) == 1
    assert agents[0]() is None


def test_kvcr_opens_g4_backend_on_the_progress_agent(monkeypatch) -> None:
    runner, *_rest = _runner(monkeypatch)
    progress = runner._core._progress.nixl_agent
    assert progress.backends["OBJ"]["bucket"] == "blocks"
    calls: list[str] = []
    monkeypatch.setattr(
        runner._core._g4, "close_progress", lambda: calls.append("close")
    )
    runner.close()
    assert calls == ["close"]


def test_removed_file_is_not_a_storage_error(tmp_path: Path) -> None:
    agent = _FakeAgent({}, "fake")
    store = _file_store(tmp_path, agent)
    key = _put(store, agent, b"gone", _PAYLOAD)
    agent.fail_register = True
    loaded = store.load((key,))
    assert loaded.blocks[0].status is G4LoadStatus.MISSING
    assert loaded.blocks[0].reason == "removed"
    assert loaded.blocks[0].data is None
    assert agent.xfers == []


@pytest.mark.parametrize("trim", [1, 4, 7])
def test_short_successful_object_reads_are_rejected(trim: int) -> None:
    class ShortReadAgent(_FakeAgent):
        def _perform_copy(self) -> bool:
            _tag, _mem, remote = self._remote
            _tag, _dram, local = self._local
            offset, length, _dev = remote[0]
            addr, _dest_len, _zero = local[0]
            meta = next(
                descs[0][3]
                for mem_type, descs in reversed(self.registrations)
                if mem_type == "OBJ"
            )
            blob = self.objects[meta]
            if offset >= len(blob):
                return False
            data = blob[offset : offset + length]
            ctypes.memmove(addr, data, len(data))
            return True

    agent = ShortReadAgent({}, "short")
    store = _object_store(agent)
    key = _put(store, agent, b"short", _PAYLOAD[:-trim])
    loaded = store.load((key,))
    assert loaded.prefix_length == 0
    assert loaded.blocks[0].data is None
    store.close()


def test_timeout_retains_buffers_until_release_succeeds() -> None:
    class PendingAgent(_FakeAgent):
        pending = True

        def __init__(self):
            super().__init__({}, "pending")
            self.deregistered = []

        def transfer(self, handle):
            return "PROC"

        def check_xfer_state(self, handle):
            return "PROC" if self.pending else "DONE"

        def release_xfer_handle(self, handle):
            if self.pending:
                raise RuntimeError("native read still active")

        def deregister_memory(self, handle, backends=None):
            self.deregistered.append(handle)

    agent = PendingAgent()
    store = _object_store(agent, operation_timeout_seconds=0.005)
    key = _put(store, agent, b"pending", _PAYLOAD)
    started = time.monotonic()
    try:
        loaded = store.load((key,))
        assert time.monotonic() - started < 0.2
        assert loaded.blocks[0].reason == "deadline"
        assert store._pending_cleanup[0].pinned is not None
        assert agent.deregistered == []
        with pytest.raises(RuntimeError, match="still active"):
            store.close()
        assert agent.deregistered == []
    finally:
        agent.pending = False
        store.close()
    assert len(agent.deregistered) == 2
    assert store._pending_cleanup == []


def test_persistent_native_error_holds_the_pinned_read_until_it_stops(
    tmp_path: Path,
) -> None:
    class StickyRead(_FakeAgent):
        def __init__(self) -> None:
            super().__init__({}, "sticky")
            self.stuck = True

        def transfer(self, handle: int) -> str:
            operation = self._bind_handle(handle)
            self.xfers.append(operation)
            if operation == "READ" and self.stuck:
                return "PROC"
            return super().transfer(handle)

        def check_xfer_state(self, handle: int) -> str:
            if self.stuck:
                raise nixlBackendError("cached")
            return super().check_xfer_state(handle)

        def release_xfer_handle(self, handle: int) -> None:
            # Native I/O still references the slot, so the release is refused.
            if self.stuck:
                raise RuntimeError("transfer is still in progress")

    agent = StickyRead()
    store = _file_store(tmp_path, agent, poll_interval_seconds=0.001)
    slot = ctypes.create_string_buffer(len(_PAYLOAD))
    address = ctypes.addressof(slot)
    store.attach_pinned(address, len(_PAYLOAD), (0,))
    key = BlockKey(b"sticky")
    agent.objects[store.location(key)] = _PAYLOAD
    loaded: list = []
    worker = threading.Thread(
        target=lambda: loaded.append(store.load_into(((key, address, len(_PAYLOAD)),)))
    )
    worker.start()
    try:
        worker.join(0.2)
        assert worker.is_alive(), "load returned while native I/O could still write"
        assert bytes(slot.raw) == bytes(len(_PAYLOAD))
    finally:
        agent.stuck = False
        worker.join(2)
    assert not worker.is_alive()
    assert loaded[0].blocks[0].status is G4LoadStatus.FAILED
    assert store._pending_cleanup == []
    store.close()


@pytest.mark.parametrize("failed_registration", [1, 2])
def test_failed_deregistration_is_retried_without_releasing_handle_twice(
    failed_registration,
) -> None:
    class DeregistrationAgent(_FakeAgent):
        failing = True

        def __init__(self):
            super().__init__({}, "deregister")
            self.releases = []
            self.deregistrations = []

        def release_xfer_handle(self, handle):
            self.releases.append(handle)

        def deregister_memory(self, handle, backends=None):
            self.deregistrations.append(handle)
            if self.failing and handle == failed_registration:
                raise RuntimeError("retry deregistration")

    agent = DeregistrationAgent()
    store = _object_store(agent)
    key = _put(store, agent, b"cleanup", _PAYLOAD)
    try:
        assert store.load((key,)).prefix_length == 0
        assert agent.releases == [1]
        assert store._pending_cleanup[0].handle is None
    finally:
        agent.failing = False
        store.close()
    assert agent.releases == [1]
    if failed_registration == 1:
        assert agent.deregistrations.count(2) == 1
    assert store._pending_cleanup == []


@pytest.mark.parametrize("raises", [False, True])
def test_failed_handle_release_keeps_registrations_until_retry(raises) -> None:
    class ReleaseAgent(_FakeAgent):
        failing = True

        def __init__(self):
            super().__init__({}, "release")
            self.deregistered = []

        def release_xfer_handle(self, handle):
            if self.failing:
                if raises:
                    raise RuntimeError("retry release")
                return False

        def deregister_memory(self, handle, backends=None):
            self.deregistered.append(handle)

    agent = ReleaseAgent()
    store = _object_store(agent)
    key = _put(store, agent, b"release", _PAYLOAD)
    try:
        assert store.load((key,)).prefix_length == 0
        assert len(store._pending_cleanup) == 1
        assert agent.deregistered == []
        with pytest.raises(RuntimeError, match="still active"):
            store.close()
        assert agent.deregistered == []
    finally:
        agent.failing = False
        store.close()
    assert len(agent.deregistered) == 2
    assert store._pending_cleanup == []


def test_posix_workers_query_and_load_shared_files(tmp_path: Path) -> None:
    probe = nixl_agent(
        f"g4-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "POSIX" not in probe.get_plugin_list():
        pytest.skip("NIXL POSIX plugin is unavailable")

    root = tmp_path / "share"
    root.mkdir()
    options = G4FileOptions(prefix="kvcr", root=root)
    size = len(_PAYLOAD)
    left = G4Storage(
        agent_name=f"g4-a-{uuid.uuid4().hex[:8]}", file=options, block_size_bytes=size
    )
    right = G4Storage(
        agent_name=f"g4-b-{uuid.uuid4().hex[:8]}", file=options, block_size_bytes=size
    )
    key = BlockKey(b"shared")
    assert left.location(key) == right.location(key)
    assert key.decode() not in left.location(key)
    digest = hashlib.sha256(key).digest()
    path = Path(left.location(key))
    assert path == (
        root
        / options.prefix
        / str(KV_VERSION)
        / str(size)
        / digest[:2].hex()
        / digest[2:4].hex()
        / digest[4:].hex()
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(_PAYLOAD)

    assert left.query((key,))[0].status is G4Availability.AVAILABLE
    assert left.query((key,))[0].size_bytes == path.stat().st_size
    loaded = right.load((key,))
    assert loaded.prefix_length == 1
    assert loaded.blocks[0].data == _PAYLOAD

    missing = BlockKey(b"missing")
    assert left.query((missing,))[0].status is G4Availability.MISSING

    short = BlockKey(b"short")
    short_path = Path(left.location(short))
    short_path.parent.mkdir(parents=True, exist_ok=True)
    short_path.write_bytes(b"abcd")
    assert left.query((short,))[0].reason == "incomplete"
    assert left.load((short,)).blocks[0].data is None

    longer = BlockKey(b"longer")
    longer_path = Path(left.location(longer))
    longer_path.parent.mkdir(parents=True, exist_ok=True)
    longer_path.write_bytes(_PAYLOAD + b"extra")
    assert right.load((longer,)).blocks[0].status is G4LoadStatus.INCOMPATIBLE
    assert right.load((longer,)).blocks[0].data is None

    second = BlockKey(b"second")
    second_path = Path(left.location(second))
    second_path.parent.mkdir(parents=True, exist_ok=True)
    second_path.write_bytes(_PAYLOAD)
    prefix = left.load((key, missing, second))
    assert prefix.prefix_length == 1
    assert prefix.blocks[0].data == _PAYLOAD
    assert prefix.blocks[1].status is G4LoadStatus.MISSING
    assert prefix.blocks[2].status is G4LoadStatus.LOADED
    assert prefix.blocks[2].data == _PAYLOAD

    # A store through the real POSIX plugin lands in the file layout, and another
    # worker reads it back.
    written = BlockKey(b"written")
    assert left.store(written, b"abcdefgh")
    assert Path(left.location(written)).read_bytes() == b"abcdefgh"
    assert right.load((written,)).blocks[0].data == b"abcdefgh"
    assert left.store(written, b"wrongsize") is False
    left.close()
    right.close()


@pytest.fixture
def moto_g4_source():
    # NIXL OBJ is the AWS C++ SDK, so mock_aws cannot see it. Moto's HTTP server can.
    boto3 = pytest.importorskip("boto3")
    pytest.importorskip("moto")
    from botocore.config import Config
    from moto.server import ThreadedMotoServer

    probe = nixl_agent(
        f"g4-obj-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "OBJ" not in probe.get_plugin_list():
        pytest.skip("NIXL OBJ plugin is unavailable")

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-east-1",
            config=Config(s3={"addressing_style": "path"}),
        )
        client.create_bucket(Bucket="blocks")
        options = G4ObjectOptions(
            prefix="kvcr",
            bucket="blocks",
            endpoint=endpoint,
            access_key="testing",
            secret_key="testing",
            region="us-east-1",
            backend_options={"req_checksum": "required", "resp_checksum": "required"},
        )
        yield options, client
    finally:
        server.stop()


def test_object_workers_query_and_load_a_moto_bucket(moto_g4_source) -> None:
    options, client = moto_g4_source
    left = G4Storage(
        agent_name=f"g4-obj-a-{uuid.uuid4().hex[:8]}", obj=options, block_size_bytes=8
    )
    right = G4Storage(
        agent_name=f"g4-obj-b-{uuid.uuid4().hex[:8]}", obj=options, block_size_bytes=8
    )

    def save(block_hash: bytes, body: bytes) -> BlockKey:
        key = BlockKey(block_hash)
        client.put_object(Bucket="blocks", Key=left.location(key), Body=body)
        return key

    key = save(b"shared", _PAYLOAD)
    assert left.location(key) == right.location(key)
    assert key.decode() not in left.location(key)

    found = left.query((key,))[0]
    assert found.status is G4Availability.AVAILABLE
    assert found.size_bytes is None
    loaded = right.load((key,))
    assert loaded.prefix_length == 1
    assert loaded.blocks[0].data == _PAYLOAD

    for trim in (1, 4, 7):
        block_hash = f"truncated-{trim}".encode()
        truncated = save(block_hash, _PAYLOAD[:-trim])
        rejected = right.load((truncated,))
        assert rejected.prefix_length == 0
        assert rejected.blocks[0].data is None

    missing = BlockKey(b"missing")
    assert left.query((missing,))[0].status is G4Availability.MISSING

    # Presence only: a short object stays available until the payload read.
    short = save(b"short", b"abcd")
    assert left.query((short,))[0].status is G4Availability.AVAILABLE
    assert left.query((short,))[0].size_bytes is None
    assert left.load((short,)).blocks[0].status is G4LoadStatus.FAILED
    assert left.load((short,)).blocks[0].data is None

    legacy = BlockKey(b"legacy")
    client.put_object(
        Bucket="blocks",
        Key=hashlib.sha256(legacy).hexdigest(),
        Body=_PAYLOAD,
    )
    assert right.query((legacy,))[0].status is G4Availability.MISSING

    magic = save(b"raw-magic", b"KVR1data")
    assert right.load((magic,)).blocks[0].data == b"KVR1data"

    second = save(b"second", _PAYLOAD)
    prefix = left.load((key, missing, second))
    assert prefix.prefix_length == 1
    assert prefix.blocks[0].data == _PAYLOAD
    assert prefix.blocks[1].status is G4LoadStatus.MISSING
    assert prefix.blocks[2].status is G4LoadStatus.LOADED
    assert prefix.blocks[2].data == _PAYLOAD


@pytest.mark.parametrize("block_size", [4096, 100 * 1024 * 1024])
def test_object_kvcr_spill_and_cold_fetch(moto_g4_source, block_size):
    options, _client = moto_g4_source
    _spill_and_cold_fetch(G4Options(obj=options), block_size)


@pytest.mark.parametrize("block_size", [4096, 100 * 1024 * 1024])
def test_file_kvcr_spill_and_cold_fetch(tmp_path: Path, block_size):
    probe = nixl_agent(
        f"g4-file-probe-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=[])
    )
    if "POSIX" not in probe.get_plugin_list():
        pytest.skip("NIXL POSIX plugin is unavailable")
    options = G4Options(file=G4FileOptions(root=tmp_path, prefix="kvcr"))
    _spill_and_cold_fetch(options, block_size)
    digest = hashlib.sha256(b"spill").digest()
    files = [
        path
        for path in (tmp_path / "kvcr" / str(KV_VERSION) / str(block_size)).rglob("*")
        if path.is_file()
    ]
    # Spilled blocks are raw payloads: no header, only the versioned name.
    assert [path.name for path in files] == [digest[4:].hex()]
    assert {path.stat().st_size for path in files} == {block_size}


def _spill_and_cold_fetch(g4: G4Options, block_size: int) -> None:
    key, filler = BlockKey(b"spill"), BlockKey(b"filler")
    payload = hashlib.shake_256(key).digest(block_size)
    framework = ctypes.create_string_buffer(block_size * 2)
    ctypes.memmove(ctypes.addressof(framework), payload, block_size)
    ctypes.memset(ctypes.addressof(framework) + block_size, 0xA5, block_size)
    source_pool = ctypes.create_string_buffer(block_size)
    target_pool = ctypes.create_string_buffer(block_size)
    output = ctypes.create_string_buffer(block_size)
    events = []

    def completed(runner, operation):
        result = dict(
            _poll_until(
                runner,
                lambda done: operation in dict(done),
                timeout=30,
            )
        )[operation]
        assert all(item.success for item in result.values())
        return result

    with ExitStack() as stack:

        def new_runner(pool, region, count):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            name = f"object-roundtrip-{uuid.uuid4().hex[:8]}"
            runner = KVCR(
                KVCRConfig(
                    name,
                    [("", block_size)],
                    nixl_listen_port=port,
                    operation_timeout_ms=30000,
                    abandon_timeout_ms=60000,
                ),
                KVCRBindings(inventory_sink=events.append),
                KVCRBackendConfigs(
                    framework_regions=[
                        RegionDescriptor(
                            addr=ctypes.addressof(region),
                            size=block_size,
                            count=count,
                        )
                    ],
                    local_dram=LocalDramOptions(
                        [
                            ("", ctypes.addressof(pool), block_size),
                        ]
                    ),
                    g4=g4,
                ),
            )
            stack.callback(runner.close)
            return runner, name

        source, source_name = new_runner(source_pool, framework, 2)
        completed(
            source,
            source.deposit(
                {
                    key: [
                        MemoryRef(
                            end_point_name=source_name,
                            element_index=0,
                        )
                    ]
                }
            ),
        )
        assert source.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        # A second deposit forces the only G2 slot to spill through KVCR.
        completed(
            source,
            source.deposit(
                {
                    filler: [
                        MemoryRef(
                            end_point_name=source_name,
                            element_index=1,
                        )
                    ]
                }
            ),
        )
        assert InventoryEvent((key,), CacheTier.G4, False) in events
        source.close()

        target, target_name = new_runner(target_pool, output, 1)
        fetched = completed(target, target.fetch((key,)))
        assert target.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        completed(
            target,
            target.deliver(
                {
                    key: [
                        MemoryRef(
                            end_point_name=target_name,
                            element_index=0,
                        )
                    ]
                }
            ),
        )
        assert output.raw == payload
        target.release((fetched[key].release_handle,))


class _BatchReadAgent(_FakeAgent):
    def __init__(self, states=()):
        super().__init__({}, "batch-reader")
        self.states = list(states)
        self.file_metadata = {}
        self.released = []
        self.deregistered = []
        self.active = False

    def register_memory(self, descs, mem_type="DRAM", backends=None):
        registration = super().register_memory(descs, mem_type, backends)
        if mem_type == "FILE":
            self.file_metadata.update(
                (device, _stored_name(meta)) for _, _, device, meta in descs
            )
        return registration

    def _perform_copy(self):
        for (address, length, _), (offset, remote_length, device) in zip(
            self._local[2], self._remote[2], strict=True
        ):
            assert length == remote_length
            blob = self._blob(self.file_metadata[device])
            if blob is None or offset + length > len(blob):
                return False
            ctypes.memmove(address, blob[offset : offset + length], length)
        return True

    def _step(self):
        state = self.states.pop(0) if self.states else "DONE"
        if isinstance(state, Exception):
            raise state
        if state == "DONE":
            state = "DONE" if self._perform_copy() else "ERR"
        if state not in ("PROC", "PEND"):
            self.active = False
        return state

    def transfer(self, handle):
        self.xfers.append(self._bind_handle(handle))
        self.active = True
        return self._step()

    def check_xfer_state(self, handle):
        self._bind_handle(handle)
        return self._step()

    def release_xfer_handle(self, handle):
        if self.active:
            raise RuntimeError("native I/O still references the pinned slots")
        self.released.append(handle)

    def deregister_memory(self, handle, backends=None):
        self.deregistered.append(handle)


def _batch_read(store, items, deadline):
    """Read ``(key, slot address, length)`` blocks with one transfer."""
    return store._read_batch(
        [(key, address, 0, length) for key, address, length in items], deadline
    )


@pytest.fixture
def batch_read_store(tmp_path):
    agent = _BatchReadAgent()
    store = _file_store(tmp_path, agent)
    slots = ctypes.create_string_buffer(b"?" * 40, 40)
    address = ctypes.addressof(slots) + 8
    store.attach_pinned(address, 24, (0,))
    keys = tuple(BlockKey(f"batch-{i}".encode()) for i in range(3))
    for i, key in enumerate(keys):
        agent.objects[store.location(key)] = bytes([65 + i]) * 8
    items = tuple((key, address + i * 8, 8) for i, key in enumerate(keys))
    try:
        yield store, agent, slots, items
    finally:
        store.close()
        store.detach_pinned()


@pytest.mark.parametrize("states", [[], ["PROC", "PEND", "DONE"]])
def test_read_batch_maps_every_block_to_its_pinned_slot(batch_read_store, states):
    store, agent, slots, items = batch_read_store
    agent.states = list(states)
    # Keys and destination addresses need not arrive in pool order.
    wanted = ((items[2][0], items[0][1], 8), items[1], (items[0][0], items[2][1], 8))
    assert _batch_read(store, wanted, time.monotonic() + 1)
    assert slots.raw == b"?" * 8 + b"C" * 8 + b"B" * 8 + b"A" * 8 + b"?" * 8
    assert agent.xfers == ["READ"]
    assert len(agent._handles) == 1
    assert agent.released == [1]
    assert agent.deregistered == [3]
    # Root mount, then the original G2 registration, then the batch files.
    assert [kind for kind, _ in agent.registrations] == ["FILE", "DRAM", "FILE"]
    devices = [desc[2] for desc in agent.registrations[-1][1]]
    assert len(set(devices)) == len(wanted)
    assert store._pending_cleanup == []


def test_read_batch_rejects_expired_deadline_before_posting(batch_read_store):
    store, agent, slots, items = batch_read_store
    with pytest.raises(TimeoutError, match="deadline"):
        _batch_read(store, items, time.monotonic() - 1)
    assert slots.raw == b"?" * 40
    assert agent.xfers == []
    assert agent._handles == {}
    assert len(agent.registrations) == 2


@pytest.mark.parametrize("failure", ["register", "initialize"])
def test_read_batch_cleans_up_before_submission_failure(
    batch_read_store, monkeypatch, failure
):
    store, agent, slots, items = batch_read_store
    if failure == "register":
        agent.fail_register = True
    else:

        def fail(*args, **kwargs):
            raise RuntimeError("could not initialize batch")

        monkeypatch.setattr(agent, "initialize_xfer", fail)
    assert not _batch_read(store, items, time.monotonic() + 1)
    assert slots.raw == b"?" * 40
    assert agent.released == []
    assert agent.deregistered == ([] if failure == "register" else [3])
    assert store._pending_cleanup == []


@pytest.mark.parametrize(
    "states",
    [
        ["ERR"],
        [RuntimeError("post failed"), "DONE"],
        ["PROC", nixlBackendError("poll failed"), "DONE"],
    ],
)
def test_read_batch_reports_transfer_errors_and_releases_resources(
    batch_read_store, states
):
    store, agent, _slots, items = batch_read_store
    agent.states = list(states)
    assert not _batch_read(store, items, time.monotonic() + 1)
    assert agent.released == [1]
    assert agent.deregistered == [3]
    assert store._pending_cleanup == []


def test_read_batch_can_fail_after_writing_part_of_the_batch(batch_read_store):
    store, agent, slots, items = batch_read_store
    agent.objects.pop(store.location(items[1][0]))
    assert not _batch_read(store, items, time.monotonic() + 1)
    assert slots.raw == b"?" * 8 + b"A" * 8 + b"?" * 24
    assert agent.released == [1]
    assert agent.deregistered == [3]


def test_load_into_recovers_per_key_after_a_real_batch_error(
    batch_read_store, monkeypatch
):
    store, agent, slots, items = batch_read_store
    agent.states = ["ERR"]
    transfer = agent.transfer

    def remove_after_query(handle):
        agent.objects.pop(store.location(items[1][0]))
        monkeypatch.setattr(agent, "transfer", transfer)
        return transfer(handle)

    monkeypatch.setattr(agent, "transfer", remove_after_query)
    loaded = store.load_into(items)
    assert [block.status for block in loaded.blocks] == [
        G4LoadStatus.LOADED,
        G4LoadStatus.MISSING,
        G4LoadStatus.LOADED,
    ]
    assert loaded.prefix_length == 1
    assert slots.raw == b"?" * 8 + b"A" * 8 + b"?" * 8 + b"C" * 8 + b"?" * 8
    assert agent.xfers == ["READ"] * 4
    assert len(agent.released) == 4


@pytest.mark.parametrize("mode", ["pending", "poll-errors", "cached-error"])
def test_read_batch_cannot_return_while_the_backend_can_write(
    batch_read_store, monkeypatch, mode
):
    store, agent, slots, items = batch_read_store
    started = threading.Event()
    observed = threading.Event()
    allow_completion = threading.Event()
    returned = threading.Event()
    results, errors = [], []
    now = [0.0]
    monkeypatch.setattr(
        g4_module,
        "time",
        SimpleNamespace(
            monotonic=lambda: now[0],
            sleep=time.sleep,
        ),
    )
    transfer = agent.transfer
    checks = [0]

    def post(handle):
        agent.states = ["PROC"]
        result = transfer(handle)
        started.set()
        return result

    def poll(handle):
        if not allow_completion.is_set():
            checks[0] += 1
            if checks[0] >= g4_module._QUIESCE_FAULTS + 2:
                observed.set()
            if mode != "pending":
                raise nixlBackendError("completion not yet observable")
            return "PEND"
        if mode == "cached-error":
            raise nixlBackendError("cached error survives completion")
        agent._bind_handle(handle)
        state = "DONE" if agent._perform_copy() else "ERR"
        agent.active = False
        return state

    release = agent.release_xfer_handle

    def finish_cached_error(handle):
        if mode == "cached-error" and allow_completion.is_set():
            # Native completion can become observable through release even
            # when NIXL keeps returning the cached polling error.
            agent._bind_handle(handle)
            assert agent._perform_copy()
            agent.active = False
        return release(handle)

    monkeypatch.setattr(agent, "transfer", post)
    monkeypatch.setattr(agent, "check_xfer_state", poll)
    monkeypatch.setattr(agent, "release_xfer_handle", finish_cached_error)

    def run():
        try:
            results.append(_batch_read(store, items, 1.0))
        except BaseException as error:
            errors.append(error)
        finally:
            returned.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(1)
        now[0] = 2.0  # The deadline expired while the backend still owns G2.
        assert observed.wait(1)
        assert not returned.wait(0.03), "batch returned before native I/O stopped"
        assert agent.released == []
        assert agent.deregistered == []
    finally:
        allow_completion.set()
        worker.join(2)
        assert not worker.is_alive()
    assert errors == []
    assert results == [mode == "pending"]
    assert slots.raw == b"?" * 8 + b"A" * 8 + b"B" * 8 + b"C" * 8 + b"?" * 8
    assert agent.released == [1]
    assert agent.deregistered == [3]
    assert store._pending_cleanup == []


def _posix_store_with_blocks(root: Path, count: int, block: int):
    store = G4Storage(
        block_size_bytes=block,
        file=G4FileOptions(prefix="kvcr", root=root),
        agent_name=f"batch-read-{uuid.uuid4().hex[:8]}",
    )
    slots = ctypes.create_string_buffer(block * (count + 1))
    address = ctypes.addressof(slots)
    store.attach_pinned(address, block * (count + 1), (0,))
    keys = [BlockKey(b"batch-%d" % i) for i in range(count)]
    for i, key in enumerate(keys):
        ctypes.memmove(address + i * block, bytes([65 + i]) * block, block)
        assert store.store_from(key, address + i * block, block)
    ctypes.memset(address, 0, block * (count + 1))
    return store, slots, address, keys


def test_load_into_reads_many_blocks_with_one_transfer(tmp_path: Path) -> None:
    block = 4096
    store, slots, address, keys = _posix_store_with_blocks(tmp_path, 5, block)
    reads = []
    initialize = store._agent.initialize_xfer

    def spy(operation, *args, **kwargs):
        reads.append(operation)
        return initialize(operation, *args, **kwargs)

    store._agent.initialize_xfer = spy
    wanted = [
        (keys[0], address, block),
        (keys[1], address + block, block),
        (BlockKey(b"batch-missing"), address + 2 * block, block),
        (keys[2], address + 3 * block, block),
        (keys[3], address + 4 * block, block),
    ]
    loaded = store.load_into(tuple(wanted))
    assert [b.status for b in loaded.blocks] == [
        G4LoadStatus.LOADED,
        G4LoadStatus.LOADED,
        G4LoadStatus.MISSING,
        G4LoadStatus.LOADED,
        G4LoadStatus.LOADED,
    ]
    assert loaded.prefix_length == 2
    assert reads == ["READ"]
    assert [slots.raw[i * block] for i in (0, 1, 3, 4)] == [65, 66, 67, 68]
    assert slots.raw[2 * block] == 0
    store.close()


def test_load_into_falls_back_to_single_reads_when_the_batch_fails(
    tmp_path: Path, monkeypatch
) -> None:
    block = 4096
    store, slots, address, keys = _posix_store_with_blocks(tmp_path, 3, block)
    real = store._read_batch
    monkeypatch.setattr(
        store,
        "_read_batch",
        lambda items, deadline, scratch=None: (
            len(items) == 1 and real(items, deadline, scratch)
        ),
    )
    loaded = store.load_into(
        tuple((key, address + i * block, block) for i, key in enumerate(keys))
    )
    assert [b.status for b in loaded.blocks] == [G4LoadStatus.LOADED] * 3
    assert [slots.raw[i * block] for i in range(3)] == [65, 66, 67]
    store.close()


def test_load_into_splits_large_loads_into_chunks(tmp_path: Path, monkeypatch) -> None:
    block = 4096
    store, slots, address, keys = _posix_store_with_blocks(tmp_path, 5, block)
    store._max_read_batch = 2
    sizes = []
    real = store._read_batch

    def spy(items, deadline, scratch=None):
        sizes.append(len(items))
        return real(items, deadline, scratch)

    monkeypatch.setattr(store, "_read_batch", spy)
    loaded = store.load_into(
        tuple((key, address + i * block, block) for i, key in enumerate(keys))
    )
    assert loaded.prefix_length == 5
    assert sizes == [2, 2, 1]
    assert [slots.raw[i * block] for i in range(5)] == [65, 66, 67, 68, 69]
    store.close()


def test_store_many_from_writes_blocks_with_one_transfer(tmp_path: Path) -> None:
    block = 4096
    store, slots, address, keys = _posix_store_with_blocks(tmp_path, 4, block)
    for i in range(4):
        ctypes.memmove(address + i * block, bytes([97 + i]) * block, block)
    writes = []
    initialize = store._agent.initialize_xfer

    def spy(operation, local, remote, *args, **kwargs):
        writes.append(operation)
        return initialize(operation, local, remote, *args, **kwargs)

    store._agent.initialize_xfer = spy
    fresh = [BlockKey(b"fresh-%d" % i) for i in range(4)]
    items = [(key, address + i * block, block) for i, key in enumerate(fresh)]
    # A block of the wrong size is refused without stopping the others.
    items.insert(2, (BlockKey(b"short"), address, block - 1))
    assert store.store_many_from(items) == [True, True, False, True, True]
    assert writes == ["WRITE"]
    for i, key in enumerate(fresh):
        assert Path(store.location(key)).read_bytes() == bytes([97 + i]) * block
    assert not Path(store.location(BlockKey(b"short"))).exists()
    assert not [
        path for path in tmp_path.rglob("*") if path.is_file() and path.name[0] == "."
    ]
    store.close()


def test_store_many_writes_raw_payloads_with_one_transfer(tmp_path: Path) -> None:
    block = 4096
    store, _slots, _address, _keys = _posix_store_with_blocks(tmp_path, 1, block)
    writes = []
    initialize = store._agent.initialize_xfer

    def spy(operation, *args, **kwargs):
        writes.append(operation)
        return initialize(operation, *args, **kwargs)

    store._agent.initialize_xfer = spy
    keys = [BlockKey(b"raw-%d" % i) for i in range(3)]
    items = [(key, bytes([48 + i]) * block) for i, key in enumerate(keys)]
    items.append((BlockKey(b"raw-bad"), b"too short"))
    assert store.store_many(items) == [True, True, True, False]
    assert writes == ["WRITE"]
    loaded = store.load(tuple(keys))
    assert [b.data for b in loaded.blocks] == [
        bytes([48 + i]) * block for i in range(3)
    ]
    store.close()


def test_queued_spills_are_posted_as_one_batch() -> None:
    backend = object.__new__(g4_module._G4)
    backend._max_inflight_writes = 5
    backend._write_lock = threading.Lock()
    backend._telemetry_lock = threading.Lock()
    backend._events = Counter()
    backend._timings = deque()
    queued = [
        g4_module._QueuedWrite(
            BlockKey(b"spill-%d" % i),
            1000 + i,
            8,
            time.monotonic() + 5,
            g4_module.Future(),
        )
        for i in range(7)
    ]
    backend._write_queue = list(queued)
    calls = []

    def post_writes(entries, deadline):
        calls.append([key for key, _address, _length in entries])
        posted = SimpleNamespace(outcome=None, results=[])
        return posted, list(range(len(entries)))

    backend._write_store = SimpleNamespace(_post_writes=post_writes)
    inflight: list = []
    backend._post_queued_writes(inflight)
    # Five blocks fit under max_inflight_writes; the rest wait in the queue.
    assert calls == [[item.key for item in queued[:5]]]
    assert [len(batch.items) for batch in inflight] == [5]
    assert len(backend._write_queue) == 2
    inflight[0].posted.results = [True, False, True, True, True]
    inflight[0].posted.outcome = False
    backend._resolve_batch(inflight[0])
    assert [item.future.result() for item in queued[:5]] == [
        True,
        False,
        True,
        True,
        True,
    ]


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_max_read_batch_must_be_a_positive_integer(value, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_read_batch"):
        _file_store(tmp_path, _FakeAgent({}, "fake"), max_read_batch=value)
    with pytest.raises(ValueError, match="max_read_batch"):
        G4Options(
            file=G4FileOptions(root=tmp_path, prefix="kvcr"), max_read_batch=value
        )


def _g4_records(runner):
    stats = runner.get_stats()
    assert stats is not None
    return stats.records


def test_deliver_from_g4_is_counted(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch, telemetry=True)
    key = _put(store, reader, b"block", b"01234567")
    runner.query((key,))
    _poll_until(
        runner,
        lambda _: runner.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
    )
    handle = runner.fetch((key,))
    result = dict(
        _poll_until(runner, lambda items: any(h == handle for h, _ in items))
    )[handle][key]
    assert result.success
    records = _g4_records(runner)
    assert ("counter", TRANSFER_BLOCKS_METRIC, 1, ("g4_deliver",)) in records
    assert ("counter", TRANSFER_BYTES_METRIC, 8, ("g4_deliver",)) in records
    assert any(
        kind == "histogram"
        and name == DURATION_METRIC
        and labels == ("g4_deliver", "success")
        for kind, name, _value, labels in records
    )
    gauges = {
        labels[0]: value
        for kind, name, value, labels in records
        if kind == "gauge" and name == STATE_METRIC and labels[0].startswith("g4_")
    }
    assert set(gauges) == {
        "g4_pending_queries",
        "g4_pending_fills",
        "g4_pending_stores",
        "g4_pending_direct",
        "g4_pending_read_bytes",
        "g4_pending_query_keys",
        "g4_queued_writes",
        "g4_inflight_writes",
    }
    runner.release((result.release_handle,))


def test_spill_to_g4_is_counted(monkeypatch) -> None:
    runner, _store, reader, _local, primary, _events = _spill_runner(
        monkeypatch, framework_slots=4, telemetry=True
    )
    primary.raw = b"abcdefgh" * 4
    for index in range(4):
        assert _deposit(runner, BlockKey(b"k%d" % index), index).success
    _wait_until(lambda: len(reader.objects) == 2)
    _wait_until(lambda: not runner._core._g4._stores)
    records = _g4_records(runner)
    spilled = sum(
        value
        for kind, name, value, labels in records
        if kind == "counter"
        and name == TRANSFER_BLOCKS_METRIC
        and labels == ("g4_spill",)
    )
    assert spilled == 2
    assert not any(
        name == DURATION_METRIC and labels == ("g4_spill", "failed")
        for _kind, name, _value, labels in records
    )


def test_checked_absent_block_is_a_miss_after_one_retry(monkeypatch) -> None:
    runner, _store, _reader, _local, _destination = _runner(monkeypatch)
    key = BlockKey(b"never-stored")
    assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    _poll_until(runner, lambda _: runner.query((key,)) == [(QueryStatus.MISS, None)])


def test_concurrent_spills_of_the_same_keys_never_expose_torn_files(
    tmp_path: Path,
) -> None:
    """Two workers spill the same keys with different bytes. Each file must be
    one writer's complete payload whenever it is visible: writes go to a temp
    name and are renamed over the published name."""
    block, count = 1 << 18, 16
    patterns = [bytes([65]) * block, bytes([66]) * block]
    writers = []
    for pattern in patterns:
        store = G4Storage(
            block_size_bytes=block,
            file=G4FileOptions(prefix="kvcr", root=tmp_path),
            agent_name=f"spill-{uuid.uuid4().hex[:8]}",
        )
        slots = ctypes.create_string_buffer(block * count)
        address = ctypes.addressof(slots)
        store.attach_pinned(address, block * count, (0,))
        for index in range(count):
            ctypes.memmove(address + index * block, pattern, block)
        writers.append((store, slots, address))
    keys = [BlockKey(b"shared-%d" % i) for i in range(count)]
    torn: list[tuple[int, bytes]] = []
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            for key in keys:
                try:
                    data = Path(writers[0][0].location(key)).read_bytes()
                except FileNotFoundError:
                    continue
                if data not in patterns:
                    torn.append((len(data), data[:4]))

    results: list[list[bool]] = [[], []]

    def spill(index: int) -> None:
        store, _slots, address = writers[index]
        results[index] = store.store_many_from(
            [(key, address + i * block, block) for i, key in enumerate(keys)]
        )

    watcher = threading.Thread(target=watch)
    threads = [threading.Thread(target=spill, args=(i,)) for i in range(2)]
    watcher.start()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    watcher.join()
    assert results == [[True] * count, [True] * count]
    assert torn == []
    for key in keys:
        assert Path(writers[0][0].location(key)).read_bytes() in patterns
    # Every temp file was renamed or removed.
    assert not [
        path
        for path in tmp_path.rglob("*")
        if path.is_file() and path.name.startswith(".")
    ]
    for store, _slots, _address in writers:
        store.close()


def test_direct_delivery_does_not_need_a_free_g2_slot(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch, slots=1)
    resident = BlockKey(b"resident")
    destination.raw = b"resident"
    assert _deposit(runner, resident, 0).success
    fetch = runner.fetch((resident,))
    claim = dict(_poll_until(runner, lambda done: fetch in dict(done)))[fetch][resident]
    cold = _put(store, reader, b"cold-direct", b"restored")
    try:
        handle = runner.deliver({cold: [_mem_descriptor()]})
        result = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle]
        assert result[cold].success
        assert destination.raw == b"restored"
        assert local.raw == b"resident"
        assert not runner._core._g4._stores
        assert runner._core._g4._pending_read_bytes == 0
    finally:
        runner.release((claim.release_handle,))


def test_direct_delivery_retains_destination_until_expired_read_stops(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    key = _put(store, reader, b"slow-direct", b"restored")
    started, release = threading.Event(), threading.Event()
    original = store.load_into
    now = [0.0]
    runner._core._clock = lambda: now[0]

    def held(slots, deadline):
        started.set()
        assert release.wait(2)
        return original(slots, deadline)

    monkeypatch.setattr(store, "load_into", held)
    try:
        handle = runner.deliver({key: [_mem_descriptor()]})
        assert started.wait(1)
        now[0] = 10.0
        assert runner.poll_completed() == []
        assert runner._core._outstanding_operations == 1
        assert runner._core._g4._pending_read_bytes == 8
    finally:
        release.set()
    result = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][key]
    assert not result.success
    assert result.reason == "deadline"
    assert destination.raw == b"restored"
    assert local.raw == bytes(len(local))
    assert runner._core._outstanding_operations == 0
    assert runner._core._g4._pending_read_bytes == 0


def test_direct_delivery_byte_limit_refuses_before_io(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._options = msgspec.structs.replace(g4._options, max_pending_read_bytes=7)
    key = _put(store, reader, b"over-budget", b"restored")
    before = len(reader.xfers)
    handle = runner.deliver({key: [_mem_descriptor()]})
    result = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][key]
    assert not result.success
    assert len(reader.xfers) == before
    assert g4._pending_read_bytes == 0
    assert not g4._deliveries


def test_direct_delivery_can_be_disabled(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._options = msgspec.structs.replace(g4._options, direct_delivery=False)
    key = _put(store, reader, b"staged", b"restored")
    handle = runner.deliver({key: [_mem_descriptor()]})
    result = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][key]
    assert result.success
    assert destination.raw == b"restored"
    assert runner.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert local.raw[:8] == b"restored"


def test_trusted_persisted_keys_skip_checks_and_forget_failed_reads(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._options = msgspec.structs.replace(g4._options, trust_own_writes=True)
    key = _put(store, reader, b"trusted", b"restored")
    g4._remember_persisted(key)
    assert runner.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
    assert reader.queries == []
    handle = runner.deliver({key: [_mem_descriptor()]})
    assert dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][
        key
    ].success
    assert reader.queries == []
    del reader.objects[store.location(key)]
    handle = runner.deliver({key: [_mem_descriptor()]})
    assert not dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][
        key
    ].success
    assert key not in g4._persisted
    assert key not in g4._available


def test_query_key_limit_and_timeout_allow_recompute(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._max_pending_query_keys = 2
    entered, release = threading.Event(), threading.Event()
    original = store.query

    def held(keys):
        entered.set()
        assert release.wait(2)
        return original(keys)

    monkeypatch.setattr(store, "query", held)
    keys = tuple(BlockKey(f"bounded-{i}".encode()) for i in range(5))
    try:
        assert runner.query(keys) == [
            (QueryStatus.FETCHING, CacheTier.G4),
            (QueryStatus.FETCHING, CacheTier.G4),
            *[(QueryStatus.MISS, None)] * 3,
        ]
        assert entered.wait(1)
        assert len(g4._querying) == 2
        for key in keys[:2]:
            g4._query_started[key] = time.monotonic() - 10
        assert runner.query(keys[:2]) == [(QueryStatus.MISS, None)] * 2
    finally:
        release.set()


def test_expired_spill_does_not_poison_a_healthy_batch(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    backend = runner._core._g4
    expired = g4_module._QueuedWrite(
        BlockKey(b"old"), 1, 8, time.monotonic() - 1, g4_module.Future()
    )
    healthy = g4_module._QueuedWrite(
        BlockKey(b"new"), 2, 8, time.monotonic() + 5, g4_module.Future()
    )
    backend._write_queue = [expired, healthy]
    submitted = []

    def post(entries, deadline):
        submitted.extend(entries)
        assert deadline is None  # The storage operation gets its own full budget.
        return SimpleNamespace(outcome=True, results=[True]), [0]

    monkeypatch.setattr(backend._write_store, "_post_writes", post)
    backend._post_queued_writes([])
    assert submitted == [(healthy.key, healthy.address, healthy.length)]
    assert expired.future.result() is False
    assert healthy.future.result() is True


def test_spill_deadline_is_independent_of_waiter(monkeypatch):
    runner, store, reader, local, primary, events = _spill_runner(monkeypatch)
    primary.raw = b"aaaaaaaa" + b"bbbbbbbb" + b"cccccccc"
    for index in range(2):
        assert _deposit(runner, BlockKey(f"deadline-{index}".encode()), index).success
    backend = runner._core._g4
    submitted = []
    monkeypatch.setattr(
        backend._write_executor, "submit", lambda *args: submitted.append(args)
    )
    runner._core._clock = lambda: 100.0
    runner._core._operation_deadline = lambda: 100.001
    runner.deposit({BlockKey(b"incoming-deadline"): [_mem_descriptor(2)]})
    assert submitted
    assert backend._write_queue[0].deadline - time.monotonic() > 0.5
    # Run the captured write slice so shutdown can release source claims.
    submitted[0][0]()


def test_full_pool_starts_a_bounded_window_of_spills(monkeypatch):
    runner, store, reader, local, primary, events = _spill_runner(
        monkeypatch, slots=16, framework_slots=17
    )
    primary.raw = b"abcdefgh" * 17
    for index in range(16):
        assert _deposit(runner, BlockKey(f"ahead-{index}".encode()), index).success
    backend = runner._core._g4
    release = threading.Event()
    backend._write_executor.submit(lambda: release.wait(2))
    try:
        handle = runner.deposit({BlockKey(b"ahead-incoming"): [_mem_descriptor(16)]})
        assert len(backend._stores) == 4  # At most a quarter of this small pool.
        assert len(runner._core._local_dram._pools._capacity_evictions) == 4
    finally:
        release.set()
    assert dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][
        BlockKey(b"ahead-incoming")
    ].success


def test_posix_read_batches_are_posted_before_waiting(batch_read_store, monkeypatch):
    store, agent, slots, items = batch_read_store
    store._max_read_batch = 1
    store._max_inflight_reads = 2
    pending = set()
    peak = 0
    original_poll = agent.check_xfer_state

    def post(handle):
        nonlocal peak
        pending.add(handle)
        peak = max(peak, len(pending))
        agent._bind_handle(handle)
        agent.active = True
        return "PROC"

    def poll(handle):
        assert len(pending) > 0
        pending.remove(handle)
        return original_poll(handle)

    monkeypatch.setattr(agent, "transfer", post)
    monkeypatch.setattr(agent, "check_xfer_state", poll)
    loaded = store.load_into(items)
    assert loaded.prefix_length == 3
    assert peak == 2
    assert not pending
    assert slots.raw == b"?" * 8 + b"A" * 8 + b"B" * 8 + b"C" * 8 + b"?" * 8


@pytest.mark.parametrize("use_direct_io", [False, True])
def test_direct_io_round_trip_uses_real_posix(tmp_path, use_direct_io, monkeypatch):
    import mmap
    import os

    block = os.sysconf("SC_PAGE_SIZE")
    store = G4Storage(
        agent_name=f"direct-test-{uuid.uuid4().hex[:8]}",
        file=G4FileOptions(prefix="kvcr", root=tmp_path, use_direct_io=use_direct_io),
        block_size_bytes=block,
        max_read_batch=1,
        max_inflight_reads=2,
    )
    register = store._agent.register_memory
    registered_modes = []

    def register_file(descs, mem_type="DRAM", **kwargs):
        created = []
        if mem_type == "FILE":
            # Registration receives paths, not caller-opened file descriptors.
            assert len({device for _offset, _length, device, _meta in descs}) == len(
                descs
            )
            for _offset, _length, _device, meta in descs:
                mode, path = meta.split(":", 1)
                flags = mode.split(",")
                registered_modes.append(mode)
                assert ("direct" in flags) == use_direct_io
                if flags[0] == "rw":
                    assert "create" in flags
                    assert not Path(path).exists()
                    created.append(Path(path))
        result = register(descs, mem_type, **kwargs)
        assert all(path.is_file() for path in created)
        return result

    monkeypatch.setattr(store._agent, "register_memory", register_file)
    with mmap.mmap(-1, block * 2) as slots:
        pinned = (ctypes.c_char * (block * 2)).from_buffer(slots)
        address = ctypes.addressof(pinned)
        try:
            store.attach_pinned(address, block * 2, (0,))
            keys = (BlockKey(b"direct-a"), BlockKey(b"direct-b"))
            slots[:] = b"a" * block + b"b" * block
            assert all(
                store.store_many_from(
                    tuple(
                        (key, address + i * block, block) for i, key in enumerate(keys)
                    )
                )
            )
            slots[:] = bytes(block * 2)
            loaded = store.load_into(
                tuple((key, address + i * block, block) for i, key in enumerate(keys))
            )
            assert loaded.prefix_length == 2
            assert slots[:] == b"a" * block + b"b" * block
            assert store.store(keys[0], b"c" * block)
            assert store.load((keys[0],)).blocks[0].data == b"c" * block
            store._max_read_batch = 2
            repeated = store.load_into(
                ((keys[0], address, block), (keys[0], address + block, block))
            )
            assert repeated.prefix_length == 2
            assert slots[:] == b"c" * (block * 2)
            if use_direct_io:
                bad = store.load_into(((keys[0], address + 1, block),))
                assert bad.blocks[0].reason == "unaligned"
            assert (
                "rw,create,direct" if use_direct_io else "rw,create"
            ) in registered_modes
            assert ("ro,direct" if use_direct_io else "ro") in registered_modes
        finally:
            assert store.detach_pinned()
            store.close()
            del pinned


@pytest.mark.parametrize(
    "name",
    [
        "max_inflight_reads",
        "max_pending_query_keys",
        "max_pending_read_bytes",
        "max_persisted_keys",
        "spill_ahead_blocks",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True])
def test_g4_new_limits_reject_invalid_values(tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        G4Options(file=G4FileOptions(prefix="kvcr", root=tmp_path), **{name: value})


def test_presence_checks_continue_while_a_read_is_blocked(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = store.load_into
    key = _put(store, reader, b"held-read", b"restored")

    def held(slots, deadline):
        entered.set()
        assert release.wait(2)
        return original(slots, deadline)

    monkeypatch.setattr(store, "load_into", held)
    try:
        handle = runner.deliver({key: [_mem_descriptor()]})
        assert entered.wait(1)
        absent = BlockKey(b"absent-during-read")
        assert runner.query((absent,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
        _poll_until(
            runner, lambda done: runner.query((absent,)) == [(QueryStatus.MISS, None)]
        )
        assert runner._core._g4._deliveries
    finally:
        release.set()
    assert dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][
        key
    ].success


def test_close_retains_direct_destination_until_read_stops(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = store.load_into
    key = _put(store, reader, b"close-direct", b"restored")

    def held(slots, deadline):
        entered.set()
        assert release.wait(5)
        return original(slots, deadline)

    monkeypatch.setattr(store, "load_into", held)
    try:
        runner.deliver({key: [_mem_descriptor()]})
        assert entered.wait(1)
        with pytest.raises(RuntimeError, match="still active"):
            runner.close()
        assert store._pinned is not None
        assert store._destinations
        assert not runner._core._g4.is_quiescent()
    finally:
        release.set()
    _wait_until(lambda: runner._core._g4._deliveries[0][0].future.done())
    runner.close()
    assert runner._core._g4.is_quiescent()
    assert not store._destinations
    assert store._pinned is None


def test_read_capacity_and_queue_latency_are_reported(monkeypatch):
    runner, store, reader, local, destination = _runner(monkeypatch, telemetry=True)
    g4 = runner._core._g4
    g4._options = msgspec.structs.replace(g4._options, max_pending_read_bytes=7)
    handle = runner.deliver({BlockKey(b"capacity-metric"): [_mem_descriptor()]})
    _poll_until(runner, lambda done: handle in dict(done))
    records = _g4_records(runner)
    assert ("counter", "kvcr_g4_events", 1, ("read_bytes_capacity",)) in records
    g4._options = msgspec.structs.replace(g4._options, max_pending_read_bytes=1024)
    key = _put(store, reader, b"timed-direct", b"restored")
    handle = runner.deliver({key: [_mem_descriptor()]})
    _poll_until(runner, lambda done: handle in dict(done))
    records = _g4_records(runner)
    for scope in ("g4_read_queue", "g4_read"):
        assert any(
            kind == "histogram" and name == DURATION_METRIC and labels[0] == scope
            for kind, name, value, labels in records
        )


def test_query_halving_stops_at_the_deadline() -> None:
    class SlowFailingAgent(_FakeAgent):
        def query_memory(self, descs, backend, mem_type=None):
            self.queries.append(len(descs))
            time.sleep(0.02)
            raise nixlBackendError("storage is hanging")

    agent = SlowFailingAgent({}, "slow")
    store = _object_store(agent, max_query_keys=8, operation_timeout_seconds=0.05)
    keys = [BlockKey(f"hung-{i}".encode()) for i in range(8)]
    found = store.query(keys)

    # Unbounded halving of 8 keys makes 15 calls.
    assert len(agent.queries) <= 5
    assert [item.status for item in found] == [G4Availability.CHECK_FAILED] * 8
    assert {item.reason for item in found} <= {"timeout", "storage_error"}
    assert "timeout" in {item.reason for item in found}


def test_breaker_opens_probes_and_recovers() -> None:
    breaker = g4_module._CheckBreaker(3, 1.0, 4.0)
    assert breaker.state(0.0) == "closed"
    assert breaker.record(False, 0.0) is None
    assert breaker.record(True, 0.0) is None  # A success resets the count.
    assert [breaker.record(False, 1.0) for _ in range(3)] == [
        None,
        None,
        "breaker_opened",
    ]
    assert breaker.state(1.5) == "open"
    # An older check finishing badly while open changes nothing.
    assert breaker.record(False, 1.5) is None
    assert breaker.state(2.0) == "probe"
    breaker.begin_probe()
    assert breaker.state(100.0) == "open"  # One probe at a time.
    assert breaker.record(False, 2.0, probe=True) == "breaker_reopened"
    assert breaker.state(3.9) == "open"  # The wait doubled to 2 s.
    assert breaker.state(4.0) == "probe"
    breaker.begin_probe()
    assert breaker.record(False, 4.0, probe=True) == "breaker_reopened"
    breaker.begin_probe()
    breaker.record(False, 8.0, probe=True)
    assert breaker.state(8.0 + 4.0) == "probe"  # Capped at 4 s.
    breaker.begin_probe()
    assert breaker.record(True, 12.0, probe=True) == "breaker_closed"
    assert breaker.state(12.0) == "closed"
    # Closing resets the wait.
    for _ in range(3):
        breaker.record(False, 20.0)
    assert breaker.state(20.5) == "open"
    assert breaker.state(21.0) == "probe"


def test_failing_storage_opens_the_breaker_and_skips_g4(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._breaker = g4_module._CheckBreaker(3, 0.2, 0.8)
    events: Counter[str] = Counter()
    monkeypatch.setattr(
        g4, "_event", lambda reason, count=1: events.update({reason: count})
    )
    calls: list[tuple] = []
    healthy = store.query
    down = [True]

    def query(keys):
        calls.append(keys)
        if down[0]:
            raise nixlBackendError("storage is down")
        return healthy(keys)

    monkeypatch.setattr(store, "query", query)
    for index in range(3):
        key = BlockKey(b"down-%d" % index)
        assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
        _poll_until(runner, lambda _: not g4._queries)
    assert events["breaker_opened"] == 1

    # Open: a miss now, no storage call, and no read is started.
    seen = len(calls)
    key = BlockKey(b"after-open")
    assert runner.query((key,)) == [(QueryStatus.MISS, None)]
    assert len(calls) == seen
    assert events["check_skipped_breaker"] == 1
    ref = [g4_module._TransferRef("target", 0, "", framework=False)]
    assert not g4.start_fill({key: ref}, float("inf"))
    assert events["read_skipped_breaker"] == 1
    assert g4._fills == []

    # The first probe fails and the wait doubles.
    time.sleep(0.25)
    assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    assert events["breaker_probe"] == 1
    _poll_until(runner, lambda _: not g4._queries)
    assert events["breaker_reopened"] == 1
    assert len(calls) == seen + 1
    assert runner.query((key,)) == [(QueryStatus.MISS, None)]

    # Storage is back. The next probe closes the breaker.
    down[0] = False
    time.sleep(0.45)
    assert runner.query((key,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    _poll_until(runner, lambda _: not g4._queries)
    assert events["breaker_closed"] == 1
    present = _put(store, reader, b"present", b"01234567")
    assert runner.query((present,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
    _poll_until(
        runner,
        lambda _: runner.query((present,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
    )


def test_stuck_check_answers_new_keys_without_queueing(monkeypatch) -> None:
    runner, store, reader, local, destination = _runner(monkeypatch)
    g4 = runner._core._g4
    g4._operation_timeout = lambda: 0.05
    events: Counter[str] = Counter()
    monkeypatch.setattr(
        g4, "_event", lambda reason, count=1: events.update({reason: count})
    )
    entered, release = threading.Event(), threading.Event()
    original = store.query

    def held(keys):
        entered.set()
        assert release.wait(2)
        return original(keys)

    monkeypatch.setattr(store, "query", held)
    stuck = BlockKey(b"stuck")
    try:
        assert runner.query((stuck,)) == [(QueryStatus.FETCHING, CacheTier.G4)]
        assert entered.wait(1)
        time.sleep(0.08)
        runner.poll_completed()
        assert events["check_stalled"] == 1

        # A new key would only queue behind the stuck call: answer at once.
        queued = BlockKey(b"queued-behind")
        assert runner.query((queued,)) == [(QueryStatus.MISS, None)]
        assert g4._querying == {stuck}
        assert events["check_skipped_stalled"] == 1
    finally:
        release.set()
    _poll_until(runner, lambda _: not g4._queries)
    # The late finish is not counted as a success, so the failure stands.
    assert g4._breaker._failures == 1
    assert runner.query((queued,)) == [(QueryStatus.FETCHING, CacheTier.G4)]


def test_g4_memos_options_and_locator() -> None:
    memos = G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kv", num_tasks=64)
    with pytest.raises(ValueError, match="exactly one"):
        G4Options()
    with pytest.raises(ValueError, match="exactly one"):
        G4Options(memos=memos, file=G4FileOptions(prefix="kvcr", root=Path("/tmp")))
    G4Options(memos=memos)

    storage = G4Storage(
        memos=memos, agent=_FakeAgent({}, "fake"), block_size_bytes=4096
    )
    assert storage._backend == "DOCA_MEMOS"
    assert storage._backend_params == {"device_name": "/dev/nvme0n1", "num_tasks": "64"}
    key = BlockKey(b"hash")
    location = storage.location(key)
    digest = hashlib.sha256(key).hexdigest()
    object_name = f"{memos.prefix}/raw-v1/4096/{digest}"
    assert location == hashlib.sha256(object_name.encode()).digest()[:16].hex()
    assert location != storage.location(BlockKey(b"other"))

    with pytest.raises(ValueError, match="convert_key_to_128bit"):
        G4Storage(
            memos=G4DocaMemosOptions(
                prefix="kvcr",
                device_name="/dev/nvme0n1",
                backend_options={"convert_key_to_128bit": "true"},
            ),
            agent=_FakeAgent({}, "fake"),
            block_size_bytes=4096,
        )


@pytest.mark.parametrize("method", ["load", "load_into"])
def test_expired_read_skips_metadata_and_transfers(method):
    agent = _FakeAgent({}, "expired-read")
    store = _object_store(agent)
    key = _put(store, agent, b"expired", _PAYLOAD)
    destination = ctypes.create_string_buffer(len(_PAYLOAD))
    store.attach_pinned(ctypes.addressof(destination), len(_PAYLOAD), (0,))
    try:
        args = (
            (key,) if method == "load" else ((key, ctypes.addressof(destination), 8),)
        )
        result = getattr(store, method)(args, deadline=time.monotonic() - 1)
        assert result.blocks[0].reason == "deadline"
        assert result.blocks[0].status is G4LoadStatus.FAILED
        assert agent.queries == []
        assert agent.xfers == []
    finally:
        assert store.detach_pinned()
        store.close()


def test_read_deadline_stops_later_metadata_chunks(monkeypatch):
    agent = _FakeAgent({}, "expired-chunks")
    store = _object_store(agent, max_query_keys=1)
    keys = tuple(_put(store, agent, key, _PAYLOAD) for key in (b"first", b"second"))
    clock = [100.0]
    query = agent.query_memory

    def slow_query(*args):
        result = query(*args)
        clock[0] += 2
        return result

    monkeypatch.setattr(g4_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(agent, "query_memory", slow_query)
    result = store.load(keys, deadline=101.0)
    assert agent.queries == [1]
    assert agent.xfers == []
    assert [block.reason for block in result.blocks] == ["deadline", "deadline"]
    store.close()


def _unstarted_g4_core(local):
    return _KVCRCore(
        KVCRConfig(
            "g4-startup", [("", 8)], startup_timeout_seconds=1, nixl_listen_port=1
        ),
        KVCRBindings(),
        KVCRBackendConfigs(
            local_dram=LocalDramOptions([("", ctypes.addressof(local), 8)]),
            g4=G4Options(
                obj=G4ObjectOptions(
                    prefix="kvcr",
                    bucket="blocks",
                    endpoint="http://unused",
                    access_key="k",
                    secret_key="s",
                )
            ),
        ),
    )


def test_blocked_g4_startup_is_bounded_and_retains_resources(monkeypatch):
    monkeypatch.setattr(g4_module, "_probe_backend", lambda *args, **kwargs: None)
    entered, release = threading.Event(), threading.Event()
    store = _object_store(_FakeAgent({}, "startup"))
    owner = threading.current_thread()

    def create_store(**kwargs):
        assert threading.current_thread() is not owner
        entered.set()
        assert release.wait(5)
        return store

    monkeypatch.setattr(g4_module, "G4Storage", create_store)
    monkeypatch.setattr(progress_module, "_JOIN_TIMEOUT_SECONDS", 0.01)
    local = ctypes.create_string_buffer(8)
    with _use_nixl_agent(FakeNixlAgent()):
        core = _unstarted_g4_core(local)
        assert not entered.is_set()
        core._progress._startup_timeout_seconds = 0.02
        try:
            with pytest.raises(RuntimeError, match="initialization timed out"):
                core.start()
            assert entered.wait(1)
            with pytest.raises(RuntimeError, match="thread did not stop"):
                core.close()
            assert not core._g4._closed
            assert not store._closed
            assert not core.is_quiescent()
        finally:
            release.set()
            core._progress._thread.join(timeout=2)
            core.close()
    assert core.is_quiescent()
    assert store._closed
    assert store._pinned is None


@pytest.mark.parametrize("failed_lane", [0, 1, 2])
def test_partial_g4_startup_closes_created_lanes(monkeypatch, failed_lane):
    stores = []

    def create_store(**kwargs):
        if len(stores) == failed_lane:
            raise RuntimeError("storage initialization failed")
        store = _object_store(_FakeAgent({}, f"startup-{len(stores)}"))
        stores.append(store)
        return store

    monkeypatch.setattr(g4_module, "G4Storage", create_store)
    local = ctypes.create_string_buffer(8)
    with _use_nixl_agent(FakeNixlAgent()):
        core = _unstarted_g4_core(local)
        try:
            with pytest.raises(RuntimeError, match="storage initialization failed"):
                core.start()
        finally:
            with pytest.raises(RuntimeError, match="storage initialization failed"):
                core.close()
    assert core.is_quiescent()
    assert len(stores) == failed_lane
    assert all(store._closed and store._pinned is None for store in stores)


@pytest.mark.parametrize("backend", ["OBJ", "DOCA_MEMOS"])
@pytest.mark.parametrize("exists", [False, True])
def test_object_startup_probe_queries_without_mutating(monkeypatch, backend, exists):
    agent = _FakeAgent({}, "probe")
    calls = []
    params = {"custom_option": "value"}

    def query(descs, queried_backend, mem_type):
        calls.append((descs, queried_backend, mem_type))
        return [{} if exists else None]

    monkeypatch.setattr(g4_module, "nixl_agent", lambda *args: agent)
    monkeypatch.setattr(agent, "query_memory", query)
    g4_module._probe_backend(backend, "worker-g4", params, prefix="kvcr")
    assert agent.backends[backend] == params
    assert len(calls) == 1
    descs, queried_backend, mem_type = calls[0]
    assert (queried_backend, mem_type) == (backend, "OBJ")
    assert descs[0][:3] == (0, 0, 0)
    key = descs[0][3]
    if backend == "DOCA_MEMOS":
        assert len(bytes.fromhex(key)) == 16
    else:
        assert key.startswith("kvcr/worker-g4_test_")
    assert agent.registrations == []
    assert agent.xfers == []


@pytest.mark.parametrize("backend", ["OBJ", "DOCA_MEMOS"])
def test_object_startup_probe_propagates_access_errors(monkeypatch, backend):
    agent = _FakeAgent({}, "probe")

    def query(*args):
        raise nixlBackendError("access denied")

    monkeypatch.setattr(g4_module, "nixl_agent", lambda *args: agent)
    monkeypatch.setattr(agent, "query_memory", query)
    with pytest.raises(nixlBackendError):
        g4_module._probe_backend(backend, "worker-g4", {}, prefix="kvcr")


def test_startup_cleanup_releases_agents_in_chained_tracebacks() -> None:
    class Agent:
        pass

    agents = []

    def fail():
        agent = Agent()
        agents.append(weakref.ref(agent))
        raise RuntimeError("registration failed")

    def cleanup():
        try:
            fail()
        except RuntimeError as error:
            raise OSError("unlink failed") from error

    try:
        cleanup()
    except OSError as error:
        g4_module._clear_exception_frames(error)
        assert agents[0]() is None
