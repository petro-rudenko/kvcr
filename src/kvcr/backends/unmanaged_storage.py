# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Query, load, and store G4 blocks through NIXL.

File and object storage share this path. A query only checks the requested
keys. A load checks each stored block and returns that key's own outcome.
``prefix_length`` is only the leading run of loaded blocks. A store writes one
block. A file store writes a temporary file
and renames it over the block name once the write completes, so a reader never
sees a partial file. The runner transfers payloads into pre-registered G2 or
framework CPU destinations; standalone ``load`` and ``store`` still exchange
Python bytes. Configuration is in the developer guide.

Both hold the raw payload under a name that carries the optional prefix, the
layout version, the block size and the hash digest, so neither stores a header.
That prefix is ``SharedBlockId.prefix``. Payloads are checked on each load and
are not cached.
"""

import ctypes
import errno
import hashlib
import logging
import os
import stat
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import msgspec
from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from ..config import (
    G4FileOptions,
    G4DocaMemosOptions,
    G4ObjectOptions,
    G4Options,
    _validate_storage_prefix,
)
from ..identity import KV_VERSION, SharedBlockId
from ..runtime.core import (
    G4_EVENTS_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
)
from ..runtime.progress import (
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _TIMEOUT_RESULT,
    _KVCRProgress,
    _Op,
    _TransferRef,
)
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    OpEntryResult,
    OpEntryStatus,
    PlacementAction,
    PlacementDecision,
    PlacementFailure,
    Reason,
)

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore

logger = logging.getLogger(__name__)

_DEFAULT_MAX_QUERY_KEYS = 64
# Telemetry scopes. Reads serve either managed G2 or framework CPU buffers.
_SPILL_SCOPE = "g4_spill"
_DELIVER_SCOPE = "g4_deliver"
_QUERY_TTL_SECONDS = 1.0
# Consecutive failed or hung presence checks before G4 is skipped, and the
# wait before a single probe check. The wait doubles on each failed probe.
_BREAKER_FAILURES = 3
_BREAKER_MIN_BACKOFF_SECONDS = 1.0
_BREAKER_MAX_BACKOFF_SECONDS = 30.0
_DEFAULT_MAX_READ_BATCH = 64
# Blocks written by one NIXL transfer.
_MAX_BATCH_WRITE = 64
_DEFAULT_POLL_INTERVAL_SECONDS = 0.001
# A cached NIXL error repeats on every poll. Report it a few times, then park
# the transfer instead of holding the worker.
_QUIESCE_FAULTS = 2
# Keep the agent and its buffers alive even if a caller drops an unclosed store.
_RETAINED_READS: list[object] = []

# A block is identified by its hash. The hash is 1..256 bytes.
MAX_BLOCK_HASH_BYTES = 256

# Layout version of raw (headerless) object names. The name carries the block size.
_RAW_LAYOUT = "raw-v1"
# File names slice SHA-256(block key). "1b:" is 256 directories (about 4e5 files
# each at 1e8 blocks). "2b:2b:" stays near one file per leaf until billions of
# blocks share one version and block size.
DIR_LAYOUT = "2b:2b:"
_BLOCK_ID_HASH_BYTES = 32
_NAME_MAX = 255


@dataclass(eq=False)
class _ReadResources:
    agent: Any
    buffer: memoryview | None
    pinned: Any
    handle: Any = None
    registrations: list[Any] = field(default_factory=list)
    quiesced: bool = True


@dataclass
class _PostedWrite:
    resources: _ReadResources
    deadline: float
    outcome: bool | None = None
    # Caller memory stays reserved until this transfer is quiesced.
    holds_pinned: bool = False
    # One entry per block: temp path and published path, or None for objects.
    # The published name appears only after rename.
    staged: list[tuple[str, str] | None] = field(default_factory=list)
    # Per-block outcome, set with ``outcome`` once the transfer is finished.
    results: list[bool] = field(default_factory=list)
    faults: int = 0


def _unlink_temp(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("G4 temp file cleanup failed", exc_info=True)


def _publish_staged(posted: _PostedWrite, index: int) -> bool:
    staged = posted.staged[index]
    if staged is None:
        return True
    src, dst = staged
    try:
        # shortcut: no fsync, power loss can tear the file, fsync before replace.
        os.replace(src, dst)
    except OSError:
        logger.warning("G4 file publish failed", exc_info=True)
        return False
    posted.staged[index] = None
    return True


def _discard_staged(posted: _PostedWrite, index: int) -> None:
    staged = posted.staged[index]
    if staged is None:
        return
    posted.staged[index] = None
    _unlink_temp(staged[0])


class G4Availability(Enum):
    AVAILABLE = "available"
    MISSING = "missing"
    CHECK_FAILED = "check_failed"


class G4LoadStatus(Enum):
    LOADED = "loaded"
    MISSING = "missing"
    INCOMPLETE = "incomplete"
    INCOMPATIBLE = "incompatible"
    MALFORMED = "malformed"
    FAILED = "failed"


class G4QueryResult(msgspec.Struct, frozen=True, kw_only=True):
    key: BlockKey
    status: G4Availability
    size_bytes: int | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class G4LoadedBlock:
    key: BlockKey
    status: G4LoadStatus
    data: bytes | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class G4Load:
    """One outcome per requested key.

    ``prefix_length`` is the leading run of loaded blocks. Later keys still
    carry their own status and data.
    """

    blocks: tuple[G4LoadedBlock, ...]
    prefix_length: int


def _load_result(block: G4LoadedBlock | None, expired: bool) -> OpEntryResult:
    if expired or (block is not None and block.reason == "deadline"):
        return _TIMEOUT_RESULT
    if block is None:
        return _FAILED_RESULT
    if block.status is G4LoadStatus.LOADED:
        return _SUCCESS_RESULT
    if block.status is G4LoadStatus.MISSING:
        return OpEntryResult(
            OpEntryStatus.UNAVAILABLE, reason=Reason.NOT_RESIDENT.value
        )
    return OpEntryResult(OpEntryStatus.FAILED, reason=Reason.TRANSFER_FAILED.value)


def _parse_dir_layout(layout: str) -> tuple[int, ...]:
    """``2b:2b:`` is two directories of two hash bytes, then the rest as the name."""
    if type(layout) is not str or not layout.endswith(":"):
        raise ValueError("directory layout must look like '2b:2b:'")
    widths: list[int] = []
    for part in layout[:-1].split(":"):
        if (
            len(part) < 2
            or part[-1] != "b"
            or not part[:-1].isdigit()
            or part[0] == "0"
        ):
            raise ValueError(f"bad directory layout segment {part!r}")
        width = int(part[:-1])
        # Hex doubles the width. 128 bytes is 256 hex chars, past NAME_MAX.
        if width > _NAME_MAX // 2:
            raise ValueError("directory layout segment is too wide for a file name")
        widths.append(width)
    if not widths or sum(widths) >= _BLOCK_ID_HASH_BYTES:
        raise ValueError("directory layout leaves no file name")
    return tuple(widths)


_DIR_WIDTHS = _parse_dir_layout(DIR_LAYOUT)


def _raw_block_size(what: str, block_size_bytes: int | None) -> int:
    """Return the block size for raw storage.

    A raw payload has no header. The block size in the name is what separates
    workers.
    """
    if type(block_size_bytes) is not int or block_size_bytes < 1:
        raise ValueError(f"{what} requires a positive block_size_bytes")
    return block_size_bytes


def _shared_block_id(
    prefix: str, key: BlockKey, block_size_bytes: int
) -> SharedBlockId:
    return SharedBlockId(
        version=KV_VERSION,
        block_key=key,
        block_size_bytes=block_size_bytes,
        prefix=prefix,
    )


class _FileLocator:
    """Raw files ``<root>/<prefix>/<version>/<block size>/`` plus hash slices."""

    mem_type = "FILE"
    size_required = True
    # A short read fails the POSIX transfer, and the query reports the file size.
    tail_probe = False

    def __init__(
        self, root: Path, block_size_bytes: int | None, prefix: str = ""
    ) -> None:
        self.block_size_bytes = _raw_block_size("file storage", block_size_bytes)
        self._prefix = _validate_storage_prefix(prefix)
        self._mount = root
        self._widths = _DIR_WIDTHS

    def block_id(self, key: BlockKey) -> SharedBlockId:
        return _shared_block_id(self._prefix, key, self.block_size_bytes)

    def location(self, key: BlockKey) -> str:
        block_id = self.block_id(key)
        digest = hashlib.sha256(block_id.block_key).digest()
        path = self._mount
        if block_id.prefix:
            path /= block_id.prefix
        path /= str(block_id.version)
        path /= str(block_id.block_size_bytes)
        offset = 0
        for width in self._widths:
            path /= digest[offset : offset + width].hex()
            offset += width
        return os.fspath(path / digest[offset:].hex())

    def read_meta(self, key: BlockKey) -> str:
        # shortcut: path-mode registration, fd-mode when G4 shares the G3 files.
        return "ro:" + self.location(key)

    def reachable(self) -> bool:
        # Only the mounted root must exist. Size directories appear on first write.
        try:
            info = os.stat(self._mount)
        except OSError:
            return False
        return stat.S_ISDIR(info.st_mode) and os.access(self._mount, os.R_OK | os.X_OK)

    def absent(self, key: BlockKey) -> tuple[G4Availability, str]:
        # shortcut: POSIX queryMem collapses ENOENT and stat errors, stat again
        # to tell a missing block from inaccessible storage.
        try:
            os.stat(self.location(key))
        except FileNotFoundError:
            return G4Availability.MISSING, "not_found"
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EPERM, errno.ENOTDIR):
                return G4Availability.CHECK_FAILED, "inaccessible"
            return G4Availability.CHECK_FAILED, "storage_error"
        return G4Availability.CHECK_FAILED, "storage_error"


class _ObjectLocator:
    mem_type = "OBJ"
    size_required = False
    # A successful S3 range request can return fewer bytes than requested.
    tail_probe = True

    def __init__(self, prefix: str, block_size_bytes: int | None) -> None:
        self.block_size_bytes = _raw_block_size("OBJ", block_size_bytes)
        self._prefix = _validate_storage_prefix(prefix)

    def block_id(self, key: BlockKey) -> SharedBlockId:
        return _shared_block_id(self._prefix, key, self.block_size_bytes)

    def location(self, key: BlockKey) -> str:
        block_id = self.block_id(key)
        digest = hashlib.sha256(block_id.block_key).hexdigest()
        head = "/".join(
            part
            for part in (
                block_id.prefix,
                _RAW_LAYOUT,
                str(block_id.block_size_bytes),
            )
            if part
        )
        return f"{head}/{digest}"

    def read_meta(self, key: BlockKey) -> str:
        return self.location(key)

    def reachable(self) -> bool:
        return True

    def absent(self, key: BlockKey) -> tuple[G4Availability, str]:
        # shortcut: a successful OBJ query uses None for a missing object and
        # raises for access errors. A missing result can still be a write that
        # is not visible yet; this does not retry.
        del key
        return G4Availability.MISSING, "not_found"


class _MemosLocator:
    """DOCA_MEMOS keys: the first 16 bytes of the SHA-256 of the object name.

    The device key is at most 16 bytes, so the block name used for objects is
    hashed and passed as a 32-character hex ``metaInfo`` (default key mode).
    """

    mem_type = "OBJ"
    size_required = False
    # A READ fails unless the stored value length equals the buffer length.
    tail_probe = False

    def __init__(self, prefix: str, block_size_bytes: int | None) -> None:
        self.block_size_bytes = _raw_block_size("DOCA_MEMOS", block_size_bytes)
        self._prefix = _validate_storage_prefix(prefix)

    def block_id(self, key: BlockKey) -> SharedBlockId:
        return _shared_block_id(self._prefix, key, self.block_size_bytes)

    def location(self, key: BlockKey) -> str:
        block_id = self.block_id(key)
        name = "/".join(
            part
            for part in (
                block_id.prefix,
                _RAW_LAYOUT,
                str(block_id.block_size_bytes),
                hashlib.sha256(block_id.block_key).hexdigest(),
            )
            if part
        )
        return hashlib.sha256(name.encode()).digest()[:16].hex()

    def read_meta(self, key: BlockKey) -> str:
        return self.location(key)

    def reachable(self) -> bool:
        return True

    def absent(self, key: BlockKey) -> tuple[G4Availability, str]:
        # A missing key is a None query result. Errors fail the whole batch.
        del key
        return G4Availability.MISSING, "not_found"


class _CheckBreaker:
    """Skip G4 while presence checks keep failing or hanging.

    Closed: checks run. After ``threshold`` consecutive failures it opens and
    G4 is skipped for ``backoff`` seconds. Then one probe check is allowed. A
    successful probe closes the breaker; a failed one reopens it with the wait
    doubled, up to ``max_backoff``.
    """

    def __init__(self, threshold: int, min_backoff: float, max_backoff: float) -> None:
        self.threshold = threshold
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until: float | None = None
        self._backoff = min_backoff
        self._probing = False

    def state(self, now: float) -> str:
        """``closed``, ``open`` (skip G4) or ``probe`` (one check may run)."""
        with self._lock:
            if self._open_until is None:
                return "closed"
            if now < self._open_until or self._probing:
                return "open"
            return "probe"

    def begin_probe(self) -> None:
        with self._lock:
            self._probing = True

    def record(self, ok: bool, now: float, probe: bool = False) -> str | None:
        """Record one check outcome. Returns the state change, if any."""
        with self._lock:
            if probe:
                self._probing = False
            if ok:
                self._failures = 0
                if self._open_until is None:
                    return None
                self._open_until = None
                self._backoff = self.min_backoff
                return "breaker_closed"
            if probe:
                self._backoff = min(self._backoff * 2, self.max_backoff)
                self._open_until = now + self._backoff
                return "breaker_reopened"
            if self._open_until is not None:
                # An older check that finished while open says nothing new.
                return None
            self._failures += 1
            if self._failures < self.threshold:
                return None
            self._backoff = self.min_backoff
            self._open_until = now + self._backoff
            return "breaker_opened"


class G4Storage:
    """Check, load, and store KV blocks in shared files or objects.

    Standalone ``load`` and ``store`` exchange validated Python bytes. The runner
    registers G2 and framework CPU destinations once. A store writes one raw
    payload.
    """

    def __init__(
        self,
        *,
        agent_name: str = "",
        file: G4FileOptions | None = None,
        obj: G4ObjectOptions | None = None,
        memos: G4DocaMemosOptions | None = None,
        agent: Any | None = None,
        max_query_keys: int = _DEFAULT_MAX_QUERY_KEYS,
        max_read_batch: int = _DEFAULT_MAX_READ_BATCH,
        max_inflight_reads: int = 1,
        operation_timeout_seconds: float = 1.0,
        max_record_bytes: int | None = None,
        block_size_bytes: int | None = None,
        poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    ) -> None:
        self._max_record_bytes = max_record_bytes
        if sum(source is not None for source in (file, obj, memos)) != 1:
            raise ValueError("configure exactly one of file, object or memos storage")
        if type(max_query_keys) is not int or max_query_keys < 1:
            raise ValueError("max_query_keys must be a positive integer")
        if type(max_read_batch) is not int or max_read_batch < 1:
            raise ValueError("max_read_batch must be a positive integer")
        if type(max_inflight_reads) is not int or max_inflight_reads < 1:
            raise ValueError("max_inflight_reads must be a positive integer")
        use_direct_io = False if file is None else file.use_direct_io
        if use_direct_io:
            if file is None or file.backend != "POSIX":
                raise ValueError("use_direct_io requires the POSIX file backend")
            if not getattr(os, "O_DIRECT", 0):
                raise ValueError("use_direct_io requires O_DIRECT support")
            if block_size_bytes is None or block_size_bytes % os.sysconf(
                "SC_PAGE_SIZE"
            ):
                raise ValueError("use_direct_io block size must be page aligned")
        if not 0 < operation_timeout_seconds < float("inf"):
            raise ValueError("operation_timeout_seconds must be positive and finite")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, (int, float))
            or not 0 < poll_interval_seconds < float("inf")
        ):
            raise ValueError("poll_interval_seconds must be positive and finite")

        mount: Path | None = None
        if file is not None:
            params = _file_backend_params(file)
            backend = file.backend
            mount = Path(file.root).expanduser().resolve()
            locator: _FileLocator | _ObjectLocator | _MemosLocator = _FileLocator(
                mount,
                block_size_bytes,
                file.prefix,
            )
        elif memos is not None:
            params = _memos_backend_params(memos)
            backend = memos.backend
            locator = _MemosLocator(memos.prefix, block_size_bytes)
        else:
            assert obj is not None
            params = _object_backend_params(obj)
            backend = obj.backend
            locator = _ObjectLocator(obj.prefix, block_size_bytes)

        if agent is None:
            if type(agent_name) is not str or not agent_name:
                raise ValueError("G4 agent name must be non-empty")
            # shortcut: accelerated=true is forwarded to NIXL OBJ, RDMA is not probed.
            agent = nixl_agent(agent_name, nixl_agent_config(backends=[]))
        _open_backend(agent, backend, params)
        if mount is not None:
            # ro: path mode opens the root. A missing path fails here.
            # Device id 0 is that mount. Later reads use other device ids.
            agent.register_memory(
                [(0, 0, 0, f"ro:{mount}")],
                "FILE",
                backends=[backend],
            )

        self._locator = locator
        self._mount = mount
        self._agent = agent
        self._backend = backend
        self._backend_params = params
        self._max_query_keys = max_query_keys
        self._max_read_batch = max_read_batch
        self._max_inflight_reads = max_inflight_reads
        self._use_direct_io = use_direct_io
        self._poll_interval_seconds = poll_interval_seconds
        self._next_dev = 1
        self._timeout = operation_timeout_seconds
        self._pending_cleanup: list[_ReadResources] = []
        self._pinned: tuple[int, int, tuple[int, ...], list[Any]] | None = None
        self._destinations: list[tuple[int, int, Any]] = []
        self._closed = False

    def location(self, key: BlockKey) -> str:
        """Return a file path or object key."""
        if self._key_problem(key) is not None:
            raise ValueError("block hash must be 1..256 bytes")
        return self._locator.location(key)

    def query(self, keys: Sequence[BlockKey]) -> list[G4QueryResult]:
        """Report each key as available, missing, or check failed. No payload."""
        if self._closed:
            raise RuntimeError("G4 storage is closed")
        self._retry_cleanup()
        _require_keys(keys)
        indexed: list[G4QueryResult | None] = [None] * len(keys)
        pending: list[tuple[int, BlockKey]] = []
        for index, key in enumerate(keys):
            problem = self._key_problem(key)
            if problem is not None:
                indexed[index] = G4QueryResult(
                    key=key, status=G4Availability.CHECK_FAILED, reason=problem
                )
            else:
                pending.append((index, key))
        if pending and not self._locator.reachable():
            for index, key in pending:
                indexed[index] = G4QueryResult(
                    key=key,
                    status=G4Availability.CHECK_FAILED,
                    reason="inaccessible",
                )
            pending = []
        for start in range(0, len(pending), self._max_query_keys):
            chunk = pending[start : start + self._max_query_keys]
            found = self._query_chunk(
                [key for _index, key in chunk], time.monotonic() + self._timeout
            )
            for (index, _key), result in zip(chunk, found, strict=True):
                indexed[index] = result
        if any(result is None for result in indexed):
            raise RuntimeError("G4 query lost a block result")
        return [result for result in indexed if result is not None]

    def attach_pinned(self, address: int, length: int, devices: Sequence[int]) -> None:
        """Register one G2 range once. Later payload transfers reuse it.

        Registration can clear the buffer, so this runs before the pool is filled.
        """
        if self._pinned is not None:
            raise RuntimeError("G4 pinned memory is already attached")
        if (
            type(address) is not int
            or type(length) is not int
            or address <= 0
            or length < 1
        ):
            raise ValueError("pinned range must be a positive address and length")
        if (
            isinstance(devices, (bytes, str))
            or not isinstance(devices, Sequence)
            or not devices
            or any(type(device) is not int or device < 0 for device in devices)
        ):
            raise ValueError("pinned devices must be non-negative integers")
        registrations = []
        for device in dict.fromkeys(devices):
            registrations.append(
                self._agent.register_memory(
                    [(address, length, device, "")],
                    "DRAM",
                    backends=[self._backend],
                )
            )
        self._pinned = (address, length, tuple(dict.fromkeys(devices)), registrations)

    def detach_pinned(self) -> bool:
        """Drop the G2 registration. False leaves it attached for a retry."""
        while self._destinations:
            try:
                if (
                    self._agent.deregister_memory(
                        self._destinations[-1][2], backends=[self._backend]
                    )
                    is False
                ):
                    return False
            except Exception:
                logger.warning("G4 destination deregister failed", exc_info=True)
                return False
            self._destinations.pop()
        pinned = self._pinned
        if pinned is None:
            return True
        registrations = pinned[3]
        while registrations:
            try:
                released = self._agent.deregister_memory(
                    registrations[-1], backends=[self._backend]
                )
            except Exception:
                logger.warning("G4 pinned deregister failed", exc_info=True)
                return False
            if released is False:
                return False
            registrations.pop()
        self._pinned = None
        return True

    def _covers(self, address: int, length: int, device: int) -> bool:
        if (
            device == 0
            and length > 0
            and any(
                address >= base and length <= size - (address - base)
                for base, size, _registration in self._destinations
            )
        ):
            return True
        pinned = self._pinned
        if pinned is None or length < 1 or device not in pinned[2]:
            return False
        base, size, _devices, _registrations = pinned
        return address >= base and length <= size - (address - base)

    def attach_destination(self, address: int, length: int) -> None:
        """Register a caller-owned CPU region once, before accepting deliveries."""
        registration = self._agent.register_memory(
            [(address, length, 0, "")], "DRAM", backends=[self._backend]
        )
        self._destinations.append((address, length, registration))

    def _operation_deadline(self, deadline: float | None) -> float:
        own = time.monotonic() + self._timeout
        return own if deadline is None else min(own, deadline)

    def load(self, keys: Sequence[BlockKey], deadline: float | None = None) -> G4Load:
        """Load every key and return its own outcome.

        ``prefix_length`` counts the leading loaded blocks. A missing key does
        not skip the ones after it. ``deadline`` is a ``time.monotonic`` instant
        that may only shorten the configured operation timeout.
        """
        queried = self.query(keys)
        deadline = self._operation_deadline(deadline)
        size = self._locator.block_size_bytes
        blocks: list[G4LoadedBlock | None] = [None] * len(queried)
        pending: list[int] = []
        for index, result in enumerate(queried):
            if result.status is G4Availability.AVAILABLE:
                pending.append(index)
            else:
                status, reason = _status_from_query(result)
                blocks[index] = G4LoadedBlock(result.key, status, reason=reason)
        for start in range(0, len(pending), self._max_read_batch):
            chunk = pending[start : start + self._max_read_batch]
            buffer, pinned = _scratch(size * len(chunk))
            base = ctypes.addressof(pinned)
            group = [
                (queried[index].key, base + position * size)
                for position, index in enumerate(chunk)
            ]
            outcomes = self._read_group(
                group, deadline, (buffer, pinned), pre_probe=False
            )
            for position, (index, outcome) in enumerate(
                zip(chunk, outcomes, strict=True)
            ):
                if outcome.status is G4LoadStatus.LOADED:
                    data = bytes(buffer[position * size : (position + 1) * size])
                    outcome = G4LoadedBlock(outcome.key, outcome.status, data=data)
                blocks[index] = outcome
        return _finish_load([block for block in blocks if block is not None])

    def load_into(
        self,
        slots: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None = None,
        *,
        known_keys: frozenset[BlockKey] = frozenset(),
    ) -> G4Load:
        """Load each payload straight into its ``(key, address, length)`` slot.

        ``data`` stays empty. ``LOADED`` means the slot already holds the payload.
        Slots are read in transfers of up to ``max_read_batch`` blocks.
        """
        deadline = self._operation_deadline(deadline)
        checked = iter(
            self.query(
                tuple(key for key, _address, _length in slots if key not in known_keys)
            )
        )
        queried = [
            G4QueryResult(key=key, status=G4Availability.AVAILABLE)
            if key in known_keys
            else next(checked)
            for key, _address, _length in slots
        ]
        blocks: list[G4LoadedBlock | None] = [None] * len(slots)
        eligible: list[int] = []
        for index, (result, (_key, address, length)) in enumerate(
            zip(queried, slots, strict=True)
        ):
            if result.status is not G4Availability.AVAILABLE:
                status, reason = _status_from_query(result)
                blocks[index] = G4LoadedBlock(result.key, status, reason=reason)
            elif not self._covers(address, length, 0):
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.FAILED, reason="unpinned"
                )
            elif length != self._locator.block_size_bytes:
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.INCOMPATIBLE, reason="size"
                )
            elif self._use_direct_io and address % os.sysconf("SC_PAGE_SIZE"):
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.FAILED, reason="unaligned"
                )
            else:
                eligible.append(index)
        groups = [
            [
                (slots[index][0], slots[index][1])
                for index in eligible[start : start + self._max_read_batch]
            ]
            for start in range(0, len(eligible), self._max_read_batch)
        ]
        for index, outcome in zip(
            eligible, self._read_groups(groups, deadline), strict=True
        ):
            blocks[index] = outcome
        return _finish_load([block for block in blocks if block is not None])

    def _read_group(
        self,
        group: Sequence[tuple[BlockKey, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
        *,
        pre_probe: bool = True,
    ) -> list[G4LoadedBlock]:
        """Read whole blocks, one ``(key, destination address)`` each.

        One transfer carries the group, so a single block is a group of one.
        When the transfer fails, each block is settled on its own, so one missing
        block does not fail the others.
        """
        size = self._locator.block_size_bytes
        keys = [key for key, _address in group]
        try:
            # OBJ reports a short GET as success. Confirm the final byte exists
            # before transferring into a managed G2 slot, and again afterwards.
            done = (
                not (self._locator.tail_probe and pre_probe)
                or self._read_tails(keys, deadline) is not None
            ) and self._read_batch(
                [(key, address, 0, size) for key, address in group], deadline, scratch
            )
            if not done:
                return self._read_group_again(group, deadline, scratch, pre_probe)
            if not self._locator.tail_probe:
                return [G4LoadedBlock(key, G4LoadStatus.LOADED) for key in keys]
            tails = self._read_tails(keys, deadline)
            return [
                G4LoadedBlock(key, G4LoadStatus.LOADED)
                if tails is not None
                and tails[position] == ctypes.string_at(address + size - 1, 1)
                else self._failed_read(key)
                for position, (key, address) in enumerate(group)
            ]
        except TimeoutError:
            return [
                G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
                for key in keys
            ]

    def _read_group_again(
        self,
        group: Sequence[tuple[BlockKey, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None,
        pre_probe: bool,
    ) -> list[G4LoadedBlock]:
        """Settle a failed transfer block by block.

        A group of one cannot be split, so its key is checked again: a block that
        vanished is reported as removed, any other failure as failed. A larger
        group is read again as groups of one, so one missing block does not
        fail the others.
        """
        if len(group) == 1:
            return [self._failed_read(group[0][0])]
        return [
            block
            for item in group
            for block in self._read_group(
                [item], deadline, scratch, pre_probe=pre_probe
            )
        ]

    def _read_tails(
        self, keys: Sequence[BlockKey], deadline: float
    ) -> list[bytes] | None:
        """Read the last byte of each block with one transfer."""
        size = self._locator.block_size_bytes
        buffer, pinned = _scratch(len(keys))
        base = ctypes.addressof(pinned)
        done = self._read_batch(
            [(key, base + position, size - 1, 1) for position, key in enumerate(keys)],
            deadline,
            (buffer, pinned),
        )
        return (
            [bytes(buffer[position : position + 1]) for position in range(len(keys))]
            if done
            else None
        )

    def _failed_read(self, key: BlockKey) -> G4LoadedBlock:
        again = self.query((key,))[0]
        if again.status is G4Availability.MISSING:
            return G4LoadedBlock(key, G4LoadStatus.MISSING, reason="removed")
        logger.warning("G4 read into local DRAM failed and the block is still present")
        return G4LoadedBlock(key, G4LoadStatus.FAILED, reason="transfer_failed")

    def store(
        self, key: BlockKey, payload: bytes, deadline: float | None = None
    ) -> bool:
        """Write one raw payload. False means it was not committed."""
        return self.store_many(((key, payload),), deadline)[0]

    def store_many(
        self,
        items: Sequence[tuple[BlockKey, bytes]],
        deadline: float | None = None,
    ) -> list[bool]:
        """Write raw payloads, up to ``_MAX_BATCH_WRITE`` per transfer."""
        size = self._locator.block_size_bytes
        results = [False] * len(items)
        valid = [
            index
            for index, (_key, payload) in enumerate(items)
            if type(payload) is bytes and len(payload) == size
        ]
        for start in range(0, len(valid), _MAX_BATCH_WRITE):
            chunk = valid[start : start + _MAX_BATCH_WRITE]
            buffer, pinned = _scratch(size * len(chunk))
            base = ctypes.addressof(pinned)
            entries = [
                (items[index][0], base + position * size, size)
                for position, index in enumerate(chunk)
            ]
            payloads = [items[index][1] for index in chunk]
            self._store_chunk(
                entries, deadline, results, chunk, (buffer, pinned), payloads
            )
        return results

    def store_from(
        self,
        key: BlockKey,
        address: int,
        length: int,
        deadline: float | None = None,
    ) -> bool:
        """Write one payload that already sits at ``address``."""
        return self.store_many_from(((key, address, length),), deadline)[0]

    def store_many_from(
        self,
        items: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None = None,
    ) -> list[bool]:
        """Write payloads that already sit in pinned memory, one transfer per chunk."""
        results = [False] * len(items)
        for start in range(0, len(items), _MAX_BATCH_WRITE):
            chunk = list(range(start, min(start + _MAX_BATCH_WRITE, len(items))))
            self._store_chunk(
                [items[index] for index in chunk], deadline, results, chunk
            )
        return results

    def _store_chunk(
        self,
        entries: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None,
        results: list[bool],
        positions: Sequence[int],
        scratch: tuple[memoryview, Any] | None = None,
        payloads: Sequence[bytes] | None = None,
    ) -> None:
        try:
            posted, accepted = self._post_writes(
                entries, deadline, scratch=scratch, payloads=payloads
            )
        except TimeoutError:
            return
        if posted is None:
            return
        self._wait_write(posted)
        for slot, ok in zip(accepted, posted.results, strict=True):
            results[positions[slot]] = ok

    def _wait_write(self, posted: _PostedWrite) -> bool:
        while posted.outcome is None:
            remaining = posted.deadline - time.monotonic()
            time.sleep(
                self._poll_interval_seconds
                if remaining <= 0
                else min(self._poll_interval_seconds, remaining)
            )
            self._advance_write(posted)
        return bool(posted.outcome)

    def _advance_writes(self, posted: Sequence[_PostedWrite]) -> None:
        for item in posted:
            self._advance_write(item)

    def _wait_until_quiesced(self, resources: _ReadResources) -> None:
        # Stay in PROC/PEND until the backend stops touching the buffer. A cached
        # native error never leaves that loop, so park the transfer after a few
        # reports. Callers keep it registered until a later cleanup sees it stop.
        faults = 0
        while resources.handle is not None and not resources.quiesced:
            try:
                state = self._read_state(resources)
            except Exception:
                faults += 1
                if faults == 1:
                    logger.warning("G4 pinned transfer still active", exc_info=True)
                if faults >= _QUIESCE_FAULTS:
                    return
                time.sleep(self._poll_interval_seconds)
                continue
            faults = 0
            if state not in ("PROC", "PEND"):
                resources.quiesced = True
                return
            time.sleep(self._poll_interval_seconds)

    def _post_read_batch(
        self,
        items: Sequence[tuple[BlockKey, int, int, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> tuple[_ReadResources, str] | None:
        """Read ``(key, address, offset, length)`` ranges with one NIXL transfer.

        ``scratch`` is a local buffer that this call registers. Without it the
        addresses are pre-registered pinned slots that belong to vLLM, so the
        transfer is never abandoned and has stopped touching them on return.
        False means the transfer failed and the destinations hold nothing usable.
        """
        if time.monotonic() >= deadline:
            raise TimeoutError("G4 read deadline expired")
        # A failed release can still own native registrations. Do not build up
        # more reads until those registrations can be released safely.
        self._retry_cleanup()
        if self._pending_cleanup:
            return None
        # Lengths come from stored bytes. Never size a buffer from them unbounded.
        if not items or any(
            length <= 0
            or (self._max_record_bytes is not None and length > self._max_record_bytes)
            for _key, _address, _offset, length in items
        ):
            logger.warning("G4 record read length is out of bounds")
            return None
        if scratch is None and not all(
            self._covers(address, length, 0) for _key, address, _offset, length in items
        ):
            return None
        devices = list(range(self._next_dev, self._next_dev + len(items)))
        self._next_dev += len(items)
        resources = _ReadResources(
            self._agent,
            scratch[0] if scratch is not None else None,
            scratch[1] if scratch is not None else None,
        )
        handed_off = False
        try:
            if self._use_direct_io:
                for _key, address, offset, length in items:
                    self._require_alignment(address, offset, length)
            resources.registrations.append(
                self._agent.register_memory(
                    [
                        (
                            offset,
                            length,
                            device,
                            "ro,direct:" + self._locator.location(key)
                            if self._use_direct_io
                            else self._locator.read_meta(key),
                        )
                        for (key, _address, offset, length), device in zip(
                            items, devices, strict=True
                        )
                    ],
                    self._locator.mem_type,
                    backends=[self._backend],
                )
            )
            if scratch is not None:
                resources.registrations.append(
                    self._agent.register_memory(
                        [(ctypes.addressof(scratch[1]), len(scratch[0]), 0, "")],
                        "DRAM",
                        backends=[self._backend],
                    )
                )
            resources.handle = self._agent.initialize_xfer(
                "READ",
                self._agent.get_xfer_descs(
                    [(address, length, 0) for _key, address, _offset, length in items],
                    "DRAM",
                ),
                self._agent.get_xfer_descs(
                    [
                        (offset, length, device)
                        for (_key, _address, offset, length), device in zip(
                            items, devices, strict=True
                        )
                    ],
                    self._locator.mem_type,
                ),
                self._agent.name,
                backends=[self._backend],
            )
            resources.quiesced = False
            state = self._agent.transfer(resources.handle)
            handed_off = True
            return resources, state
        except TimeoutError:
            raise
        except Exception:
            logger.warning("G4 read submission failed", exc_info=True)
            return None
        finally:
            if not handed_off:
                self._cleanup_read(resources, scratch is None)

    def _require_alignment(self, address: int, offset: int, length: int) -> None:
        alignment = os.sysconf("SC_PAGE_SIZE")
        if address % alignment or offset % alignment or length % alignment:
            raise ValueError(
                "G4 direct I/O address, offset and length must be page aligned"
            )

    def _cleanup_read(self, resources: _ReadResources, external: bool) -> None:
        if external and resources.handle is not None and not resources.quiesced:
            self._wait_for_pinned_read(resources)
        if not self._release_transfer(resources):
            self._pending_cleanup.append(resources)
            _RETAINED_READS.append(resources)

    def _finish_read_batch(
        self,
        resources: _ReadResources,
        state: str,
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> bool:
        try:
            while state in ("PROC", "PEND"):
                remaining = deadline - time.monotonic()
                if remaining <= 0 and scratch is not None:
                    raise TimeoutError("G4 read deadline expired")
                time.sleep(
                    self._poll_interval_seconds
                    if remaining <= 0
                    else min(self._poll_interval_seconds, remaining)
                )
                state = self._read_state(resources)
            resources.quiesced = state == "DONE" or (
                state == "ERR" and self._backend == "OBJ"
            )
            if scratch is None and state not in ("PROC", "PEND"):
                resources.quiesced = True
            return state == "DONE"
        except TimeoutError:
            raise
        except Exception:
            logger.warning("G4 read into local DRAM failed", exc_info=True)
            return False
        finally:
            self._cleanup_read(resources, scratch is None)

    def _read_batch(
        self,
        items: Sequence[tuple[BlockKey, int, int, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> bool:
        posted = self._post_read_batch(items, deadline, scratch)
        return posted is not None and self._finish_read_batch(
            *posted, deadline, scratch
        )

    def _read_groups(
        self,
        groups: Sequence[Sequence[tuple[BlockKey, int]]],
        deadline: float,
    ) -> list[G4LoadedBlock]:
        # OBJ needs tail probes; keep its validation path intact. POSIX can post
        # multiple whole-block transfers before waiting for any of them.
        if self._max_inflight_reads == 1 or self._locator.tail_probe:
            return [
                block for group in groups for block in self._read_group(group, deadline)
            ]
        result = []
        size = self._locator.block_size_bytes
        for start in range(0, len(groups), self._max_inflight_reads):
            posted = []
            completed = []
            try:
                for group in groups[start : start + self._max_inflight_reads]:
                    try:
                        transfer = self._post_read_batch(
                            [(key, address, 0, size) for key, address in group],
                            deadline,
                        )
                    except TimeoutError:
                        transfer = None
                    posted.append((group, transfer))
            finally:
                # Drain everything already posted even if a later submission
                # fails. The caller owns every destination in this window.
                error = None
                for group, transfer in posted:
                    try:
                        ok = transfer is not None and self._finish_read_batch(
                            *transfer, deadline
                        )
                        completed.append((group, ok))
                    except Exception as exc:
                        # _finish_read_batch cleans up its own resources. Drain
                        # the remaining destinations before propagating errors.
                        error = error or exc
                if error is not None:
                    raise error
            # Retry failed groups only after all transfers in the window have
            # stopped. A metadata/retry error must not strand later destinations.
            for group, ok in completed:
                if ok:
                    result.extend(
                        G4LoadedBlock(key, G4LoadStatus.LOADED) for key, _ in group
                    )
                elif time.monotonic() >= deadline:
                    result.extend(
                        G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
                        for key, _ in group
                    )
                else:
                    result.extend(self._read_group_again(group, deadline, None, True))
        return result

    def _wait_for_pinned_read(self, resources: _ReadResources) -> None:
        """Do not return while the backend may still write into vLLM's slots.

        Parking the transfer, as ``_wait_until_quiesced`` does, would let the
        caller reuse a slot under native I/O. When polling keeps failing, an
        accepted release of the handle is the proof that the transfer stopped.
        """
        faults = 0
        while resources.handle is not None and not resources.quiesced:
            try:
                state = self._read_state(resources)
            except Exception:
                faults += 1
                if faults == 1:
                    logger.warning("G4 pinned transfer still active", exc_info=True)
                if faults >= _QUIESCE_FAULTS and self._release_stopped(resources):
                    return
                time.sleep(self._poll_interval_seconds)
                continue
            faults = 0
            if state not in ("PROC", "PEND"):
                resources.quiesced = True
                return
            time.sleep(self._poll_interval_seconds)

    def _release_stopped(self, resources: _ReadResources) -> bool:
        try:
            if self._agent.release_xfer_handle(resources.handle) is False:
                return False
        except Exception:
            return False
        resources.handle = None
        resources.quiesced = True
        return True

    def _place(
        self, key: BlockKey, record_len: int
    ) -> tuple[int, str, int, tuple[str, str] | None] | None:
        """Return offset, metadata, length, and an optional file rename.

        The rename pair is a temp path and the published path. File writes use
        it so the published name appears only after the bytes are complete.
        """
        locator = self._locator
        if isinstance(locator, _FileLocator):
            # parents=True would create a missing mount. A typo must fail the
            # store, not become a new local directory.
            if not locator.reachable():
                raise OSError(
                    errno.ENOENT,
                    "G4 file root is not accessible",
                    os.fspath(locator._mount),
                )
            path = Path(locator.location(key))
            path.parent.mkdir(parents=True, exist_ok=True)
            # Choose a unique random name in the same directory for atomic
            # publication. NIXL creates and owns the file on registration.
            # shortcut: crash leaves ".{digest}.*", sweep when reclaiming the dir.
            temp_name = os.fspath(path.with_name(f".{path.name}.{uuid.uuid4().hex}"))
            mode = "rw,create,direct:" if self._use_direct_io else "rw,create:"
            return (
                0,
                mode + temp_name,
                record_len,
                (temp_name, os.fspath(path)),
            )
        return 0, locator.location(key), record_len, None

    def _post_writes(
        self,
        entries: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None,
        *,
        scratch: tuple[memoryview, Any] | None = None,
        payloads: Sequence[bytes] | None = None,
    ) -> tuple[_PostedWrite | None, list[int]]:
        """Post one write for every acceptable ``(key, address, length)`` entry.

        Returns the posted transfer and the indices of the entries it carries.
        Rejected entries are skipped, so one bad block does not stop the rest.
        With ``scratch`` the payloads are copied into that local buffer;
        otherwise the addresses are pinned memory that stays reserved until the
        transfer has stopped.
        """
        if self._closed:
            raise RuntimeError("G4 storage is closed")
        self._retry_cleanup()
        if self._pending_cleanup:
            return None, []
        accepted: list[int] = []
        placed: list[tuple[int, str, int, tuple[str, str] | None]] = []
        posted: _PostedWrite | None = None
        try:
            for index, (key, address, length) in enumerate(entries):
                if self._key_problem(key) is not None:
                    continue
                if type(address) is not int or type(length) is not int or length < 1:
                    continue
                if length != self._locator.block_size_bytes:
                    continue
                if scratch is None and not self._covers(address, length, 0):
                    logger.warning("G4 store payload is outside pinned memory")
                    continue
                try:
                    if self._use_direct_io:
                        self._require_alignment(address, 0, length)
                    spot = self._place(key, length)
                except (ValueError, OSError):
                    logger.warning("G4 store could not prepare a record", exc_info=True)
                    continue
                if spot is None:
                    logger.warning("G4 store has nowhere to write this block")
                    continue
                if spot[2] <= 0 or (
                    self._max_record_bytes is not None
                    and spot[2] > self._max_record_bytes
                ):
                    logger.warning(
                        "G4 record write length %d is out of bounds", spot[2]
                    )
                    if spot[3] is not None:
                        _unlink_temp(spot[3][0])
                    continue
                accepted.append(index)
                placed.append(spot)
            if not accepted:
                return None, []
            deadline = self._operation_deadline(deadline)
            if time.monotonic() >= deadline:
                raise TimeoutError("G4 write deadline expired")
            devices = list(range(self._next_dev, self._next_dev + len(accepted)))
            self._next_dev += len(accepted)
            resources = _ReadResources(
                self._agent,
                scratch[0] if scratch is not None else None,
                scratch[1] if scratch is not None else None,
            )
            posted = _PostedWrite(
                resources,
                deadline,
                holds_pinned=scratch is None,
                staged=[spot[3] for spot in placed],
            )
            try:
                if scratch is not None:
                    resources.registrations.append(
                        self._agent.register_memory(
                            [(ctypes.addressof(scratch[1]), len(scratch[0]), 0, "")],
                            "DRAM",
                            backends=[self._backend],
                        )
                    )
                    # Registration can clear the buffer, so copy after it.
                    assert payloads is not None
                    for index in accepted:
                        ctypes.memmove(
                            entries[index][1], payloads[index], entries[index][2]
                        )
                resources.registrations.append(
                    self._agent.register_memory(
                        [
                            (
                                offset,
                                remote_length,
                                device,
                                meta,
                            )
                            for (offset, meta, remote_length, _staged), device in zip(
                                placed, devices, strict=True
                            )
                        ],
                        self._locator.mem_type,
                        backends=[self._backend],
                    )
                )
                resources.handle = self._agent.initialize_xfer(
                    "WRITE",
                    self._agent.get_xfer_descs(
                        [(entries[i][1], entries[i][2], 0) for i in accepted], "DRAM"
                    ),
                    self._agent.get_xfer_descs(
                        [
                            (offset, entries[i][2], device)
                            for i, (offset, _meta, _length, _staged), device in zip(
                                accepted, placed, devices, strict=True
                            )
                        ],
                        self._locator.mem_type,
                    ),
                    self._agent.name,
                    backends=[self._backend],
                )
                resources.quiesced = False
                state = self._agent.transfer(resources.handle)
            except TimeoutError:
                self._finish_write(posted, False)
                raise
            except Exception:
                logger.warning("G4 write from local DRAM failed", exc_info=True)
                if resources.handle is not None and not resources.quiesced:
                    self._wait_until_quiesced(resources)
                self._finish_write(posted, False)
                return posted, accepted
            if state in ("PROC", "PEND"):
                return posted, accepted
            resources.quiesced = state == "DONE" or (
                state == "ERR" and self._backend == "OBJ"
            )
            if posted.holds_pinned:
                resources.quiesced = True
            self._finish_write(posted, state == "DONE")
            return posted, accepted
        finally:
            if posted is None:
                for spot in placed:
                    if spot[3] is not None:
                        _unlink_temp(spot[3][0])

    def _advance_write(self, posted: _PostedWrite) -> None:
        if posted.outcome is not None:
            return
        resources = posted.resources
        try:
            state = self._read_state(resources)
            posted.faults = 0
            if state in ("PROC", "PEND"):
                if time.monotonic() >= posted.deadline and not posted.holds_pinned:
                    raise TimeoutError("G4 write deadline expired")
                return
            resources.quiesced = state == "DONE" or (
                state == "ERR" and self._backend == "OBJ"
            )
            if posted.holds_pinned:
                resources.quiesced = True
            self._finish_write(posted, state == "DONE")
        except TimeoutError:
            self._finish_write(posted, False)
        except Exception:
            posted.faults += 1
            if posted.faults == 1:
                logger.warning("G4 write from local DRAM failed", exc_info=True)
            if posted.holds_pinned and not resources.quiesced:
                return
            self._finish_write(posted, False)

    def _finish_write(self, posted: _PostedWrite, ok: bool) -> None:
        if posted.outcome is not None:
            return
        if posted.holds_pinned and not posted.resources.quiesced:
            return
        # Rename only after the transfer completes, while the write fds are
        # still open. A failed write deletes the temps and leaves the published
        # names untouched.
        results = [ok] * len(posted.staged)
        if ok:
            results = [_publish_staged(posted, i) for i in range(len(results))]
        for index, published in enumerate(results):
            if not published:
                _discard_staged(posted, index)
        posted.results = results
        posted.outcome = all(results)
        if not self._release_transfer(posted.resources):
            self._pending_cleanup.append(posted.resources)
            _RETAINED_READS.append(posted.resources)

    def _release_transfer(self, resources: _ReadResources) -> bool:
        if resources.handle is not None:
            if not resources.quiesced:
                try:
                    state = self._read_state(resources)
                except Exception:
                    if not resources.quiesced:
                        return False
                else:
                    resources.quiesced = state == "DONE" or (
                        state == "ERR" and self._backend == "OBJ"
                    )
                if not resources.quiesced:
                    return False
            try:
                if self._agent.release_xfer_handle(resources.handle) is False:
                    return False
            except Exception:
                logger.warning("G4 transfer release failed", exc_info=True)
                return False
            resources.handle = None
        while resources.registrations:
            registration = resources.registrations[-1]
            try:
                if (
                    registration is not None
                    and self._agent.deregister_memory(
                        registration, backends=[self._backend]
                    )
                    is False
                ):
                    return False
            except Exception:
                logger.warning("G4 deregister failed", exc_info=True)
                return False
            resources.registrations.pop()
        resources.pinned = None
        return True

    def _read_state(self, resources: _ReadResources) -> str:
        try:
            return self._agent.check_xfer_state(resources.handle)
        except nixlBackendError:
            # One OBJ descriptor has one SDK callback; its backend error is
            # published only after that read stops accessing the buffer.
            if self._backend == "OBJ":
                resources.quiesced = True
            raise

    def _retry_cleanup(self) -> None:
        for resources in tuple(self._pending_cleanup):
            if self._release_transfer(resources):
                self._pending_cleanup.remove(resources)
                _RETAINED_READS.remove(resources)

    def close(self) -> None:
        """Release retained reads; a failed close may be retried safely."""
        self._closed = True
        self._retry_cleanup()
        if self._pending_cleanup:
            raise RuntimeError("G4 transfers or registrations are still active")

    def _query_chunk(
        self, keys: list[BlockKey], deadline: float
    ) -> list[G4QueryResult]:
        # shortcut: OBJ queryMem fails the whole batch when any key errors,
        # retry by halves so missing and storage errors stay per key. Halving
        # stops at ``deadline``: against hung storage every call can take the
        # backend's own timeout, and the calls double at each level.
        if not keys:
            return []
        try:
            infos = self._agent.query_memory(
                [(0, 0, 0, self._locator.location(key)) for key in keys],
                self._backend,
                self._locator.mem_type,
            )
        except Exception:
            logger.warning(
                "G4 availability query failed for %s blocks",
                len(keys),
                exc_info=True,
            )
            return self._split_query(keys, deadline)
        if not isinstance(infos, list) or len(infos) != len(keys):
            logger.warning("G4 availability query returned an unexpected result count")
            return self._split_query(keys, deadline)
        return [self._one_info(key, info) for key, info in zip(keys, infos)]

    def _split_query(
        self, keys: list[BlockKey], deadline: float
    ) -> list[G4QueryResult]:
        if time.monotonic() >= deadline:
            return [_failed(key, "timeout") for key in keys]
        if len(keys) == 1:
            return [_failed(keys[0], "storage_error")]
        mid = len(keys) // 2
        return self._query_chunk(keys[:mid], deadline) + self._query_chunk(
            keys[mid:], deadline
        )

    def _one_info(self, key: BlockKey, info: object) -> G4QueryResult:
        if info is None:
            status, reason = self._locator.absent(key)
            return G4QueryResult(key=key, status=status, reason=reason)
        if not isinstance(info, dict):
            return _failed(key, "storage_error")
        try:
            size = _parse_size(info.get("size"))
        except ValueError:
            return _failed(key, "storage_error")
        if size is None and self._locator.size_required:
            return _failed(key, "storage_error")
        if size is not None:
            expected = self._locator.block_size_bytes
            if size != expected:
                if size < expected and isinstance(self._locator, _FileLocator):
                    # Shorter than the block size named by the path.
                    return G4QueryResult(
                        key=key,
                        status=G4Availability.CHECK_FAILED,
                        size_bytes=size,
                        reason="incomplete",
                    )
                return _failed(key, "incompatible")
        return G4QueryResult(key=key, status=G4Availability.AVAILABLE, size_bytes=size)

    def _key_problem(self, key: BlockKey) -> str | None:
        # BlockKey is a NewType, so type(key) is never bytes to the checker.
        raw = cast(object, key)
        if type(raw) is not bytes:
            raise TypeError("block key must be bytes")
        if not 1 <= len(raw) <= MAX_BLOCK_HASH_BYTES:
            return "malformed_key"
        return None


def _scratch(size: int) -> tuple[memoryview, Any]:
    """Return a local buffer and a ctypes view that keeps it from resizing."""
    alignment = os.sysconf("SC_PAGE_SIZE")
    owner = bytearray(size + alignment)
    address = ctypes.addressof((ctypes.c_char * len(owner)).from_buffer(owner))
    offset = -address % alignment
    buffer = memoryview(owner)[offset : offset + size]
    return buffer, (ctypes.c_char * size).from_buffer(buffer)


def _finish_load(blocks: list[G4LoadedBlock]) -> G4Load:
    prefix = next(
        (
            i
            for i, block in enumerate(blocks)
            if block.status is not G4LoadStatus.LOADED
        ),
        len(blocks),
    )
    return G4Load(blocks=tuple(blocks), prefix_length=prefix)


def _status_from_query(result: G4QueryResult) -> tuple[G4LoadStatus, str]:
    if result.status is G4Availability.MISSING:
        return G4LoadStatus.MISSING, result.reason or "not_found"
    mapped = {
        "incomplete": G4LoadStatus.INCOMPLETE,
        "incompatible": G4LoadStatus.INCOMPATIBLE,
        "malformed_key": G4LoadStatus.MALFORMED,
    }.get(result.reason)
    if mapped is not None:
        return mapped, result.reason
    return G4LoadStatus.FAILED, result.reason or "storage_error"


def _failed(key: BlockKey, reason: str) -> G4QueryResult:
    return G4QueryResult(key=key, status=G4Availability.CHECK_FAILED, reason=reason)


def _parse_size(raw: object) -> int | None:
    if raw is None:
        return None
    if type(raw) is not str or len(raw) > 20 or not raw.isdecimal():
        raise ValueError("G4 query size is not a decimal size")
    return int(raw)


def _require_keys(keys: Sequence[BlockKey]) -> None:
    if isinstance(keys, (bytes, str)) or not isinstance(keys, Sequence):
        raise TypeError("keys must be a sequence of block keys")


def _string_map(options: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(options, Mapping) or any(
        type(key) is not str or type(value) is not str for key, value in options.items()
    ):
        raise TypeError("backend options must map strings to strings")
    return dict(options)


def _normalize_g4_file_backend_options(options: G4FileOptions) -> dict[str, str]:
    """Return the POSIX options a worker and a Guard claim both compare."""
    if type(options.backend) is not str or not options.backend:
        raise ValueError("G4 file backend must be non-empty")
    params = _string_map(options.backend_options)
    if options.backend == "POSIX" and not any(
        name in params for name in ("use_uring", "use_aio", "use_posix_aio")
    ):
        params["use_aio"] = "true"
    return params


def _file_backend_params(options: G4FileOptions) -> dict[str, str]:
    return _normalize_g4_file_backend_options(options)


def _object_backend_params(options: G4ObjectOptions) -> dict[str, str]:
    if type(options.backend) is not str or not options.backend:
        raise ValueError("G4 object backend must be non-empty")
    if type(options.accelerated) is not bool:
        raise TypeError("accelerated must be a bool")
    for name, value in (
        ("bucket", options.bucket),
        ("endpoint", options.endpoint),
        ("access_key", options.access_key),
        ("secret_key", options.secret_key),
    ):
        if type(value) is not str or not value:
            raise ValueError(f"G4 object {name} must be non-empty")
    if "/" in options.bucket or any(char.isspace() for char in options.bucket):
        raise ValueError("G4 object bucket must be a single path segment")
    extra = _string_map(options.backend_options)
    params = {
        "bucket": options.bucket,
        "endpoint_override": options.endpoint,
        "access_key": options.access_key,
        "secret_key": options.secret_key,
        "accelerated": "true" if options.accelerated else "false",
    }
    if options.region:
        if type(options.region) is not str:
            raise ValueError("G4 object region must be a string")
        params["region"] = options.region
    if options.session_token:
        if type(options.session_token) is not str:
            raise ValueError("G4 object session token must be a string")
        params["session_token"] = options.session_token
    if set(params) & set(extra):
        raise ValueError("G4 object backend options repeat configured fields")
    params.update(extra)
    return params


def _memos_backend_params(options: G4DocaMemosOptions) -> dict[str, str]:
    if type(options.backend) is not str or not options.backend:
        raise ValueError("G4 memos backend must be non-empty")
    if type(options.device_name) is not str or not options.device_name:
        raise ValueError("G4 memos device_name must be non-empty")
    extra = _string_map(options.backend_options)
    params = {"device_name": options.device_name}
    if options.num_tasks is not None:
        if type(options.num_tasks) is not int or options.num_tasks < 1:
            raise ValueError("G4 memos num_tasks must be a positive integer")
        params["num_tasks"] = str(options.num_tasks)
    if options.nguid:
        if type(options.nguid) is not str:
            raise ValueError("G4 memos nguid must be a string")
        params["nguid"] = options.nguid
    if set(params) & set(extra):
        raise ValueError("G4 memos backend options repeat configured fields")
    if extra.get("convert_key_to_128bit", "false").lower() == "true":
        # Keys are already hex; hashing them again would change the key.
        raise ValueError("G4 memos requires convert_key_to_128bit to be false")
    params.update(extra)
    return params


def _open_backend(agent: Any, backend: str, params: dict[str, str]) -> None:
    if backend not in agent.get_plugin_list():
        raise RuntimeError(f"NIXL {backend} plugin is not available")
    existing = getattr(agent, "backends", {})
    if backend in existing:
        current = agent.get_backend_params(backend)
        if any(current.get(key) != value for key, value in params.items()):
            raise ValueError(f"incompatible options for NIXL backend {backend}")
        return
    agent.create_backend(backend, params)


def _probe_posix_file_root(root: Path, name: str, params: dict[str, str]) -> None:
    """Create and delete one file so an unwritable root fails startup.

    The client is a new agent named ``{nixl_agent_name}-g4``. It does not query
    or load blocks, and it is not the worker DRAM agent. Device id 0 belongs to
    this probe file; the lane agents already use 0 for their ``ro:`` mount.
    ``rw,create:`` is NIXL path mode for ``open(O_CREAT)``. Deregister only
    closes the descriptor, so the probe file is removed here.
    """
    backend = "POSIX"
    agent = nixl_agent(name, nixl_agent_config(backends=[]))
    _open_backend(agent, backend, params)
    probe = root / f"{name}_test"
    created = agent.register_memory(
        [(0, 0, 0, f"rw,create:{probe}")],
        "FILE",
        backends=[backend],
    )
    if created is None:
        raise RuntimeError("failed to create G4 probe file")
    try:
        if agent.deregister_memory(created, backends=[backend]) is False:
            raise RuntimeError("G4 probe registration did not close")
    finally:
        probe.unlink(missing_ok=True)


@dataclass
class _Fill:
    future: Future[G4Load]
    blocks: dict[BlockKey, list[_TransferRef]]
    deadline: float
    started_at: float | None = None


@dataclass
class _QueuedWrite:
    key: BlockKey
    address: int
    length: int
    deadline: float
    future: Future[bool]
    queued_at: float = field(default_factory=time.monotonic)


@dataclass
class _WriteBatch:
    """Queued writes that share one NIXL transfer."""

    items: list[_QueuedWrite]
    posted: _PostedWrite
    started_at: float = field(default_factory=time.monotonic)


class _G4:
    def __init__(self, kvcr: "_KVCRCore", options: G4Options) -> None:
        if len(kvcr.pool_layouts) != 1:
            raise ValueError("G4 requires one pool matching its contiguous block size")
        self._kvcr = kvcr
        self._block_size_bytes = kvcr.pool_layouts[0][1]
        self._options = options
        self._max_cached_keys = options.max_cached_keys
        self._max_persisted_keys = options.max_persisted_keys
        self._max_pending_query_keys = options.max_pending_query_keys
        self._pending_read_bytes = 0
        self._deliveries: list[tuple[_Fill, _Op]] = []
        self._events: Counter[str] = Counter()
        self._telemetry_lock = threading.Lock()
        self._timings: deque[tuple[str, float, str]] = deque()
        self._max_pending_queries = options.max_pending_queries
        self._max_pending_fills = options.max_pending_fills
        self._max_inflight_writes = options.max_inflight_writes
        self._poll_interval_seconds = options.poll_interval_seconds

        def storage(lane: str) -> G4Storage:
            return G4Storage(
                agent_name=f"{kvcr.nixl_agent_name}-g4-{lane}",
                file=options.file,
                obj=options.obj,
                memos=options.memos,
                max_query_keys=options.max_query_keys,
                max_read_batch=options.max_read_batch,
                max_inflight_reads=options.max_inflight_reads,
                operation_timeout_seconds=kvcr.config.operation_timeout_ms / 1000,
                max_record_bytes=self._block_size_bytes,
                block_size_bytes=self._block_size_bytes,
                poll_interval_seconds=self._poll_interval_seconds,
            )

        self._store = storage("read")
        self._write_store = storage("write")
        self._query_store = storage("check")
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kvcr-g4-read"
        )
        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kvcr-g4-write"
        )
        self._query_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kvcr-g4-check"
        )
        self._queries: dict[Future, list[BlockKey]] = {}
        self._querying: set[BlockKey] = set()
        self._query_started: dict[BlockKey, float] = {}
        # The batch whose storage call has not started. Later keys join it.
        self._open_query: list[BlockKey] | None = None
        self._query_lock = threading.Lock()
        self._breaker = _CheckBreaker(
            _BREAKER_FAILURES,
            _BREAKER_MIN_BACKOFF_SECONDS,
            _BREAKER_MAX_BACKOFF_SECONDS,
        )
        # The batch that is the breaker's probe, and the storage call now
        # running on the check worker: [started, counted as a stall, is probe].
        self._probe_batch: list[BlockKey] | None = None
        self._call: list | None = None
        self._available: OrderedDict[BlockKey, tuple[bool, float]] = OrderedDict()
        # Keys whose file this process wrote or read back. G4 is never
        # reclaimed, so evicting such a block needs no second write.
        self._persisted: OrderedDict[BlockKey, None] = OrderedDict()
        self._fills: list[_Fill] = []
        self._stores: dict[BlockKey, Future[bool]] = {}
        self._store_started: dict[BlockKey, float | None] = {}
        self._write_lock = threading.Lock()
        self._write_queue: list[_QueuedWrite] = []
        self._inflight_writes: list[_WriteBatch] = []
        self._writing = False
        self._close_future: Future | None = None
        self._lane_closes: dict[ThreadPoolExecutor, Future] = {}
        self._closed = False
        self._attach_pool()

    def _attach_pool(self) -> None:
        local = self._kvcr._local_dram
        if local is None:
            return
        regions = tuple(local._pools._regions.values())
        if len(regions) != 1:
            return
        address, length, _slot = regions[0]
        for store in {self._store, self._write_store}:
            store.attach_pinned(address, length, (0,))

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        for region in self._kvcr._memory_regions[0].values():
            if region.mem_type == "DRAM":
                extent = region.size + (region.count - 1) * (
                    region.stride or region.size
                )
                self._store.attach_destination(region.addr, extent)
        _open_backend(
            progress.nixl_agent, self._store._backend, self._store._backend_params
        )
        # The create blocks in NIXL. Running it here puts it on the progress
        # thread, inside the caller's startup_timeout_seconds wait.
        file_options = self._options.file
        mount = self._write_store._mount
        if file_options is not None and file_options.backend == "POSIX":
            if mount is None:
                raise RuntimeError("POSIX G4 probe requires a file root")
            _probe_posix_file_root(
                mount,
                f"{self._kvcr.nixl_agent_name}-g4",
                self._write_store._backend_params,
            )

    def close_progress(self) -> None:
        """The G4 agent outlives progress. close() releases it after transfers stop."""

    def accepts(self, key: BlockKey) -> bool:
        return not self._closed and self._store._key_problem(key) is None

    def resolve_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
        decision: PlacementDecision,
        deadline: float,
    ) -> tuple[PlacementDecision, bool]:
        """Spill one local block into G4. G4 itself is never reclaimed."""
        if source is not CacheTier.LOCAL_G2 or decision != (
            PlacementAction.MOVE_TO,
            CacheTier.G4,
        ):
            return decision, False
        key = meta.block_key
        if self._closed or key in self._stores:
            return (PlacementAction.KEEP, None), False
        if key in self._persisted:
            # The file is already in G4: dropping the G2 copy loses nothing.
            self._persisted.move_to_end(key)
            return (PlacementAction.DROP, None), False
        record = self._kvcr._block_record_map.get(key)
        local = self._kvcr._local_dram
        if record is None or local is None or record.local_dram is None:
            return (PlacementAction.KEEP, None), False
        op_id = ("g4_store", key)
        sources = self._kvcr._claim_local_dram_sources(op_id, (key,))
        if key not in sources:
            return (PlacementAction.KEEP, None), False
        try:
            residency = sources[key]
            if len(residency.slots) != 1:
                raise RuntimeError("G4 store requires one contiguous block")
            ref = local._pools.source_refs(residency, (0,))[0]
            descriptor = self._kvcr._address_descriptor(ref)
            if descriptor.size != self._block_size_bytes:
                raise RuntimeError("G4 store size does not match the pool block")
            future = Future()
            queued = _QueuedWrite(
                key,
                descriptor.addr,
                descriptor.size,
                time.monotonic() + self._kvcr.config.operation_timeout_ms / 1000,
                future,
            )
        except Exception:
            logger.warning("G4 store failed to start", exc_info=True)
            self._recover_store_failure(key, "store failed to start")
            return (PlacementAction.KEEP, None), False
        self._stores[key] = future
        self._store_started[key] = self._kvcr._timer()
        with self._write_lock:
            self._write_queue.append(queued)
            if not self._writing:
                self._writing = True
                self._write_executor.submit(self._run_writes)
        return (PlacementAction.KEEP, None), True

    def _run_writes(self) -> None:
        """Advance the bounded write window on the write agent's worker."""
        inflight = self._inflight_writes
        try:
            self._post_queued_writes(inflight)
            self._write_store._advance_writes(
                [batch.posted for batch in inflight if batch.posted.outcome is None]
            )
            still: list[_WriteBatch] = []
            for batch in inflight:
                if batch.posted.outcome is None:
                    still.append(batch)
                else:
                    self._resolve_batch(batch)
            self._inflight_writes = still
            with self._write_lock:
                if not still and not self._write_queue:
                    self._writing = False
                    return
                # Wait between polls only when nothing new can be posted.
                # Otherwise yield immediately to post the next batch.
                delay = (
                    0.0
                    if self._write_queue
                    and sum(len(batch.items) for batch in still)
                    < self._max_inflight_writes
                    else self._poll_interval_seconds
                )
        except Exception:
            logger.warning("G4 writes failed", exc_info=True)
            self._fail_open_writes(inflight)
            return
        self._yield_writes(delay)

    def _yield_writes(self, delay: float) -> None:
        """Return this worker, then queue another slice behind anything waiting."""
        if delay > 0:
            time.sleep(delay)
        with self._write_lock:
            if not self._writing:
                return
            if not self._inflight_writes and not self._write_queue:
                self._writing = False
                return
            self._write_executor.submit(self._run_writes)

    def _post_queued_writes(self, inflight: list[_WriteBatch]) -> None:
        """Expire queued entries separately, then post one fresh write batch."""
        room = self._max_inflight_writes - sum(len(batch.items) for batch in inflight)
        if room <= 0:
            return
        with self._write_lock:
            if not self._write_queue:
                return
            now = time.monotonic()
            expired = [item for item in self._write_queue if item.deadline <= now]
            self._write_queue[:] = [
                item for item in self._write_queue if item.deadline > now
            ]
            for item in expired:
                item.future.set_result(False)
            count = min(room, _MAX_BATCH_WRITE, len(self._write_queue))
            items = [self._write_queue.pop(0) for _ in range(count)]
        if not items:
            if expired:
                self._event("write_queue_expired", len(expired))
            return
        self._event("write_queue_expired", len(expired))
        with self._telemetry_lock:
            self._timings.extend(
                ("g4_spill_queue", now - item.queued_at, "started") for item in items
            )
        try:
            started_at = time.monotonic()
            posted, accepted = self._write_store._post_writes(
                [(item.key, item.address, item.length) for item in items],
                None,
            )
        except TimeoutError:
            posted, accepted = None, []
        except Exception:
            logger.warning("G4 store failed", exc_info=True)
            posted, accepted = None, []
        taken = set(accepted)
        for position, item in enumerate(items):
            if position not in taken:
                self._event("write_rejected")
                item.future.set_result(False)
        if posted is None:
            return
        batch = _WriteBatch(
            [items[position] for position in accepted], posted, started_at
        )
        if posted.outcome is not None:
            self._resolve_batch(batch)
        else:
            inflight.append(batch)

    def _resolve_batch(self, batch: _WriteBatch) -> None:
        results = batch.posted.results or [False] * len(batch.items)
        with self._telemetry_lock:
            result = (
                "success" if all(results) else "partial" if any(results) else "failed"
            )
            self._timings.append(
                ("g4_write", time.monotonic() - batch.started_at, result)
            )
        for item, ok in zip(batch.items, results, strict=True):
            if not item.future.done():
                item.future.set_result(bool(ok))

    def _fail_open_writes(self, inflight: list[_WriteBatch]) -> None:
        retained: list[_WriteBatch] = []
        for batch in inflight:
            posted = batch.posted
            if posted.outcome is None:
                try:
                    self._write_store._finish_write(posted, False)
                except Exception:
                    logger.warning("G4 write cleanup failed", exc_info=True)
                if posted.outcome is None:
                    # Native I/O is not confirmed stopped. Completing the futures
                    # would drop the G2 source claims and reuse their slots.
                    retained.append(batch)
                    continue
            self._resolve_batch(batch)
        self._inflight_writes = retained
        with self._write_lock:
            queued = list(self._write_queue)
            self._write_queue.clear()
            self._writing = bool(retained)
        for item in queued:
            if not item.future.done():
                item.future.set_result(False)
        if retained:
            self._yield_writes(self._poll_interval_seconds)

    def query(self, keys: tuple[BlockKey, ...]) -> set[BlockKey]:
        """Return the keys known to be in G4. See ``query_state``."""
        return self.query_state(keys)[0]

    def query_state(
        self, keys: tuple[BlockKey, ...]
    ) -> tuple[set[BlockKey], set[BlockKey]]:
        """Enqueue unknown presence checks without blocking the framework.

        Returns the keys known to be in G4 and the keys whose check has not
        finished. The caller answers the second set with a retry, not a miss.
        """
        if self._closed:
            return set(), set()
        now = time.monotonic()
        mode = self._breaker.state(now)
        if mode == "open":
            # Storage keeps failing or hanging: report a miss, call nothing.
            self._event("check_skipped_breaker")
            return set(), set()
        if mode == "probe":
            return set(), self._start_probe(keys, now)
        stalled = self._check_stalled(now)
        found = set()
        unknown = set()
        pending = []
        for key in dict.fromkeys(keys):
            if not self.accepts(key):
                continue
            if self._options.trust_own_writes and key in self._persisted:
                self._persisted.move_to_end(key)
                found.add(key)
                self._event("check_skipped_known")
                continue
            known = self._available.get(key)
            if known is not None and now < known[1]:
                if known[0]:
                    found.add(key)
            else:
                started = self._query_started.get(key)
                if (
                    started is not None
                    and now - started >= self._kvcr.config.operation_timeout_ms / 1000
                ):
                    self._event("query_timeout")
                    continue
                if stalled and key not in self._querying:
                    # The check worker is stuck. A new check would only queue
                    # behind it, so answer now rather than after a wait.
                    self._event("check_skipped_stalled")
                    continue
                unknown.add(key)
                if key not in self._querying:
                    pending.append(key)
        if pending:
            with self._query_lock:
                # Keys that arrive before this call starts share it.
                room = max(0, self._max_pending_query_keys - len(self._querying))
                if len(pending) > room:
                    self._event("query_capacity", len(pending) - room)
                    unknown.difference_update(pending[room:])
                pending = pending[:room]
                if not pending:
                    return found, unknown
                open_query = self._open_query
                if open_query is not None:
                    open_query.extend(pending)
                    self._querying.update(pending)
                    self._query_started.update((key, now) for key in pending)
                elif len(self._queries) < self._max_pending_queries:
                    self._open_query = pending
                    future = self._query_executor.submit(
                        self._timed,
                        "g4_check",
                        self._run_query,
                        pending,
                        queued_at=now,
                    )
                    self._queries[future] = pending
                    self._querying.update(pending)
                    self._query_started.update((key, now) for key in pending)
                else:
                    unknown.difference_update(pending)
                    self._event("query_capacity", len(pending))
        return found, unknown

    def _run_query(self, batch: list[BlockKey]) -> list[G4QueryResult]:
        started = time.monotonic()
        with self._query_lock:
            keys = tuple(batch)
            if self._open_query is batch:
                self._open_query = None
            probe = batch is self._probe_batch
            call = self._call = [started, False, probe]
        try:
            results = self._query_store.query(keys)
        except BaseException:
            self._end_call(call, False)
            raise
        self._end_call(
            call,
            time.monotonic() - started < self._operation_timeout()
            and any(
                result.status is not G4Availability.CHECK_FAILED for result in results
            ),
        )
        return results

    def _operation_timeout(self) -> float:
        return self._kvcr.config.operation_timeout_ms / 1000

    def _end_call(self, call: list, ok: bool) -> None:
        with self._query_lock:
            if self._call is call:
                self._call = None
            counted = call[1]
        # A call that outlived the timeout was counted as a failure already.
        if not counted:
            self._event(self._breaker.record(ok, time.monotonic(), call[2]) or "")

    def _check_stalled(self, now: float) -> bool:
        with self._query_lock:
            call = self._call
            return call is not None and now - call[0] >= self._operation_timeout()

    def _start_probe(self, keys: tuple[BlockKey, ...], now: float) -> set[BlockKey]:
        """Run one check, for the first key not already being checked."""
        for key in dict.fromkeys(keys):
            if not self.accepts(key) or key in self._querying:
                continue
            batch = [key]
            with self._query_lock:
                if len(self._queries) >= self._max_pending_queries:
                    return set()
                self._probe_batch = batch
                self._breaker.begin_probe()
                future = self._query_executor.submit(
                    self._timed, "g4_check", self._run_query, batch, queued_at=now
                )
                self._queries[future] = batch
                self._querying.add(key)
                self._query_started[key] = now
            self._event("breaker_probe")
            return {key}
        return set()

    def _event(self, reason: str, count: int = 1) -> None:
        if not count or not reason:
            return
        with self._telemetry_lock:
            self._events[reason] += count

    def _timed(
        self, scope: str, function, *args, queued_at: float | None = None, **kwargs
    ):
        started = time.monotonic()
        result = "failed"
        try:
            value = function(*args, **kwargs)
            result = "success"
            if isinstance(value, G4Load):
                served = sum(
                    block.status is G4LoadStatus.LOADED for block in value.blocks
                )
                result = (
                    "success"
                    if served == len(value.blocks)
                    else "partial"
                    if served
                    else "failed"
                )
            elif isinstance(value, list) and any(
                isinstance(item, G4QueryResult)
                and item.status is G4Availability.CHECK_FAILED
                for item in value
            ):
                result = "failed"
            return value
        finally:
            with self._telemetry_lock:
                if queued_at is not None:
                    self._timings.append(
                        (scope + "_queue", started - queued_at, "started")
                    )
                self._timings.append((scope, time.monotonic() - started, result))

    def _admit_read(self, count: int) -> bool:
        if len(self._fills) + len(self._deliveries) >= self._max_pending_fills:
            self._event("read_jobs_capacity")
            return False
        if (
            self._pending_read_bytes + count * self._block_size_bytes
            > self._options.max_pending_read_bytes
        ):
            self._event("read_bytes_capacity")
            return False
        return True

    def _submit_read(self, slots, deadline: float) -> Future[G4Load]:
        kwargs = {}
        if self._options.trust_own_writes:
            kwargs["known_keys"] = frozenset(
                key for key, _address, _length in slots if key in self._persisted
            )
        future = self._executor.submit(
            self._timed,
            "g4_read",
            self._store.load_into,
            slots,
            deadline,
            queued_at=time.monotonic(),
            **kwargs,
        )
        self._pending_read_bytes += len(slots) * self._block_size_bytes
        return future

    def start_deliver(self, op_handle, blocks, deadline: float) -> bool | None:
        """None selects managed staging for noncontiguous or remote destinations."""
        if not self._options.direct_delivery:
            return None
        slots = []
        try:
            for key, refs in blocks.items():
                if len(refs) != 1:
                    return None
                region = self._kvcr._region(refs[0])
                if region.mem_type != "DRAM" or region.size != self._block_size_bytes:
                    return None
                slots.append(self._slot(key, refs[0]))
        except ValueError:
            return None
        if self._closed or not self._admit_read(len(blocks)):
            return False
        if self._breaker.state(time.monotonic()) != "closed":
            self._event("read_skipped_breaker")
            return False
        op = _Op(("g4_deliver", op_handle), frozenset(blocks))
        self._kvcr._add_block_dependencies(op, new_operation=True)
        try:
            remaining = max(0.0, deadline - self._kvcr._clock())
            future = self._submit_read(tuple(slots), time.monotonic() + remaining)
        except BaseException:
            self._kvcr._remove_block_dependencies(op)
            raise
        self._deliveries.append(
            (_Fill(future, dict(blocks), deadline, self._kvcr._timer()), op)
        )
        return True

    def _finish_deliveries(self) -> None:
        for fill, op in tuple(self._deliveries):
            if not fill.future.done():
                continue
            self._deliveries.remove((fill, op))
            self._pending_read_bytes -= len(fill.blocks) * self._block_size_bytes
            loaded = {}
            try:
                loaded = {block.key: block for block in fill.future.result().blocks}
            except CancelledError:
                pass
            except Exception:
                logger.warning("G4 direct delivery failed", exc_info=True)
            expired = self._closed or self._kvcr._clock() >= fill.deadline
            results = {}
            for key in fill.blocks:
                block = loaded.get(key)
                self._available.pop(key, None)
                if block is not None and block.status is G4LoadStatus.LOADED:
                    self._remember_persisted(key)
                    results[key] = _load_result(block, expired)
                else:
                    self._persisted.pop(key, None)
                    self._event(
                        "read_"
                        + (
                            block.reason
                            if block is not None and block.reason
                            else "failed"
                        )
                    )
                    results[key] = _load_result(block, expired)
            try:
                self._record_deliver(fill, loaded, expired)
                self._kvcr._complete(op.op_id[1], results)
            finally:
                self._kvcr._remove_block_dependencies(op)

    def start_fill(
        self, blocks: dict[BlockKey, list[_TransferRef]], deadline: float
    ) -> bool:
        if (
            self._closed
            or not self._admit_read(len(blocks))
            or any(len(refs) != 1 for refs in blocks.values())
        ):
            return False
        if self._breaker.state(time.monotonic()) != "closed":
            self._event("read_skipped_breaker")
            return False
        try:
            slots = tuple(self._slot(key, refs[0]) for key, refs in blocks.items())
        except Exception:
            logger.warning("G4 fill could not address a pool slot", exc_info=True)
            return False
        # The worker receives slot addresses and writes them through NIXL. The
        # slot stays reserved until that read returns, so a deadline cannot
        # reuse it underneath the transfer.
        remaining = max(0.0, deadline - self._kvcr._clock())
        future = self._submit_read(slots, time.monotonic() + remaining)
        self._fills.append(_Fill(future, dict(blocks), deadline, self._kvcr._timer()))
        return True

    def _slot(self, key: BlockKey, ref: _TransferRef) -> tuple[BlockKey, int, int]:
        region = self._kvcr._region(ref)
        if region.size != self._block_size_bytes:
            raise RuntimeError("G4 fill size does not match the pool block")
        address = region.addr + ref.element_index * (region.stride or region.size)
        return key, address, region.size

    def poll_main(self) -> None:
        with self._telemetry_lock:
            timings = list(self._timings)
            self._timings.clear()
            events = self._events.copy()
            self._events.clear()
        stats = self._kvcr._stats
        if stats is not None:
            for scope, elapsed, result in timings:
                stats.observe_histogram(
                    "kvcr_duration_seconds", elapsed, (scope, result)
                )
            for reason, count in events.items():
                stats.increase_counter(G4_EVENTS_METRIC, count, (reason,))
        self._finish_deliveries()
        self._finish_stores()
        self._count_stalled_check()
        for future, keys in tuple(self._queries.items()):
            if not future.done():
                continue
            del self._queries[future]
            self._querying.difference_update(keys)
            for key in keys:
                self._query_started.pop(key, None)
            try:
                results = future.result()
            except Exception:
                logger.warning("G4 presence check failed", exc_info=True)
                results = []
            for result in results:
                if result.status is G4Availability.CHECK_FAILED:
                    self._event("check_failed")
                elif result.status is G4Availability.MISSING:
                    self._event("check_missing")
                self._available[result.key] = (
                    result.status is G4Availability.AVAILABLE,
                    time.monotonic() + _QUERY_TTL_SECONDS,
                )
                self._available.move_to_end(result.key)
        while len(self._available) > self._max_cached_keys:
            self._available.popitem(last=False)
        self._reap_fills()

    def _count_stalled_check(self) -> None:
        """A storage call past the operation timeout counts once as a failure."""
        now = time.monotonic()
        with self._query_lock:
            call = self._call
            if call is None or call[1] or now - call[0] < self._operation_timeout():
                return
            call[1] = True
            probe = call[2]
        self._event("check_stalled")
        self._event(self._breaker.record(False, now, probe) or "")

    def _reap_fills(self) -> None:
        for fill in tuple(self._fills):
            if fill.future.done():
                self._finish_fill(fill)

    def _finish_fill(self, fill: _Fill) -> None:
        self._fills.remove(fill)
        self._pending_read_bytes -= len(fill.blocks) * self._block_size_bytes
        loaded: dict[BlockKey, G4LoadedBlock] = {}
        expired = self._kvcr._clock() >= fill.deadline
        try:
            loaded = {block.key: block for block in fill.future.result().blocks}
        except CancelledError:
            expired = True
        except Exception:
            logger.warning("G4 fill failed", exc_info=True)
        for key in fill.blocks:
            self._finish_key(key, loaded.get(key), expired)
        self._record_deliver(fill, loaded, expired)

    def _record_deliver(
        self,
        fill: _Fill,
        loaded: dict[BlockKey, G4LoadedBlock],
        expired: bool,
    ) -> None:
        """Count blocks read from G4 into G2: all, some or none of the fill."""
        served = sum(
            block.status is G4LoadStatus.LOADED and not expired
            for block in loaded.values()
        )
        if served == len(fill.blocks):
            result = "success"
        elif served:
            result = "partial"
        else:
            result = "failed"
        self._kvcr._record_duration(_DELIVER_SCOPE, fill.started_at, result)
        self._count_blocks(_DELIVER_SCOPE, served)

    def _count_blocks(self, scope: str, blocks: int) -> None:
        stats = self._kvcr._stats
        if stats is None or blocks <= 0:
            return
        stats.increase_counter(TRANSFER_BLOCKS_METRIC, blocks, (scope,))
        stats.increase_counter(
            TRANSFER_BYTES_METRIC, blocks * self._block_size_bytes, (scope,)
        )

    def _finish_key(
        self, key: BlockKey, block: G4LoadedBlock | None, expired: bool
    ) -> None:
        """Publish one key. The payload is already in its G2 slot."""
        self._available.pop(key, None)
        if block is not None and block.status is G4LoadStatus.LOADED:
            self._remember_persisted(key)
        else:
            self._persisted.pop(key, None)
            self._event(
                "read_"
                + (block.reason if block is not None and block.reason else "failed")
            )
        record = self._kvcr._block_record_map.get(key)
        residency = record.local_dram if record is not None else None
        success = (
            not expired
            and residency is not None
            and not residency.remote_cancelled
            and block is not None
            and block.status is G4LoadStatus.LOADED
        )
        failure = _load_result(block, expired)
        self._kvcr._complete_local_dram_fill(
            (key,),
            success=success,
            failures={key: _FAILED_RESULT if failure.success else failure},
        )

    def _finish_stores(self) -> None:
        for key, future in tuple(self._stores.items()):
            if not future.done():
                continue
            self._stores.pop(key, None)
            started_at = self._store_started.pop(key, None)
            try:
                stored = bool(future.result())
            except Exception:
                logger.warning("G4 store failed", exc_info=True)
                stored = False
            self._kvcr._record_transfer(
                _SPILL_SCOPE, started_at, stored, 1, self._block_size_bytes
            )
            if stored:
                self._remember_persisted(key)
                self._available[key] = (True, time.monotonic() + _QUERY_TTL_SECONDS)
                self._available.move_to_end(key)
                self._kvcr._publish_inventory((key,), CacheTier.G4, removed=False)
                self._retire_local_sources(("g4_store", key))
            else:
                self._event("write_failed")
                self._recover_store_failure(key, "transfer failed")

    def _remember_persisted(self, key: BlockKey) -> None:
        self._persisted[key] = None
        self._persisted.move_to_end(key)
        while len(self._persisted) > self._max_persisted_keys:
            self._persisted.popitem(last=False)

    def _recover_store_failure(self, key: BlockKey, reason: str) -> None:
        record = self._kvcr._block_record_map[key]
        local = self._kvcr._local_dram
        if local is None or record.local_dram is None:
            raise RuntimeError("G4 move failed without local DRAM")
        self._kvcr._policy.decide_recovery(
            self._kvcr._block_meta(
                key,
                record,
                local._pools._size_bytes(record.local_dram),
            ),
            PlacementFailure(
                attempted=(PlacementAction.MOVE_TO, CacheTier.G4),
                source=CacheTier.LOCAL_G2,
                reason=reason,
                failure_count=1,
            ),
        )
        self._retire_local_sources(("g4_store", key))

    def _retire_local_sources(self, op_id: tuple[str, BlockKey]) -> None:
        sources = self._kvcr._local_dram_sources_by_op.get(op_id)
        if not sources:
            return
        local = self._kvcr._local_dram
        if local is None:
            raise RuntimeError("G4 move completed without local DRAM")
        local._pools.retire_sources(sources)
        self._kvcr._release_local_dram_sources(op_id)

    @staticmethod
    def _close_lane(store: G4Storage) -> None:
        store._retry_cleanup()
        if store._pending_cleanup or not store.detach_pinned():
            raise RuntimeError("G4 transfers or registrations are still active")
        store.close()

    def close(self) -> None:
        """Keep all agents and caller buffers alive until native I/O stops."""
        self._closed = True
        for future in self._queries:
            future.cancel()
        reads = [*self._fills, *(fill for fill, _op in self._deliveries)]
        for fill in reads:
            fill.future.cancel()
        futures = [
            *self._stores.values(),
            *self._queries,
            *(fill.future for fill in reads),
        ]
        for future in futures:
            if future.done():
                continue
            try:
                future.result(timeout=1.0)
            except Exception:
                logger.warning(
                    "G4 operation did not finish during close", exc_info=True
                )
        if any(not future.done() for future in futures):
            raise RuntimeError("G4 operations are still active")
        self._stores.clear()
        self._store_started.clear()
        self._queries.clear()
        self._querying.clear()
        self._query_started.clear()
        self._reap_fills()
        self._finish_deliveries()
        lanes = (
            (self._executor, self._store),
            (self._write_executor, self._write_store),
            (self._query_executor, self._query_store),
        )
        # Each close executes on its owning worker after that lane's queued work.
        for executor, store in lanes:
            future = self._lane_closes.get(executor)
            if future is None or (future.done() and future.exception() is not None):
                self._lane_closes[executor] = executor.submit(self._close_lane, store)
        self._close_future = self._lane_closes[self._executor]
        for future in self._lane_closes.values():
            future.result(timeout=1.0)
        for executor, _store in lanes:
            executor.shutdown(wait=False)

    def telemetry_state(self) -> dict[str, int]:
        return {
            "g4_pending_queries": len(self._queries),
            "g4_pending_fills": len(self._fills),
            "g4_pending_direct": len(self._deliveries),
            "g4_pending_query_keys": len(self._querying),
            "g4_pending_read_bytes": self._pending_read_bytes,
            "g4_pending_stores": len(self._stores),
            "g4_queued_writes": len(self._write_queue),
            "g4_inflight_writes": sum(len(b.items) for b in self._inflight_writes),
        }

    def is_quiescent(self) -> bool:
        return (
            not self._fills
            and not self._deliveries
            and not self._stores
            and len(self._lane_closes) == 3
            and all(
                future.done() and future.exception() is None
                for future in self._lane_closes.values()
            )
        )
