# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""G4 storage that stops answering, through the real NIXL OBJ and POSIX plugins.

S3 freezes behind a TCP proxy. File storage freezes in G4's NIXL calls: reads
stay in progress and presence queries block until the thaw.
"""

import ctypes
import threading
import time
import uuid
from contextlib import closing, contextmanager

import pytest
from _g4_freeze_proxy import FreezeProxy
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _new_kvcr,
)
from nixl import nixl_agent, nixl_agent_config

from kvcr.config import G4ObjectOptions, G4Options, KVCRConfig, LocalDramOptions
from kvcr.identity import KV_VERSION, SharedBlockId
from kvcr.types import BlockKey, CacheTier, OpEntryStatus, QueryStatus

_SIZE = 16
_TIMEOUT_MS = 1000
# Longer than one breaker backoff (1 s), so after it only the stall rule can
# still hold the breaker open.
_PAST_BACKOFF_SECONDS = 1.5
# Generous bound for one state change on a slow CI runner.
_WAIT_SECONDS = 15.0
# A held NIXL call gives up after this, so a broken test cannot hang the run.
_HOLD_LIMIT_SECONDS = 60.0


@pytest.fixture
def frozen_s3(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    moto_server = pytest.importorskip("moto.server")
    from botocore.config import Config
    from werkzeug.serving import make_server

    probe = nixl_agent(f"obj-check-{uuid.uuid4().hex}", nixl_agent_config(backends=[]))
    if not probe.get_plugin_mem_types("OBJ"):
        pytest.skip("NIXL OBJ plugin could not be loaded")
    # Without it every OBJ backend spends seconds probing EC2 instance metadata.
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    app = moto_server.DomainDispatcherApplication(moto_server.create_backend_app)
    # Threaded: a connection held by the proxy must not block the others.
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    proxy = FreezeProxy(("127.0.0.1", server.server_port))
    try:
        obj = G4ObjectOptions(
            bucket=f"kvcr-blocks-{uuid.uuid4().hex}",
            endpoint=f"http://127.0.0.1:{proxy.port}",
            access_key="test-access",
            secret_key="test-secret",
            prefix="kvcr",
            region="us-east-1",
            backend_options={"num_threads": "1"},
        )
        with closing(
            boto3.client(
                "s3",
                endpoint_url=f"http://127.0.0.1:{server.server_port}",
                aws_access_key_id=obj.access_key,
                aws_secret_access_key=obj.secret_key,
                region_name=obj.region,
                config=Config(s3={"addressing_style": "path"}),
            )
        ) as s3:
            s3.create_bucket(Bucket=obj.bucket)
            yield obj, s3, proxy
    finally:
        try:
            proxy.close()
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


class _NixlFreeze:
    """Hold G4's NIXL calls while frozen: reads stay in progress, queries block."""

    def __init__(self, monkeypatch, *, reads: bool) -> None:
        self._flowing = threading.Event()
        self._flowing.set()
        if reads:
            check = nixl_agent.check_xfer_state

            def held_state(agent, handle) -> str:
                state = check(agent, handle)
                return state if self._flowing.is_set() else "PROC"

            monkeypatch.setattr(nixl_agent, "check_xfer_state", held_state)
        else:
            query = nixl_agent.query_memory

            def held_query(agent, *args, **kwargs):
                assert self._flowing.wait(_HOLD_LIMIT_SECONDS)
                return query(agent, *args, **kwargs)

            monkeypatch.setattr(nixl_agent, "query_memory", held_query)

    def freeze(self) -> None:
        self._flowing.clear()

    def thaw(self) -> None:
        self._flowing.set()


@contextmanager
def _thawed_on_exit(freeze: FreezeProxy | _NixlFreeze):
    """Thaw before the runner closes, so a failed test does not leave reads hung."""
    try:
        yield
    finally:
        freeze.thaw()


def _put_block(s3, obj: G4ObjectOptions, key: BlockKey, payload: bytes) -> None:
    name = SharedBlockId(
        version=KV_VERSION,
        block_key=key,
        block_size_bytes=len(payload),
        prefix=obj.prefix,
    ).object_key()
    s3.put_object(Bucket=obj.bucket, Key=name, Body=payload)


def _storage_runner(destination, *, local=None, **storage):
    primary = FakeNixlAgent()
    primary.state = "DONE"
    return _new_kvcr(
        primary,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", _SIZE)],
            operation_timeout_ms=_TIMEOUT_MS,
        ),
        framework_regions=[_buffer_region(destination, _SIZE)],
        local_dram=(
            None
            if local is None
            else LocalDramOptions([("", ctypes.addressof(local), _SIZE)])
        ),
        g4=G4Options(
            **storage,
            breaker_min_backoff_seconds=1.0,
            breaker_max_backoff_seconds=2.0,
        ),
    )


class _Timeline:
    """G4 events and finished operations, timed from the freeze."""

    def __init__(self, kvcr, monkeypatch) -> None:
        self._kvcr = kvcr
        self.start = time.monotonic()
        self.events: list[tuple[float, str]] = []
        self.completed: dict = {}
        g4 = kvcr._core._g4
        record = g4._event

        def recording(reason: str, count: int = 1) -> None:
            if reason and count:
                self.events.append((self.elapsed(), reason))
            record(reason, count)

        monkeypatch.setattr(g4, "_event", recording)

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def reset(self) -> None:
        self.start = time.monotonic()
        self.events.clear()

    def count(self, reason: str) -> int:
        return sum(seen == reason for _at, seen in self.events)

    def first(self, reason: str) -> float | None:
        return next((at for at, seen in self.events if seen == reason), None)

    def pump(self) -> None:
        for handle, results in self._kvcr.poll_completed():
            self.completed[handle] = (self.elapsed(), results)

    def wait(self, condition, what: str, timeout: float = _WAIT_SECONDS):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump()
            value = condition()
            if value:
                return value
            time.sleep(0.005)
        raise AssertionError(f"{what} not reached; timeline {self.summary()}")

    def wait_event(self, reason: str) -> float:
        at = self.wait(lambda: self.first(reason), reason)
        assert at is not None
        return at

    def wait_done(self, handle):
        return self.wait(lambda: self.completed.get(handle), f"op {handle}")

    def hold(self, until: float) -> None:
        """Keep the runner polled until ``until`` seconds after the freeze."""
        while self.elapsed() < until:
            self.pump()
            time.sleep(0.01)

    def summary(self) -> list[tuple[float, str]]:
        seen: dict[str, float] = {}
        for at, reason in self.events:
            seen.setdefault(reason, round(at, 2))
        return sorted(((at, reason) for reason, at in seen.items()))


def _breaker_query(kvcr, timeline: _Timeline, keys) -> list:
    """Query while the breaker is open; the answer must skip storage."""
    before = timeline.count("check_skipped_breaker")
    answer = kvcr.query(keys)
    assert timeline.count("check_skipped_breaker") > before
    return answer


def test_frozen_s3_load_check_stalls_the_lane_and_opens_the_breaker(
    frozen_s3, monkeypatch
) -> None:
    obj, s3, proxy = frozen_s3
    key = BlockKey(b"frozen-read")
    payload = b"frozen-payload!!"
    _put_block(s3, obj, key, payload)
    destination = ctypes.create_string_buffer(_SIZE)
    pool = ctypes.create_string_buffer(_SIZE)
    with (
        closing(_storage_runner(destination, local=pool, obj=obj)) as kvcr,
        _thawed_on_exit(proxy),
    ):
        timeline = _Timeline(kvcr, monkeypatch)
        kvcr.query((key,))
        timeline.wait(
            lambda: kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
            "presence check",
        )
        timeline.reset()
        proxy.freeze()
        # The G2 fill starts while the breaker is closed, then hangs in the
        # load's presence check, before any payload transfer.
        fetch = kvcr.fetch((key,))
        finished_at, results = timeline.wait_done(fetch)
        assert results[key].status is OpEntryStatus.TIMEOUT
        assert results[key].reason == "deadline"
        assert _TIMEOUT_MS / 1000 - 0.05 <= finished_at < 5
        stalled_at = timeline.wait_event("read_stalled")
        opened_at = timeline.wait_event("breaker_opened")
        assert _TIMEOUT_MS / 1000 - 0.05 <= stalled_at <= opened_at < 5
        assert _breaker_query(kvcr, timeline, (key,)) == [(QueryStatus.MISS, None)]
        deliver = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][key].status is OpEntryStatus.FAILED
        assert timeline.first("read_skipped_stalled") is not None
        # Past one backoff the stalled lane still holds the breaker open.
        timeline.hold(opened_at + _PAST_BACKOFF_SECONDS)
        assert _breaker_query(kvcr, timeline, (key,)) == [(QueryStatus.MISS, None)]
        assert timeline.first("breaker_probe") is None
        assert timeline.first("breaker_closed") is None

        proxy.thaw()
        thawed_at = timeline.elapsed()
        timeline.wait(
            lambda: kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
            "presence after thaw",
        )
        assert (
            thawed_at
            < timeline.first("breaker_probe")
            <= timeline.first("breaker_closed")
        )
        # The frozen load returns once storage answers, past its deadline.
        assert timeline.first("read_deadline") is not None
        deliver = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][key].success, timeline.summary()
        assert destination.raw == payload


def test_frozen_s3_check_stalls_and_opens_the_breaker(frozen_s3, monkeypatch) -> None:
    obj, s3, proxy = frozen_s3
    present, absent = BlockKey(b"frozen-check"), BlockKey(b"never-stored")
    payload = b"checked-payload!"
    _put_block(s3, obj, present, payload)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_storage_runner(destination, obj=obj)) as kvcr, _thawed_on_exit(proxy):
        timeline = _Timeline(kvcr, monkeypatch)
        proxy.freeze()
        assert kvcr.query((present, absent)) == [
            (QueryStatus.FETCHING, CacheTier.G4),
            (QueryStatus.FETCHING, CacheTier.G4),
        ]
        stalled_at = timeline.wait_event("check_stalled")
        opened_at = timeline.wait_event("breaker_opened")
        assert _TIMEOUT_MS / 1000 - 0.05 <= stalled_at <= opened_at < 5
        assert (
            _breaker_query(kvcr, timeline, (present, absent))
            == [(QueryStatus.MISS, None)] * 2
        )
        timeline.hold(opened_at + _PAST_BACKOFF_SECONDS)
        # A key not in the hung check would be probed if the breaker let go.
        fresh = BlockKey(b"asked-while-frozen")
        assert (
            _breaker_query(kvcr, timeline, (present, absent, fresh))
            == [(QueryStatus.MISS, None)] * 3
        )
        assert timeline.first("breaker_probe") is None

        proxy.thaw()
        thawed_at = timeline.elapsed()
        timeline.wait(
            lambda: (
                kvcr.query((present, absent))
                == [(QueryStatus.FETCHABLE, CacheTier.G4), (QueryStatus.MISS, None)]
            ),
            "presence after thaw",
        )
        assert (
            thawed_at
            < timeline.first("breaker_probe")
            <= timeline.first("breaker_closed")
        )
        deliver = kvcr.deliver({present: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][present].success, timeline.summary()
        assert destination.raw == payload


def _put_file(root, key: BlockKey, payload: bytes) -> None:
    path = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=len(payload), prefix="kvcr"
    ).file_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_frozen_file_read_times_out_and_opens_the_breaker(
    tmp_path, monkeypatch
) -> None:
    held, other = BlockKey(b"frozen-file-read"), BlockKey(b"loaded-after-thaw")
    payloads = {held: b"held-file-block!", other: b"thawed-file-blk!"}
    for key, payload in payloads.items():
        _put_file(tmp_path, key, payload)
    freeze = _NixlFreeze(monkeypatch, reads=True)
    destination = ctypes.create_string_buffer(_SIZE)
    pool = ctypes.create_string_buffer(_SIZE)
    with (
        closing(
            _storage_runner(destination, local=pool, root=tmp_path, prefix="kvcr")
        ) as kvcr,
        _thawed_on_exit(freeze),
    ):
        timeline = _Timeline(kvcr, monkeypatch)
        for key in payloads:
            kvcr.query((key,))
            timeline.wait(
                lambda key=key: (
                    kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
                ),
                "presence check",
            )
        timeline.reset()
        freeze.freeze()
        fetch = kvcr.fetch((held,))
        finished_at, results = timeline.wait_done(fetch)
        assert results[held].status is OpEntryStatus.TIMEOUT
        assert results[held].reason == "deadline"
        assert _TIMEOUT_MS / 1000 - 0.05 <= finished_at < 5
        stalled_at = timeline.wait_event("read_stalled")
        opened_at = timeline.wait_event("breaker_opened")
        assert _TIMEOUT_MS / 1000 - 0.05 <= stalled_at <= opened_at < 5
        assert _breaker_query(kvcr, timeline, (other,)) == [(QueryStatus.MISS, None)]
        deliver = kvcr.deliver({other: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][other].status is OpEntryStatus.FAILED
        assert timeline.first("read_skipped_stalled") is not None
        timeline.hold(opened_at + _PAST_BACKOFF_SECONDS)
        assert _breaker_query(kvcr, timeline, (other,)) == [(QueryStatus.MISS, None)]
        assert timeline.first("breaker_closed") is None

        freeze.thaw()
        thawed_at = timeline.elapsed()
        timeline.wait(
            lambda: kvcr.query((other,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)],
            "presence after thaw",
        )
        assert thawed_at < timeline.first("breaker_closed")
        deliver = kvcr.deliver({other: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][other].success, timeline.summary()
        assert destination.raw == payloads[other]


def test_frozen_file_check_stalls_and_opens_the_breaker(tmp_path, monkeypatch) -> None:
    present, absent = BlockKey(b"frozen-file-check"), BlockKey(b"never-stored")
    payload = b"checked-file-blk"
    _put_file(tmp_path, present, payload)
    freeze = _NixlFreeze(monkeypatch, reads=False)
    destination = ctypes.create_string_buffer(_SIZE)
    with (
        closing(_storage_runner(destination, root=tmp_path, prefix="kvcr")) as kvcr,
        _thawed_on_exit(freeze),
    ):
        timeline = _Timeline(kvcr, monkeypatch)
        freeze.freeze()
        assert kvcr.query((present, absent)) == [
            (QueryStatus.FETCHING, CacheTier.G4),
            (QueryStatus.FETCHING, CacheTier.G4),
        ]
        stalled_at = timeline.wait_event("check_stalled")
        opened_at = timeline.wait_event("breaker_opened")
        assert _TIMEOUT_MS / 1000 - 0.05 <= stalled_at <= opened_at < 5
        timeline.hold(opened_at + _PAST_BACKOFF_SECONDS)
        fresh = BlockKey(b"asked-while-frozen")
        assert (
            _breaker_query(kvcr, timeline, (present, absent, fresh))
            == [(QueryStatus.MISS, None)] * 3
        )
        assert timeline.first("breaker_probe") is None

        freeze.thaw()
        thawed_at = timeline.elapsed()
        timeline.wait(
            lambda: (
                kvcr.query((present, absent))
                == [(QueryStatus.FETCHABLE, CacheTier.G4), (QueryStatus.MISS, None)]
            ),
            "presence after thaw",
        )
        assert (
            thawed_at
            < timeline.first("breaker_probe")
            <= timeline.first("breaker_closed")
        )
        deliver = kvcr.deliver({present: [_mem_descriptor(0)]})
        assert timeline.wait_done(deliver)[1][present].success, timeline.summary()
        assert destination.raw == payload
