# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Block identity: shared block id."""

import hashlib

import msgspec
import pytest

from kvcr.identity import (
    DIR_LAYOUT,
    DIR_WIDTHS,
    KV_VERSION,
    MAX_HEADER_BYTES,
    MAX_PREFIX_BYTES,
    RecordError,
    SharedBlockId,
    decode_header,
    encode_header,
    parse_dir_layout,
)
from kvcr.types import BlockKey

_KEY = BlockKey(b"block-hash")
_DIGEST = hashlib.sha256(_KEY).hexdigest()
_BLOCK_ID = SharedBlockId(
    version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
)


def test_storage_names(tmp_path) -> None:
    assert _BLOCK_ID.digest() == _DIGEST
    assert _BLOCK_ID.object_key() == f"tenant-a/{KV_VERSION}/16/{_DIGEST}"
    assert _BLOCK_ID.object_key(raw=True) == f"tenant-a/raw-v1/16/{_DIGEST}"
    path = _BLOCK_ID.file_path(tmp_path)
    assert path == (
        tmp_path
        / "tenant-a"
        / str(KV_VERSION)
        / "16"
        / _DIGEST[:4]
        / _DIGEST[4:8]
        / _DIGEST[8:]
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"payload")
    same_id = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
    )
    assert same_id.file_path(tmp_path).read_bytes() == b"payload"
    assert {same_id: "block"}[_BLOCK_ID] == "block"


@pytest.mark.parametrize(
    "prefix,key,size",
    [
        ("tenant-b", _KEY, 16),
        ("tenant-a", b"other", 16),
        # The block size is part of the name, so a worker that disagrees on it
        # reads nothing rather than a payload of the wrong length.
        ("tenant-a", _KEY, 32),
    ],
)
def test_storage_names_separate_blocks(tmp_path, prefix, key, size) -> None:
    other = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=size, prefix=prefix
    )
    assert other.object_key() != _BLOCK_ID.object_key()
    assert other.file_path(tmp_path) != _BLOCK_ID.file_path(tmp_path)


def test_file_and_object_names_share_one_namespace() -> None:
    path = _BLOCK_ID.file_path("/root")
    head, _, digest = _BLOCK_ID.object_key().rpartition("/")
    # The same prefix/version/block size, then a fan-out only files need.
    assert str(path).startswith(f"/root/{head}/")
    assert "".join(path.relative_to(f"/root/{head}").parts) == digest


@pytest.mark.parametrize("key", [b"\x00/\xff", bytes(range(256)), b"a"])
def test_binary_keys_become_fixed_length_names(tmp_path, key) -> None:
    block_id = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=16, prefix="tenant-a"
    )
    # Hashing hides every byte of the key, so no name needs escaping or
    # splitting however long or binary the key is.
    assert block_id.digest() == hashlib.sha256(key).hexdigest()
    path = block_id.file_path(tmp_path)
    parts = path.relative_to(tmp_path).parts
    assert len(parts) == 4 + len(DIR_WIDTHS)
    assert all(len(part.encode("utf-8")) <= 255 for part in parts)
    assert all(
        len(part.encode("utf-8")) <= 255 for part in block_id.object_key().split("/")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"payload")
    assert path.read_bytes() == b"payload"


def test_default_layout_fans_out_two_levels(tmp_path) -> None:
    assert DIR_LAYOUT == "2b:2b:"
    assert DIR_WIDTHS == (2, 2)
    path = _BLOCK_ID.file_path(tmp_path)
    # Two hex digits per digest byte: 4-character directories, and the rest of
    # the 32-byte digest as the file name.
    assert [len(part) for part in path.relative_to(tmp_path).parts[-3:]] == [4, 4, 56]


@pytest.mark.parametrize(
    "layout,widths", [("2b:2b:", (2, 2)), ("1b:", (1,)), ("3b:1b:2b:", (3, 1, 2))]
)
def test_dir_layout_is_configurable(tmp_path, layout, widths) -> None:
    assert parse_dir_layout(layout) == widths
    path = _BLOCK_ID.file_path(tmp_path, widths)
    parts = path.relative_to(tmp_path).parts[3:]
    assert [len(part) for part in parts[:-1]] == [width * 2 for width in widths]
    # Every digest byte lands in exactly one component, in order.
    assert "".join(parts) == _DIGEST


@pytest.mark.parametrize(
    "bad",
    [
        "2b:2b",  # no trailing colon
        "",
        ":",
        "b:",
        "2b::",
        "2:",
        "0b:",
        "2x:",
        "-1b:",
        "2B:",
        "128b:",  # a level too wide for one name component
        "32b:",  # consumes the whole digest, leaving no file name
        "16b:16b:",
        "2b:" * 32,
        1,
    ],
)
def test_bad_dir_layout_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="layout"):
        parse_dir_layout(bad)


def test_prefix_is_required() -> None:
    with pytest.raises(TypeError, match="prefix"):
        SharedBlockId(version=KV_VERSION, block_key=_KEY, block_size_bytes=16)  # type: ignore[call-arg]
    with pytest.raises(RecordError, match="prefix"):
        SharedBlockId(
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=""
        )


@pytest.mark.parametrize("bad", [b"", b"x" * 257, "text", 1])
def test_bad_key_is_refused(bad) -> None:
    with pytest.raises(RecordError):
        SharedBlockId(
            version=KV_VERSION,
            block_key=bad,  # type: ignore[arg-type]
            block_size_bytes=16,
            prefix="tenant-a",
        )


@pytest.mark.parametrize("bad_size", [0, -1, True, "16"])
def test_bad_block_size_is_refused(bad_size) -> None:
    with pytest.raises(RecordError, match="block size"):
        SharedBlockId(
            version=KV_VERSION,
            block_key=_KEY,
            block_size_bytes=bad_size,  # type: ignore[arg-type]
            prefix="tenant-a",
        )


@pytest.mark.parametrize(
    "bad_prefix", [1, b"tenant", ".", "..", "/*/", "ten/ant-a", "tenant a", "a\x00b"]
)
def test_bad_prefix_is_refused(bad_prefix) -> None:
    with pytest.raises(RecordError, match="prefix"):
        SharedBlockId(  # type: ignore[arg-type]
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=bad_prefix
        )


@pytest.mark.parametrize("prefix", ["a" * 255, "é" * 127 + "a", "界" * 85])
def test_prefix_byte_limit_allows_filesystem_component(tmp_path, prefix) -> None:
    assert len(prefix.encode("utf-8")) == MAX_PREFIX_BYTES
    block_id = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=prefix
    )
    path = block_id.file_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"payload")
    assert path.read_bytes() == b"payload"


@pytest.mark.parametrize("prefix", ["a" * 256, "é" * 128, "界" * 85 + "a"])
def test_overlong_prefix_is_refused(prefix) -> None:
    assert len(prefix.encode("utf-8")) == MAX_PREFIX_BYTES + 1
    block_id = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=prefix
    )
    with pytest.raises(RecordError, match="prefix.*255.*bytes"):
        block_id.object_key()
    with pytest.raises(RecordError, match="prefix.*255.*bytes"):
        block_id.file_path("/root")


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_unsupported_version_is_refused(version) -> None:
    with pytest.raises(ValueError, match="unsupported version"):
        SharedBlockId(
            version=version, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
        )


def test_key_prefixes_can_coexist_on_disk(tmp_path) -> None:
    for key in (b"a" * 64, b"a" * 65, b"a" * 128, b"a" * 129):
        block_id = SharedBlockId(
            version=KV_VERSION, block_key=key, block_size_bytes=16, prefix="tenant-a"
        )
        path = block_id.file_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(key)
        assert path.read_bytes() == key


def test_same_id_round_trip() -> None:
    header = encode_header(_BLOCK_ID)
    short = encode_header(
        SharedBlockId(
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="a"
        )
    )
    assert len(header) == len(short) == MAX_HEADER_BYTES
    found = decode_header(memoryview(header).cast("I"), block_id=_BLOCK_ID)
    assert found == _BLOCK_ID
    assert {found: "extent"}[_BLOCK_ID] == "extent"


def test_other_id_is_rejected() -> None:
    header = encode_header(_BLOCK_ID)
    other_key = SharedBlockId(
        version=KV_VERSION,
        block_key=BlockKey(b"other"),
        block_size_bytes=16,
        prefix="tenant-a",
    )
    other_size = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=32, prefix="tenant-a"
    )
    other_prefix = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="tenant-b"
    )
    for other in (other_key, other_size, other_prefix):
        with pytest.raises(RecordError, match="incompatible"):
            decode_header(header, block_id=other)


def test_overlong_extent_header_is_refused() -> None:
    with pytest.raises(RecordError, match="too large"):
        encode_header(
            SharedBlockId(
                version=KV_VERSION,
                block_key=_KEY,
                block_size_bytes=16,
                prefix="a" * MAX_HEADER_BYTES,
            )
        )


def test_length_cannot_run_past_the_header() -> None:
    # A body that fills the header still decodes if a too-large length is sliced
    # down to the buffer. The declared length has to be rejected first.
    block_id = None
    header = b""
    for count in range(1, MAX_HEADER_BYTES):
        candidate = SharedBlockId(
            version=KV_VERSION,
            block_key=_KEY,
            block_size_bytes=16,
            prefix="a" * count,
        )
        try:
            encoded = encode_header(candidate)
        except RecordError:
            break
        if encoded[-1] != 0:
            block_id, header = candidate, encoded
    assert block_id is not None and len(header) == MAX_HEADER_BYTES
    forged = bytearray(header)
    forged[:4] = (int.from_bytes(forged[:4], "little") + 1).to_bytes(4, "little")
    with pytest.raises(RecordError, match="malformed"):
        decode_header(forged, block_id=block_id)


def test_decode_rejects_untrusted_bytes() -> None:
    good = encode_header(_BLOCK_ID)
    dirty = bytearray(good)
    dirty[-1] = 1
    overrun = bytearray(MAX_HEADER_BYTES)
    overrun[:4] = MAX_HEADER_BYTES.to_bytes(4, "little")
    for bad in (
        b"",
        b"\xc1",
        good[:-1],
        good + b"x",
        bytes(MAX_HEADER_BYTES + 1),
        dirty,
        overrun,
    ):
        with pytest.raises(RecordError):
            decode_header(bad, block_id=_BLOCK_ID)
    # Fixed header: little-endian uint32 length, msgpack body, zero pad.
    length = int.from_bytes(good[:4], "little")
    record = msgspec.msgpack.decode(good[4 : 4 + length])
    record[0] = 2
    body = msgspec.msgpack.encode(record)
    forged = len(body).to_bytes(4, "little") + body
    forged += bytes(MAX_HEADER_BYTES - len(forged))
    with pytest.raises(RecordError, match="unsupported version"):
        decode_header(forged, block_id=_BLOCK_ID)
    oversized = memoryview(bytes(MAX_HEADER_BYTES * 2)).cast("I")
    with pytest.raises(RecordError, match="too large"):
        decode_header(oversized, block_id=_BLOCK_ID)
