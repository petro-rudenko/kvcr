# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Identities for block extents and names for file and object storage.

Storage names encode the compatibility prefix, record version, block size and
digest of the block key. Extents carry the identity in a fixed-size header.
Both represent the identity without reading any payload bytes.
"""

import hashlib
import struct
from pathlib import Path

import msgspec

# Bump when the record layout changes.
KV_VERSION = 1

# Layout segment used by existing G4 OBJ and DOCA_MEMOS entries.
_RAW_OBJECT_LAYOUT = "raw-v1"

# Opaque framework keys are short hashes. Longer keys are refused.
MAX_BLOCK_KEY_BYTES = 256
# Supported filesystem component limit, measured in UTF-8 bytes.
MAX_PREFIX_BYTES = 255

# Reject before decode. Large enough for a longest key, the other fields,
# and msgpack tags; this is the only cap on prefix length. Stored headers are
# always this size, so the block payload starts at this offset.
MAX_HEADER_BYTES = 1024
# Msgpack body length. The rest is zero padding; a reader does not parse to
# find where the header ends. Msgpack itself rejects trailing bytes, and the
# body may end in zero, so the length is what makes the padding ignorable.
_HEADER_LEN = struct.Struct("<I")

# A block is named by the SHA-256 of its key. Hashing keeps every name the same
# length whatever the key holds, so a fan-out directory name can never collide
# with a file name, and no name needs splitting to fit a path component.
_DIGEST_BYTES = hashlib.sha256().digest_size
_NAME_MAX = 255

# Directory fan-out for file storage, as a run of digest byte widths: "2b:2b:"
# is two directories of two digest bytes each, then the rest of the digest as
# the file name. Two levels of 65,536 entries keep a leaf near one file until
# billions of blocks share one prefix, version and block size. Every host
# sharing a file root must use the same layout, or they look in different
# directories and silently miss each other's blocks.
DIR_LAYOUT = "2b:2b:"


class RecordError(ValueError):
    """A stored block identity is invalid."""


def parse_dir_layout(layout: str) -> tuple[int, ...]:
    """Digest byte widths per directory level, as ``2b:2b:`` spells them.

    Call this once where the layout is configured and pass the result to
    ``file_path``, rather than parsing it per block.
    """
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
        # Hex doubles the width, so a level must still fit one name component.
        if width > _NAME_MAX // 2:
            raise ValueError("directory layout segment is too wide for a name")
        widths.append(width)
    if not widths or sum(widths) >= _DIGEST_BYTES:
        raise ValueError("directory layout leaves no file name")
    return tuple(widths)


DIR_WIDTHS = parse_dir_layout(DIR_LAYOUT)


def _version(value: object) -> int:
    if type(value) is not int or value != KV_VERSION:
        raise ValueError(f"unsupported version {value!r}")
    return value


def _block_size(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise RecordError("block size must be a positive integer")
    return value


def _prefix(value: object) -> str:
    if type(value) is not str:
        raise RecordError("prefix must be a string")
    if not value:
        raise RecordError("prefix must not be empty")
    if not all(ch.isalnum() or ch in "_-" for ch in value):
        raise RecordError("prefix must be letters, digits, '_', or '-'")
    return value


def _storage_prefix(value: object) -> str:
    prefix = _prefix(value)
    if len(prefix.encode("utf-8")) > MAX_PREFIX_BYTES:
        raise RecordError(f"prefix must be at most {MAX_PREFIX_BYTES} UTF-8 bytes")
    return prefix


def _block_key(value: object) -> bytes:
    if type(value) is not bytes or not 1 <= len(value) <= MAX_BLOCK_KEY_BYTES:
        raise RecordError(f"block key must be 1..{MAX_BLOCK_KEY_BYTES} bytes")
    return value


class SharedBlockId(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    array_like=True,
    forbid_unknown_fields=True,
):
    """One stored block's identity.

    The adapter generates ``prefix`` from model revision, dtype, partition,
    and cache layout. Compatible workers reuse it across restarts; incompatible
    data requires a different prefix to prevent incorrect cache reuse. KVCR
    requires a non-empty namespace of letters, digits, ``_``, or ``-``.
    Named storage limits it to 255 UTF-8 bytes.
    """

    version: int
    block_key: bytes
    block_size_bytes: int
    prefix: str

    def __post_init__(self) -> None:
        _version(self.version)
        _block_key(self.block_key)
        _block_size(self.block_size_bytes)
        _prefix(self.prefix)

    def _digest(self) -> bytes:
        return hashlib.sha256(self.block_key).digest()

    def digest(self) -> str:
        """Lowercase hex SHA-256 of the block key: this block's stored name."""
        return self._digest().hex()

    def _namespace(self) -> tuple[str, str, str]:
        return (
            _storage_prefix(self.prefix),
            str(self.version),
            str(self.block_size_bytes),
        )

    def object_key(self, *, raw: bool = False) -> str:
        """Object-store key, ``<prefix>/<version>/<block size>/<digest>``.

        G4 raw payloads use ``raw-v1`` as the version segment. Object keys
        use the full digest without directory fan-out.
        """
        prefix, version, block_size = self._namespace()
        layout = _RAW_OBJECT_LAYOUT if raw else version
        return f"{prefix}/{layout}/{block_size}/{self.digest()}"

    def file_path(
        self,
        root: str | Path,
        dir_widths: tuple[int, ...] = DIR_WIDTHS,
    ) -> Path:
        """Place this block under the file backend's storage root.

        ``<root>/<prefix>/<version>/<block size>/`` then one directory per
        ``dir_widths`` entry, and the rest of the digest as the file name.
        ``dir_widths`` comes from ``parse_dir_layout``; every host sharing the
        root must pass the same widths.
        """
        digest = self._digest()
        path = Path(root).joinpath(*self._namespace())
        offset = 0
        for width in dir_widths:
            path /= digest[offset : offset + width].hex()
            offset += width
        return path / digest[offset:].hex()


_ENCODER = msgspec.msgpack.Encoder()
_DECODER = msgspec.msgpack.Decoder(SharedBlockId)


def encode_header(block_id: SharedBlockId) -> bytes:
    """Header KVCR writes in front of a block-extent payload.

    Always ``MAX_HEADER_BYTES`` long. The payload begins at that offset.
    """
    if type(block_id) is not SharedBlockId:
        raise RecordError("block id must be a SharedBlockId")
    encoded = _ENCODER.encode(block_id)
    pad = MAX_HEADER_BYTES - _HEADER_LEN.size - len(encoded)
    if pad < 0:
        raise RecordError("header is too large")
    return _HEADER_LEN.pack(len(encoded)) + encoded + bytes(pad)


def decode_header(
    data: bytes | bytearray | memoryview,
    *,
    block_id: SharedBlockId,
) -> SharedBlockId:
    """Reject a header that is malformed or is another shared block id."""
    if type(block_id) is not SharedBlockId:
        raise RecordError("block id must be a SharedBlockId")
    view = memoryview(data)
    if view.nbytes > MAX_HEADER_BYTES:
        raise RecordError("header is too large")
    if view.nbytes < MAX_HEADER_BYTES:
        raise RecordError("header is truncated")
    # Item size may not be one byte; the header layout is byte-oriented.
    view = view.cast("B")
    (length,) = _HEADER_LEN.unpack_from(view)
    body_end = _HEADER_LEN.size + length
    if body_end > MAX_HEADER_BYTES or any(view[body_end:]):
        raise RecordError("malformed record")
    try:
        found = _DECODER.decode(view[_HEADER_LEN.size : body_end])
    except (msgspec.DecodeError, ValueError, TypeError) as error:
        raise RecordError(f"malformed record: {error}") from error
    if found != block_id:
        raise RecordError("incompatible record")
    return found
