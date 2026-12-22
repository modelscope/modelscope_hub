"""SHA256 prefix export for multipart uploads.

``SHA256State`` is the pure Python reference implementation. The multipart
scanner obtains a state class from :func:`select_sha256_engine`, which prefers a
native libcrypto binding (thousands of times faster) and self-tests it before
use; any failure falls back to the pure Python engine.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.util
import hashlib
import json
import os
import platform
import struct
import sys
import threading
from collections.abc import Callable

from .._multipart_protocol import MultipartError
from ..constants import SHA256_LIBCRYPTO_PATH
from .logger import get_logger

logger = get_logger(__name__)

_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_K = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
)
_MASK = 0xFFFFFFFF


def _rotate(value: int, bits: int) -> int:
    return ((value >> bits) | (value << (32 - bits))) & _MASK


class SHA256State:
    """Incremental SHA256 with aligned internal-state export."""

    def __init__(self) -> None:
        self._h = list(_IV)
        self._tail = b""
        self._count = 0

    def _compress(self, block: bytes) -> None:
        words = list(struct.unpack(">16I", block))
        for index in range(16, 64):
            x, y = words[index - 15], words[index - 2]
            words.append(
                (
                    words[index - 16]
                    + (_rotate(x, 7) ^ _rotate(x, 18) ^ (x >> 3))
                    + words[index - 7]
                    + (_rotate(y, 17) ^ _rotate(y, 19) ^ (y >> 10))
                )
                & _MASK
            )
        a, b, c, d, e, f, g, h = self._h
        for index, word in enumerate(words):
            t1 = (
                h + (_rotate(e, 6) ^ _rotate(e, 11) ^ _rotate(e, 25)) + ((e & f) ^ (~e & g)) + _K[index] + word
            ) & _MASK
            t2 = ((_rotate(a, 2) ^ _rotate(a, 13) ^ _rotate(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & _MASK
            a, b, c, d, e, f, g, h = (t1 + t2) & _MASK, a, b, c, (d + t1) & _MASK, e, f, g
        self._h = [(x + y) & _MASK for x, y in zip(self._h, (a, b, c, d, e, f, g, h))]

    def update(self, data: bytes) -> None:
        self._count += len(data)
        data = self._tail + data
        end = len(data) // 64 * 64
        for offset in range(0, end, 64):
            self._compress(data[offset : offset + 64])
        self._tail = data[end:]

    def copy(self) -> SHA256State:
        result = SHA256State()
        result._h, result._tail, result._count = list(self._h), self._tail, self._count
        return result

    def digest(self) -> bytes:
        result = self.copy()
        count = self._count
        result.update(b"\x80" + b"\x00" * ((55 - count) % 64) + struct.pack(">Q", count * 8))
        return struct.pack(">8I", *result._h)

    def export_state(self) -> tuple[int, tuple[int, ...]]:
        if self._tail:
            raise ValueError("Prefix must be 64-byte aligned")
        return self._count, tuple(self._h)


def prefix_header(offset: int, words: tuple[int, ...]) -> str:
    if offset < 0 or offset % 64 or len(words) != 8 or offset * 8 >= 1 << 64:
        raise MultipartError("Invalid SHA256 prefix boundary.")
    if any(type(word) is not int or not 0 <= word <= _MASK for word in words):
        raise MultipartError("Invalid SHA256 prefix words.")
    bits = offset * 8
    value = {"hash_type": "sha256", "Nl": str(bits & _MASK), "Nh": str(bits >> 32), "num": "0", "md_len": "32"}
    value.update({f"h{i}": str(word) for i, word in enumerate(words)})
    return base64.b64encode(json.dumps(value, separators=(",", ":")).encode("utf-8")).decode("ascii")


# --- Native libcrypto engine -------------------------------------------------
#
# OpenSSL's SHA256_CTX is {SHA256_LONG h[8]; SHA256_LONG Nl, Nh; SHA256_LONG
# data[16]; unsigned int num, md_len;} = 112 bytes on every platform OpenSSL
# supports (the context holds no pointer). The fields are exactly the chaining
# values the server's X-Oss-Hash-Ctx encodes, so the SDK exports them without
# reimplementation of the compression function. The layout is verified by the
# self-test below before the engine is ever used for an upload.


class Sha256Ctx(ctypes.Structure):
    _fields_ = [
        ("h", ctypes.c_uint32 * 8),
        ("Nl", ctypes.c_uint32),
        ("Nh", ctypes.c_uint32),
        ("data", ctypes.c_uint32 * 16),
        ("num", ctypes.c_uint),
        ("md_len", ctypes.c_uint),
    ]


class _OpenSSL:
    """A loaded libcrypto with SHA256_Init/Update/Final bound to ``Sha256Ctx``."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.lib = ctypes.CDLL(path)
        lib = self.lib
        lib.SHA256_Init.argtypes = [ctypes.POINTER(Sha256Ctx)]
        lib.SHA256_Init.restype = ctypes.c_int
        lib.SHA256_Update.argtypes = [ctypes.POINTER(Sha256Ctx), ctypes.c_void_p, ctypes.c_size_t]
        lib.SHA256_Update.restype = ctypes.c_int
        lib.SHA256_Final.argtypes = [ctypes.c_void_p, ctypes.POINTER(Sha256Ctx)]
        lib.SHA256_Final.restype = ctypes.c_int

    def version(self) -> str:
        for name in ("OpenSSL_version", "SSLeay_version"):
            func = getattr(self.lib, name, None)
            if func is not None:
                func.restype = ctypes.c_char_p
                func.argtypes = [ctypes.c_int]
                return str(func(0) or b"", "ascii", "replace")
        return "unknown"


def _candidate_paths() -> list[str]:
    explicit = SHA256_LIBCRYPTO_PATH.strip()
    if explicit:
        # An explicit path is strict: never silently substitute another library.
        return [explicit] if os.path.isabs(explicit) else []
    found = ctypes.util.find_library("crypto")
    paths = [found] if found else []
    if sys.platform == "win32":
        paths.append(os.path.join(sys.base_prefix, "DLLs", "libcrypto-3.dll"))
        paths.append(os.path.join(sys.base_prefix, "DLLs", "libcrypto-1_1.dll"))
    elif sys.platform == "darwin":
        paths.append("/usr/lib/libcrypto.dylib")
        paths.append("/opt/homebrew/opt/openssl@3/lib/libcrypto.3.dylib")
    paths.extend(("libcrypto.so.3", "libcrypto.so.1.1"))
    return paths


def _load_openssl() -> tuple[_OpenSSL | None, str]:
    """Return ``(library, failure)``; ``library`` is None when nothing usable loaded."""
    explicit = SHA256_LIBCRYPTO_PATH.strip()
    if explicit and not os.path.isabs(explicit):
        return None, f"MODELSCOPE_SHA256_LIBCRYPTO_PATH must be an absolute path: {explicit}"
    failures: list[str] = []
    for path in _candidate_paths():
        try:
            return _OpenSSL(path), ""
        except (OSError, AttributeError) as error:
            failures.append(f"{path}: {error}")
    return None, "; ".join(failures) or "no libcrypto candidate"


class OpenSSLSHA256State:
    """Incremental SHA256 backed by libcrypto; same interface as :class:`SHA256State`."""

    def __init__(self, openssl: _OpenSSL) -> None:
        self._openssl = openssl
        self._ctx = Sha256Ctx()
        if openssl.lib.SHA256_Init(ctypes.byref(self._ctx)) != 1:
            raise MultipartError("libcrypto SHA256_Init failed.")

    @classmethod
    def from_state(cls, openssl: _OpenSSL, count: int, words: tuple[int, ...]) -> OpenSSLSHA256State:
        """Restore a state exported by :meth:`export_state` (used by the self-test)."""
        prefix_header(count, words)
        state = cls(openssl)
        ctx = state._ctx
        for index, word in enumerate(words):
            ctx.h[index] = word
        ctx.Nl, ctx.Nh, ctx.num, ctx.md_len = (count * 8) & _MASK, (count * 8) >> 32, 0, 32
        return state

    def update(self, data: bytes) -> None:
        if not isinstance(data, bytes):
            data = bytes(data)
        if data and self._openssl.lib.SHA256_Update(ctypes.byref(self._ctx), data, len(data)) != 1:
            raise MultipartError("libcrypto SHA256_Update failed.")

    def copy(self) -> OpenSSLSHA256State:
        result = self.__class__(self._openssl)
        ctypes.memmove(ctypes.byref(result._ctx), ctypes.byref(self._ctx), ctypes.sizeof(Sha256Ctx))
        return result

    def digest(self) -> bytes:
        result = self.copy()
        out = ctypes.create_string_buffer(32)
        if self._openssl.lib.SHA256_Final(out, ctypes.byref(result._ctx)) != 1:
            raise MultipartError("libcrypto SHA256_Final failed.")
        return out.raw[:32]

    def export_state(self) -> tuple[int, tuple[int, ...]]:
        ctx = self._ctx
        if ctx.num:
            raise ValueError("Prefix must be 64-byte aligned")
        bits = int(ctx.Nl) + (int(ctx.Nh) << 32)
        return bits // 8, tuple(int(ctx.h[i]) for i in range(8))


def _self_test(openssl: _OpenSSL) -> str:
    """Return an empty string when layout and export/continue semantics agree with hashlib."""
    try:
        state = OpenSSLSHA256State(openssl)
        ctx = state._ctx
        if tuple(ctx.h[i] for i in range(8)) != _IV or ctx.Nl or ctx.Nh or ctx.num or ctx.md_len != 32:
            return "initial state is not the SHA256 IV"
        payload = os.urandom(1024 * 1024 + 37)
        for chunk in (payload[:65536], payload[65536:700000], payload[700000:]):
            state.update(chunk)
        expected = hashlib.sha256(payload).digest()
        if state.digest() != expected:
            return "digest differs from hashlib"
        if state.digest() != expected:
            return "digest() is not idempotent"
        prefix = OpenSSLSHA256State(openssl)
        prefix.update(payload[:-37])
        count, words = prefix.export_state()
        resumed = OpenSSLSHA256State.from_state(openssl, count, words)
        resumed.update(payload[-37:])
        if resumed.digest() != expected:
            return "exported state does not continue the digest"
        try:
            state.export_state()
        except ValueError:
            return ""
        return "unaligned prefix did not raise"
    except Exception as error:  # noqa: BLE001 - any failure means: do not use this library
        return f"{type(error).__name__}: {error}"


Sha256StateFactory = Callable[[], SHA256State | OpenSSLSHA256State]
_ENGINE: tuple[Sha256StateFactory, str] | None = None
_ENGINE_LOCK = threading.Lock()


def select_sha256_engine() -> tuple[Sha256StateFactory, str]:
    """Return ``(factory, backend)`` where backend is ``"openssl"`` or ``"python"``.

    The choice is made once per process and guarded by a lock; the native
    library is accepted only after :func:`_self_test` passes.
    """
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = _select()
        return _ENGINE


def _select() -> tuple[Sha256StateFactory, str]:
    openssl, failure = _load_openssl()
    if openssl is not None:
        problem = _self_test(openssl)
        if not problem:
            return (lambda: OpenSSLSHA256State(openssl)), "openssl"
        failure = f"{openssl.path} ({openssl.version()}) self-test failed: {problem}"
    logger.warning(
        "modelscope_hub: native SHA256 prefix engine unavailable on %s (%s); multipart uploads fall back "
        "to the pure Python engine, which is thousands of times slower. Point "
        "MODELSCOPE_SHA256_LIBCRYPTO_PATH at a libcrypto to enable the native engine.",
        f"{sys.platform}/{platform.machine()}",
        failure,
    )
    return SHA256State, "python"
