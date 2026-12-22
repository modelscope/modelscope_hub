"""Private settings and URL binding for resumable uploads."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

from . import constants as c
from .errors import InvalidParameter
from .utils._sha256_state import select_sha256_engine
from .utils.logger import get_logger

logger = get_logger(__name__)

_PROTOCOL_KEYS = frozenset({"resumable_multipart", "action", "part_size", "part_number", "sha256", "size"})
WEIGHTS_PATH = "/api/v1/models/aigc/weights"
MultipartKind = Literal["repo_blob", "aigc_weights"]


def canonical_origin(url: str) -> str:
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username is not None:
            raise ValueError
        port = parsed.port
        host = parsed.hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        return f"https://{host}" + (f":{port}" if port and port != 443 else "")
    except ValueError as exc:
        raise InvalidParameter("Multipart targets require a valid HTTPS origin without credentials.") from exc


MULTIPART_REPO_TYPES = frozenset({"model", "dataset", "studio", "skill", "agent"})


def _bounded(value: int, low: int, high: int, default: int, name: str) -> int:
    if not low <= value <= high:
        warnings.warn(f"{name} is outside [{low}, {high}]; using {default}.", UserWarning, stacklevel=3)
        return default
    return value


@dataclass(frozen=True)
class MultipartTarget:
    """One resumable endpoint: a repository blob href or the LoRA weights URL."""

    kind: MultipartKind
    url: str
    repo_id: str = ""
    repo_type: str = ""
    sha256: str = ""
    size: int = 0

    @classmethod
    def aigc_weights(cls, endpoint: str, sha256: str, size: int) -> MultipartTarget:
        # The file identity travels in the query; it must not be baked into the URL.
        return cls("aigc_weights", endpoint.rstrip("/") + WEIGHTS_PATH, "", "aigc_weights", sha256, size)


@dataclass(frozen=True)
class MultipartSettings:
    mode: str
    threshold: int
    part_size: int
    origins: frozenset[str]
    requests: int
    part_workers: int
    hash_workers: int
    chunk_size: int
    response_bytes: int
    lock_timeout: int
    recovery_rounds: int
    recovery_actions: int
    reinitializations: int
    token_refreshes: int
    retry_after: int
    control_read_timeout: int
    settle_seconds: int
    pure_python_max: int
    hash_backend: str = "python"
    endpoint_origin: str = ""

    @classmethod
    def load(cls, endpoint: str, override: str | None = None) -> MultipartSettings:
        # A per-call mode wins over the environment; everything else stays global.
        raw_mode = c.UPLOAD_MULTIPART_MODE if override is None else override
        name = "MODELSCOPE_UPLOAD_MULTIPART_MODE" if override is None else "multipart"
        if not isinstance(raw_mode, str):
            raise InvalidParameter(f"{name} must be off, auto or required.")
        mode = raw_mode.strip().lower()
        if mode not in {"off", "auto", "required"}:
            raise InvalidParameter(f"{name} must be off, auto or required.")
        origins: set[str] = set()
        part_size = 0
        hash_backend = "python"
        endpoint_origin = ""
        if mode != "off":
            hash_backend = select_sha256_engine()[1]
            endpoint_origin = canonical_origin(endpoint)
            origins.add(endpoint_origin)
            for value in c.UPLOAD_MULTIPART_TRUSTED_ORIGINS.split(","):
                if not value.strip():
                    continue
                raw = value.strip()
                parsed = urlsplit(raw)
                if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                    raise InvalidParameter("MODELSCOPE_UPLOAD_MULTIPART_TRUSTED_ORIGINS accepts origins only.")
                origins.add(canonical_origin(raw))
            try:
                part_size = c._parse_byte_size(str(c.UPLOAD_MULTIPART_PART_SIZE))
            except (ValueError, TypeError) as exc:
                raise InvalidParameter("MODELSCOPE_UPLOAD_MULTIPART_PART_SIZE is invalid.") from exc
            if part_size != 0 and (not 100 * 1024 <= part_size <= 64 * 1024**2 or part_size % 64):
                raise InvalidParameter("Multipart part size must be 100 KiB..64 MiB and divisible by 64, or zero.")
        return cls(
            mode,
            c.UPLOAD_MULTIPART_THRESHOLD_BYTES,
            part_size,
            frozenset(origins),
            c.UPLOAD_MULTIPART_MAX_CONCURRENT_REQUESTS,
            c.UPLOAD_MULTIPART_PART_WORKERS,
            c.UPLOAD_MULTIPART_HASH_WORKERS,
            _bounded(
                c.UPLOAD_MULTIPART_IO_CHUNK_SIZE_BYTES,
                64 * 1024,
                8 * 1024**2,
                1024**2,
                "MODELSCOPE_UPLOAD_MULTIPART_IO_CHUNK_SIZE",
            ),
            _bounded(
                c.UPLOAD_MULTIPART_MAX_RESPONSE_BYTES,
                512 * 1024,
                16 * 1024**2,
                4 * 1024**2,
                "MODELSCOPE_UPLOAD_MULTIPART_MAX_RESPONSE_BYTES",
            ),
            c.UPLOAD_MULTIPART_LOCK_TIMEOUT_SECONDS,
            c.UPLOAD_MULTIPART_MAX_RECOVERY_ROUNDS,
            c.UPLOAD_MULTIPART_MAX_RECOVERY_ACTIONS,
            c.UPLOAD_MULTIPART_MAX_REINITIALIZATIONS,
            c.UPLOAD_MULTIPART_MAX_TOKEN_REFRESHES,
            c.UPLOAD_MULTIPART_MAX_RETRY_AFTER_SECONDS,
            _bounded(
                c.UPLOAD_MULTIPART_CONTROL_READ_TIMEOUT_SECONDS,
                60,
                3600,
                300,
                "MODELSCOPE_UPLOAD_MULTIPART_CONTROL_READ_TIMEOUT_SECONDS",
            ),
            _bounded(
                c.UPLOAD_MULTIPART_COMPLETE_SETTLE_SECONDS,
                5,
                120,
                15,
                "MODELSCOPE_UPLOAD_MULTIPART_COMPLETE_SETTLE_SECONDS",
            ),
            c.UPLOAD_MULTIPART_PURE_PYTHON_MAX_BYTES,
            hash_backend,
            endpoint_origin,
        )

    def candidate(self, repo_type: str, size: int, data: object) -> bool:
        if not (
            self.mode != "off"
            and repo_type in MULTIPART_REPO_TYPES
            and size > 0
            and size >= self.threshold
            and isinstance(data, (str, Path, bytes))
        ):
            return False
        if self.hash_backend == "python" and self.pure_python_max > 0 and size > self.pure_python_max:
            # The pure Python prefix engine hashes at well under 1 MiB/s; auto mode
            # keeps the ordinary PUT, required mode only warns.
            message = "Multipart prefix hashing runs on the slow pure Python engine for %d bytes."
            if self.mode == "auto":
                logger.warning(message + " Using the ordinary blob upload instead.", size)
                return False
            logger.warning(message, size)
        return True

    def validate_target(self, target: MultipartTarget) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", target.sha256) or target.size <= 0:
            raise InvalidParameter("Invalid multipart content binding.")
        parsed = urlsplit(target.url)
        origin = canonical_origin(target.url)
        if origin not in self.origins or parsed.fragment:
            raise InvalidParameter("Multipart target is outside the trusted origins.")
        if re.search(r"%(?:2f|5c)", parsed.path, re.IGNORECASE):
            raise InvalidParameter("Encoded separators are not allowed in multipart targets.")
        if any(key in _PROTOCOL_KEYS for key, _ in parse_qsl(parsed.query, keep_blank_values=True)):
            raise InvalidParameter("Multipart target already contains protocol parameters.")
        if target.kind == "aigc_weights":
            # Weight uploads only ever talk to the configured site itself.
            if origin != self.endpoint_origin:
                raise InvalidParameter("Multipart weight target is not the configured endpoint.")
            if unquote(parsed.path) != WEIGHTS_PATH or parsed.query:
                raise InvalidParameter("Multipart weight target must be the bare weights URL.")
            return target.url
        parts = target.repo_id.split("/")
        if len(parts) != 2 or any(not p or p in {".", ".."} or "\\" in p for p in parts):
            raise InvalidParameter("Multipart repository ID must be owner/name.")
        expected = f"/api/v1/repos/{target.repo_type}s/{'/'.join(parts)}/blobs/{target.sha256}/{target.size}"
        if unquote(parsed.path) != expected:
            raise InvalidParameter("Multipart target does not match the current file and repository.")
        return target.url


def action_url(target: MultipartTarget, action: str, **params: int) -> str:
    query: dict[str, str | int] = {"resumable_multipart": "true", "action": action}
    if target.kind == "aigc_weights":
        # Every weights action carries the whole-file identity.
        query.update(sha256=target.sha256, size=target.size)
    query.update(params)
    return target.url + ("&" if urlsplit(target.url).query else "?") + urlencode(query, quote_via=quote)
