"""Resumable multipart pre-upload for LoRA weights (``PUT /api/v1/models/aigc/weights``)."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ._multipart_config import MultipartSettings, MultipartTarget
from ._multipart_control import UploadExecution
from ._multipart_upload import BlobTransferResult, MultipartUploader
from .config import get_default_config
from .constants import UPLOAD_CACHE_ENABLED
from .errors import InvalidParameter

if TYPE_CHECKING:
    from ._legacy_api import LegacyClient


@dataclass(frozen=True)
class WeightIdentity:
    """Server-confirmed weight identity; ``reused`` means no part was sent."""

    sha256: str
    size: int
    reused: bool
    part_requests: int


def _whole_file_sha256(path: str | Path, size: int) -> str:
    # First pass: every action carries the whole-file identity, so it is fixed
    # locally before the first request.
    hasher = hashlib.sha256()
    read = 0
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
            read += len(chunk)
    if read != size:
        raise InvalidParameter("Weight file size changed while it was being read.")
    return hasher.hexdigest()


def preupload_aigc_weights(
    path: str | Path,
    *,
    sha256: str,
    size: int,
    client: LegacyClient,
    home: Path | None = None,
    execution: UploadExecution | None = None,
) -> WeightIdentity:
    """Register one LoRA weight file with the resumable multipart protocol.

    Returns only after the server reports ``completed`` with a matching
    identity; the caller may then run the existing model/tag creation with
    unchanged weight metadata. Any other outcome raises.
    """
    settings = execution.settings if execution is not None else MultipartSettings.load(client.endpoint)
    if settings.mode == "off":
        raise InvalidParameter("Multipart weight upload is disabled (MODELSCOPE_UPLOAD_MULTIPART_MODE=off).")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise InvalidParameter("sha256 must be a 64-digit hex digest of the whole weight file.")
    sha256 = sha256.lower()
    if type(size) is not int or size <= 0:
        raise InvalidParameter("size must be the positive byte length of the weight file.")
    if not isinstance(path, (str, Path)):
        raise InvalidParameter("Weight path must be a local file path.")
    try:
        info = os.stat(path)
    except OSError as error:
        raise InvalidParameter(f"Weight file is not accessible: {path}") from error
    if not stat.S_ISREG(info.st_mode):
        raise InvalidParameter("Weight path must be a regular file.")
    if info.st_size == 0:
        raise InvalidParameter("Weight file is empty.")
    if info.st_size != size:
        raise InvalidParameter("Weight file size does not match the declared size.")
    if _whole_file_sha256(path, size) != sha256:
        raise InvalidParameter("Weight file SHA256 does not match the declared digest.")
    state_dir: Path = home if home is not None else get_default_config().config_dir
    target = MultipartTarget.aigc_weights(client.endpoint, sha256, size)

    def upload(active: UploadExecution) -> BlobTransferResult:
        return MultipartUploader(
            active,
            home=state_dir,
            repo_id="",
            repo_type="aigc_weights",
            sha256=sha256,
            size=size,
            data=path,
            kind="aigc_weights",
        ).run(target.url, entry="status_tokenless")

    if execution is not None:
        result = upload(execution)
    else:
        with UploadExecution(settings, client, None, UPLOAD_CACHE_ENABLED) as created:
            result = upload(created)
    return WeightIdentity(sha256, size, result.reused, result.part_requests)
