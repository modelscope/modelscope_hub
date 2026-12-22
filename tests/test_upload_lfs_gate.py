from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import modelscope_hub._upload as upload_module
from modelscope_hub import HubApi
from modelscope_hub._upload import UploadManager
from modelscope_hub.errors import InvalidParameter, NetworkError


def _make_manager() -> tuple[UploadManager, MagicMock]:
    client = MagicMock()
    client.endpoint = "https://example.test"
    client.token = "offline-test-identity"
    client.create_commit.return_value = {"ok": True}

    def validate_blobs(*, repo_id: str, repo_type: str, objects: list[dict]) -> dict[str, str]:
        return {obj["oid"]: f"https://upload/{obj['oid']}" for obj in objects}

    def upload_blob(*, upload_url: str, data, size: int) -> None:
        while data.read(1024 * 1024):
            pass

    client.validate_blobs.side_effect = validate_blobs
    client.upload_blob.side_effect = upload_blob
    return UploadManager(client, MagicMock()), client


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_delete_files_commits_atomic_delete_actions(repo_type: str) -> None:
    manager, client = _make_manager()

    result = manager.delete_files(
        repo_id="owner/repo",
        repo_type=repo_type,
        file_paths=["old.bin", "nested/deprecated.json", "old.bin"],
        commit_message="Remove obsolete files",
        revision="main",
    )

    client.create_commit.assert_called_once_with(
        repo_id="owner/repo",
        repo_type=repo_type,
        operations=[
            {
                "action": "delete",
                "path": "old.bin",
                "type": "normal",
                "size": 0,
                "sha256": "",
                "content": "",
                "encoding": "",
            },
            {
                "action": "delete",
                "path": "nested/deprecated.json",
                "type": "normal",
                "size": 0,
                "sha256": "",
                "content": "",
                "encoding": "",
            },
        ],
        commit_message="Remove obsolete files",
        revision="main",
    )
    assert result == {
        "deleted_files": ["old.bin", "nested/deprecated.json"],
        "failed_files": [],
        "total_files": 2,
    }


def test_delete_files_rejects_empty_paths() -> None:
    manager, client = _make_manager()

    with pytest.raises(InvalidParameter, match="at least one"):
        manager.delete_files(repo_id="owner/repo", repo_type="model", file_paths=["", ""])

    client.create_commit.assert_not_called()


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
@pytest.mark.parametrize("file_paths", [["", "old.bin"], "old.bin"])
def test_hub_api_delete_files_delegates_to_upload_manager(repo_type: str, file_paths: list[str] | str) -> None:
    api = HubApi(token="test-token")
    api._uploader = MagicMock()
    api._uploader.delete_files.return_value = {"deleted_files": ["old.bin"]}

    result = api.delete_files(
        "owner/repo",
        repo_type,
        file_paths,
        commit_message="Remove obsolete files",
        revision="main",
    )

    api._uploader.delete_files.assert_called_once_with(
        repo_id="owner/repo",
        repo_type=repo_type,
        file_paths=["old.bin"],
        commit_message="Remove obsolete files",
        revision="main",
    )
    assert result == {"deleted_files": ["old.bin"]}


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_hub_api_delete_patterns_resolve_remote_paths(repo_type: str) -> None:
    api = HubApi(token="test-token")
    api._uploader = MagicMock()
    api._uploader.delete_files.return_value = {
        "deleted_files": ["config.json", "nested/metadata.json"],
        "failed_files": [],
        "total_files": 2,
    }
    api.list_repo_files = MagicMock(
        return_value=[
            SimpleNamespace(path="config.json", type="blob"),
            SimpleNamespace(path="nested/metadata.json", type="blob"),
            SimpleNamespace(path="weights.bin", type="blob"),
            SimpleNamespace(path="nested", type="tree"),
        ]
    )

    result = api.delete_files(
        "owner/repo",
        repo_type,
        delete_patterns="*.json",
        commit_message="Remove JSON files",
        revision="main",
    )

    api.list_repo_files.assert_called_once_with("owner/repo", repo_type, revision="main", recursive=True)
    api._uploader.delete_files.assert_called_once_with(
        repo_id="owner/repo",
        repo_type=repo_type,
        file_paths=["config.json", "nested/metadata.json"],
        commit_message="Remove JSON files",
        revision="main",
    )
    assert result["total_files"] == 2


def test_hub_api_delete_patterns_with_no_match_is_noop() -> None:
    api = HubApi(token="test-token")
    api._uploader = MagicMock()
    api.list_repo_files = MagicMock(return_value=[SimpleNamespace(path="weights.bin", type="blob")])

    result = api.delete_files("owner/repo", "model", delete_patterns="*.json")

    api._uploader.delete_files.assert_not_called()
    assert result == {
        "deleted_files": [],
        "failed_files": [],
        "total_files": 0,
    }


def test_upload_file_normal_commits_inline_without_blob_api() -> None:
    manager, client = _make_manager()

    manager.upload_file(
        repo_id="owner/repo",
        repo_type="model",
        path_or_fileobj=b"hello",
        path_in_repo="README.md",
        disable_tqdm=True,
    )

    client.validate_blobs.assert_not_called()
    client.upload_blob.assert_not_called()
    operation = client.create_commit.call_args.kwargs["operations"][0]
    assert operation["type"] == "normal"
    assert operation["sha256"] == ""
    assert base64.b64decode(operation["content"]) == b"hello"


def test_upload_file_lfs_uses_blob_api_then_commits_pointer() -> None:
    manager, client = _make_manager()

    manager.upload_file(
        repo_id="owner/repo",
        repo_type="model",
        path_or_fileobj=b"weights",
        path_in_repo="model.bin",
        disable_tqdm=True,
    )

    client.validate_blobs.assert_called_once()
    client.upload_blob.assert_called_once()
    operation = client.create_commit.call_args.kwargs["operations"][0]
    assert operation["type"] == "lfs"
    assert operation["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert operation["content"] == ""


def test_upload_folder_mixed_files_only_uploads_lfs_blob(tmp_path: Path) -> None:
    manager, client = _make_manager()
    (tmp_path / "README.md").write_bytes(b"hello")
    (tmp_path / "model.bin").write_bytes(b"weights")

    manager.upload_folder(
        repo_id="owner/repo",
        repo_type="model",
        folder_path=tmp_path,
        max_workers=1,
        use_cache=False,
        disable_tqdm=True,
    )

    client.validate_blobs.assert_called_once()
    client.upload_blob.assert_called_once()
    operations = client.create_commit.call_args.kwargs["operations"]
    assert {op["path"]: op["type"] for op in operations} == {
        "README.md": "normal",
        "model.bin": "lfs",
    }


def test_upload_folder_retries_blob_with_configured_max_attempts(tmp_path: Path, monkeypatch) -> None:
    manager, client = _make_manager()
    (tmp_path / "model.bin").write_bytes(b"weights")
    attempts = 0

    def upload_blob(*, upload_url: str, data, size: int) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise NetworkError("temporary upload failure")
        while data.read(1024 * 1024):
            pass

    client.upload_blob.side_effect = upload_blob
    monkeypatch.setattr(upload_module, "UPLOAD_BLOB_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(upload_module, "UPLOAD_BLOB_RETRY_BACKOFF_BASE_SECONDS", 1)
    monkeypatch.setattr(upload_module.time, "sleep", lambda _seconds: None)

    manager.upload_folder(
        repo_id="owner/repo",
        repo_type="model",
        folder_path=tmp_path,
        max_workers=1,
        use_cache=False,
        disable_tqdm=True,
    )

    assert client.upload_blob.call_count == 3


def test_upload_folder_uses_configured_cache_default(tmp_path: Path, monkeypatch) -> None:
    manager, _ = _make_manager()
    (tmp_path / "README.md").write_bytes(b"hello")
    monkeypatch.setattr(upload_module, "UPLOAD_CACHE_ENABLED", False)

    manager.upload_folder(
        repo_id="owner/repo",
        repo_type="model",
        folder_path=tmp_path,
        max_workers=1,
        disable_tqdm=True,
    )

    assert not (tmp_path / ".ms_upload_cache").exists()


def test_upload_folder_cached_normal_hash_skips_batch_blob_validation(tmp_path: Path) -> None:
    manager, client = _make_manager()
    file_path = tmp_path / "README.md"
    content = b"hello"
    file_path.write_bytes(content)
    st = file_path.stat()
    cache_key = f"README.md|{st.st_mtime}|{st.st_size}"
    cache_path = tmp_path / ".ms_upload_cache"
    cache_path.write_text(
        json.dumps(
            {
                "version": 3,
                "repo_id": "owner/repo",
                "files": {
                    cache_key: {
                        "hash": hashlib.sha256(content).hexdigest(),
                        "size": st.st_size,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    manager.upload_folder(
        repo_id="owner/repo",
        repo_type="model",
        folder_path=tmp_path,
        max_workers=1,
        use_cache=True,
        disable_tqdm=True,
    )

    client.validate_blobs.assert_not_called()
    client.upload_blob.assert_not_called()
    operation = client.create_commit.call_args.kwargs["operations"][0]
    assert operation["type"] == "normal"
