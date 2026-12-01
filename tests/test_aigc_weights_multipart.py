"""Offline contract tests for the LoRA weight resumable upload (lora spec §11.2)."""

from __future__ import annotations

import hashlib
import io
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from modelscope_hub import InvalidParameter, constants
from modelscope_hub._aigc_weights import preupload_aigc_weights
from modelscope_hub._multipart_config import MultipartSettings, MultipartTarget, action_url
from modelscope_hub._multipart_control import UploadExecution
from modelscope_hub._multipart_protocol import MultipartError, MultipartFallbackError, MultipartFaultError
from modelscope_hub._multipart_upload import MultipartUploader
from tests.test_multipart_hash_recovery import PART, Mirror, fault, response
from tests.test_sha256_prefix import resumed_digest

WEIGHTS_URL = "https://example.test/api/v1/models/aigc/weights"
QUERY_KEYS = {"resumable_multipart", "sha256", "size", "action", "part_size", "part_number"}


def completed(request, sha, size, *, header="completed"):
    result = response(request, {"Sha256": sha, "Size": size})
    result.headers["X-Upload-Status"] = header
    return result


def gateway(request, status=502):
    result = requests.Response()
    result.status_code = status
    result.url = request.url
    result.request = request
    result._content = b"<html>bad gateway</html>"
    result._content_consumed = True
    result.raw = io.BytesIO(result._content)
    return result


class WeightsMirror(Mirror):
    """Same offline transport as the blob Mirror, answering only the weights URL."""

    def add(self, payload, *, uploaded=(), initialized=False, done=False, published=False):
        # The weights flow starts with a tokenless status; a fresh file has no session yet.
        sha = super().add(payload, uploaded=uploaded, initialized=initialized, done=done)
        self.states[sha]["published"] = published
        return sha

    def send(self, adapter, request, **kwargs):
        parsed = urlsplit(request.url)
        assert parsed.hostname == "example.test" and parsed.path == "/api/v1/models/aigc/weights"
        query = parse_qs(parsed.query)
        assert set(query) <= QUERY_KEYS and all(len(values) == 1 for values in query.values())
        assert query["resumable_multipart"] == ["true"]
        sha = query["sha256"][0]
        size = int(query["size"][0])
        state = self.states[sha]
        assert size == len(state["payload"])
        action = query.get("action", [""])[0]
        number = int(query["part_number"][0]) if "part_number" in query else None
        with self.lock:
            self.requests.append((action, number, request, kwargs))
            body = request.body
            payload = b"".join(iter(lambda: body.read(65536), b"")) if hasattr(body, "read") else body or b""
            assert request.method == "PUT"
            assert request.headers["User-Agent"].startswith("modelscope_hub/")
            assert request.headers["Cookie"] == "m_session_id=offline-test-identity"
            assert request.headers["Authorization"] == "Bearer offline-test-identity"
            assert int(request.headers["Content-Length"]) == len(payload)
            retry = adapter.max_retries
            assert all(
                getattr(retry, field) == 0 for field in ("total", "connect", "read", "status", "redirect", "other")
            )
            if action == "part":
                assert number is not None and "part_size" not in query
                p = state["part_size"]
                offset = (number - 1) * p
                assert payload == state["payload"][offset : offset + p]
                assert request.headers["Content-Type"] == "application/octet-stream"
                assert request.headers["X-Part-SHA256"] == hashlib.sha256(payload).hexdigest()
                assert resumed_digest(request.headers["X-Oss-Hash-Ctx"], state["payload"][offset:]) == bytes.fromhex(
                    sha
                )
                self.parts.append((sha, number, payload))
            elif action:
                assert payload == b"" and "X-Part-SHA256" not in request.headers
                assert "X-Oss-Hash-Ctx" not in request.headers and number is None
            if self.hook:
                override = self.hook(request, action, number, sha)
                if override is not None:
                    return override
            if action == "status":
                assert "part_size" not in query
                if state["done"]:
                    return completed(request, sha, size)
                if not state["initialized"]:
                    return fault(request, "UPLOAD_NOT_FOUND", action, status=404)
            elif action == "init":
                assert "X-Upload-Token" not in request.headers
                if state["published"]:
                    state["done"] = True
                    return completed(request, sha, size)
                state["initialized"] = True
                state["uploaded"].clear()
            elif action == "part":
                state["uploaded"].add(number)
            elif action == "complete":
                assert "X-Upload-Token" in request.headers
                if state["uploaded"] != set(range(1, self.plan(sha)["totalParts"] + 1)):
                    return fault(request, "PARTS_MISSING", action, status=409)
                state["done"] = True
                return completed(request, sha, size)
            else:
                raise AssertionError(f"Unexpected weights action: {action}")
            result = response(request, self.plan(sha))
            result.headers["X-Upload-Status"] = "upload_required"
            return result

    def preupload(self, sha, path, **kwargs):
        return preupload_aigc_weights(
            path,
            sha256=sha,
            size=len(self.states[sha]["payload"]),
            client=self.api.legacy,
            home=self.api._config.config_dir,
            **kwargs,
        )

    def uploader(self, sha):
        settings = MultipartSettings.load(self.api.legacy.endpoint)
        execution = UploadExecution(settings, self.api.legacy, 1, False)
        state = self.states[sha]
        return execution, MultipartUploader(
            execution,
            home=self.api._config.config_dir,
            repo_id="",
            repo_type="aigc_weights",
            sha256=sha,
            size=len(state["payload"]),
            data=state["payload"],
            kind="aigc_weights",
        )


@pytest.fixture
def weights(monkeypatch, tmp_path):
    value = WeightsMirror(monkeypatch, tmp_path)
    yield value
    if value.api._legacy is not None:
        value.api._legacy._session.close()
        value.api._legacy._read_session.close()


def actions(weights):
    return [action for action, _, _, _ in weights.requests]


def write(tmp_path, payload):
    path = tmp_path / "weights.bin"
    path.write_bytes(payload)
    return path


def test_request_shapes_match_the_contract(weights, tmp_path):
    data = b"w" * (2 * PART) + b"tail"
    sha = weights.add(data)
    identity = weights.preupload(sha, write(tmp_path, data))
    assert (identity.sha256, identity.size, identity.reused) == (sha, len(data), False)
    assert actions(weights) == ["status", "init", "part", "part", "part", "status", "complete"]
    for action, number, request, _ in weights.requests:
        query = parse_qs(urlsplit(request.url).query)
        assert query["sha256"] == [sha] and query["size"] == [str(len(data))] and query["action"] == [action]
        assert ("part_number" in query) == (action == "part")
        if action != "part":
            # requests normalizes an empty bytes body to None while keeping Content-Length: 0.
            assert request.body in (None, b"") and "X-Oss-Hash-Ctx" not in request.headers
    init, status = weights.requests[1][2], weights.requests[0][2]
    assert "X-Upload-Token" not in init.headers and "X-Upload-Token" not in status.headers
    assert "part_size" not in parse_qs(urlsplit(init.url).query)  # the server plan is requested
    target = MultipartTarget.aigc_weights("https://example.test/", sha, len(data))
    assert target.url == WEIGHTS_URL
    assert action_url(target, "status").endswith(
        f"?resumable_multipart=true&action=status&sha256={sha}&size={len(data)}"
    )
    assert [n for _, n, _ in weights.parts] == [1, 2, 3]


def test_published_weight_hits_completed_on_init_without_token_or_parts(weights, tmp_path):
    data = b"p" * (PART + 7)
    sha = weights.add(data, published=True)
    identity = weights.preupload(sha, write(tmp_path, data))
    assert identity.reused is True and identity.part_requests == 0
    assert actions(weights) == ["status", "init"]
    assert not weights.states[sha]["initialized"]


def test_only_upload_not_found_initializes(weights, tmp_path):
    data = b"n" * 512
    sha = weights.add(data)
    for name, status in (("AUTHENTICATION_REQUIRED", 401), ("UPSTREAM_FAILURE", 503), ("OBJECT_INTEGRITY", 422)):
        weights.requests.clear()

        def hook(request, action, number, oid, name=name, status=status):
            return fault(request, name, action, status=status) if action == "status" else None

        weights.hook = hook
        with pytest.raises(MultipartError):
            weights.preupload(sha, write(tmp_path, data))
        assert "init" not in actions(weights)
        assert not weights.parts


def test_status_completed_returns_immediately(weights, tmp_path):
    data = b"c" * 300
    sha = weights.add(data, done=True)
    assert weights.preupload(sha, write(tmp_path, data)).reused is True
    assert actions(weights) == ["status"]


def test_resume_with_only_part_three_sends_one_and_two(weights, tmp_path):
    data = b"r" * (2 * PART) + b"odd-tail!"
    sha = weights.add(data, uploaded={3}, initialized=True)
    identity = weights.preupload(sha, write(tmp_path, data))
    assert identity.part_requests == 2
    assert [(n, len(p)) for _, n, p in weights.parts] == [(1, PART), (2, PART)]
    first, second = [r for a, _, r, _ in weights.requests if a == "status"]
    assert "X-Upload-Token" not in first.headers and second.headers["X-Upload-Token"] == "opaque-token"
    assert actions(weights) == ["status", "part", "part", "status", "complete"]


def test_token_refresh_uses_tokenless_status_and_new_token(weights, tmp_path):
    data = b"t" * (PART + 1)
    sha = weights.add(data)
    flags = set()

    def hook(request, action, number, oid):
        if action == "status" and "X-Upload-Token" in request.headers and "fault" not in flags:
            flags.add("fault")
            weights.states[sha]["token"] = "refreshed-token"
            return fault(request, "TOKEN_REFRESH_REQUIRED", action, status=409)
        return None

    weights.hook = hook
    weights.preupload(sha, write(tmp_path, data))
    tokens = [(a, r.headers.get("X-Upload-Token")) for a, _, r, _ in weights.requests]
    refresh = [index for index, item in enumerate(tokens) if item == ("status", None)][-1]
    assert tokens[refresh + 1 :] == [("complete", "refreshed-token")]
    assert actions(weights).count("init") == 1


def test_server_part_size_overrides_the_requested_plan(weights, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "UPLOAD_MULTIPART_PART_SIZE", "128KiB")
    data = b"s" * (2 * PART + 100)
    sha = weights.add(data)
    weights.preupload(sha, write(tmp_path, data))
    init = next(r for a, _, r, _ in weights.requests if a == "init")
    assert parse_qs(urlsplit(init.url).query)["part_size"] == ["131072"]
    # The server kept its 100 KiB plan; every part follows it, including the short tail.
    assert [(n, len(p)) for _, n, p in weights.parts] == [(1, PART), (2, PART), (3, 100)]


@pytest.mark.parametrize("field", ["sha256", "size", "empty", "directory"])
def test_identity_mismatch_fails_before_any_request(weights, tmp_path, field):
    data = b"i" * 640
    sha = weights.add(data)
    path = write(tmp_path, data)
    arguments = {"sha256": sha, "size": len(data)}
    if field == "sha256":
        arguments["sha256"] = "0" * 64
    elif field == "size":
        arguments["size"] = len(data) + 1
    elif field == "empty":
        path = tmp_path / "empty.bin"
        path.write_bytes(b"")
        arguments["size"] = 0
    else:
        path = tmp_path
    with pytest.raises(InvalidParameter):
        preupload_aigc_weights(path, client=weights.api.legacy, home=tmp_path, **arguments)
    assert weights.requests == []


def test_reuploaded_part_is_not_counted_twice(weights):
    data = b"d" * (2 * PART + 5)
    sha = weights.add(data)
    seen = []

    def hook(request, action, number, oid):
        if action == "part" and not seen:
            seen.append(number)
            return fault(request, "PART_INTEGRITY", action, number)
        return None

    weights.hook = hook
    execution, uploader = weights.uploader(sha)
    with execution:
        result = uploader.run(WEIGHTS_URL, entry="status_tokenless")
    assert result.ready and not result.reused
    assert result.uploaded_bytes == len(data) and result.part_requests == 4
    assert sorted(n for _, n, _ in weights.parts) == [1, 1, 2, 3]


def test_part_timeout_recovers_through_status_without_reinit(weights, tmp_path):
    data = b"h" * (PART + 9)
    sha = weights.add(data)
    flags = set()

    def hook(request, action, number, oid):
        if action == "part" and number == 1 and "lost" not in flags:
            flags.add("lost")
            weights.states[sha]["uploaded"].add(1)
            raise requests.Timeout("response lost after the server accepted the part")
        return None

    weights.hook = hook
    assert weights.preupload(sha, write(tmp_path, data)).part_requests == 2
    assert actions(weights) == ["status", "init", "part", "status", "part", "status", "complete"]


def test_complete_timeout_settles_through_status_without_resend(weights, tmp_path):
    data = b"k" * 128
    sha = weights.add(data)
    flags = set()

    def hook(request, action, number, oid):
        if action == "complete" and "lost" not in flags:
            flags.add("lost")
            weights.states[sha]["done"] = True
            raise requests.Timeout("complete outcome unknown")
        return None

    weights.hook = hook
    assert weights.preupload(sha, write(tmp_path, data)).reused is False
    assert actions(weights) == ["status", "init", "part", "status", "complete", "status"]
    assert weights.sleeps == [15]


def test_complete_missing_parts_is_retried_after_repair(weights, tmp_path):
    data = b"m" * (PART + 3)
    sha = weights.add(data)
    flags = set()

    def hook(request, action, number, oid):
        if action == "complete" and "missing" not in flags:
            flags.add("missing")
            detail = {"errorCode": "PARTS_MISSING", "recoveryAction": "upload_missing_parts", "action": action}
            return response(request, detail, status=409, code=10030001004, success=False)
        return None

    weights.hook = hook
    weights.preupload(sha, write(tmp_path, data))
    assert actions(weights) == ["status", "init", "part", "part", "status", "complete", "status", "complete"]
    assert [n for _, n, _ in weights.parts] == [1, 2]
    assert weights.states[sha]["done"]


def test_rate_limit_honours_retry_after(weights, tmp_path):
    data = b"q" * 700
    sha = weights.add(data)
    flags = set()

    def hook(request, action, number, oid):
        if action == "part" and "busy" not in flags:
            flags.add("busy")
            result = fault(request, "CAPACITY_LIMIT", action, status=429)
            result.headers["Retry-After"] = "5"
            return result
        return None

    weights.hook = hook
    weights.preupload(sha, write(tmp_path, data))
    assert 5 in weights.sleeps and weights.states[sha]["done"]


@pytest.mark.parametrize(
    "name, status, code", [("AUTHENTICATION_REQUIRED", 401, "E3001"), ("FEATURE_UNAVAILABLE", 503, "E3023")]
)
def test_terminal_faults_never_initialize(weights, tmp_path, name, status, code):
    data = b"e" * 64
    sha = weights.add(data)
    weights.hook = lambda request, action, number, oid: (
        fault(request, name, action, status=status) if action == "status" else None
    )
    with pytest.raises(MultipartFaultError) as info:
        weights.preupload(sha, write(tmp_path, data))
    assert info.value.name == name and info.value.error_code == code
    assert actions(weights) == ["status"]


def test_non_json_gateway_response_is_bounded(weights, tmp_path):
    data = b"g" * 64
    sha = weights.add(data)
    weights.hook = lambda request, action, number, oid: gateway(request) if action == "status" else None
    with pytest.raises(MultipartError, match="exhausted"):
        weights.preupload(sha, write(tmp_path, data))
    assert actions(weights) == ["status"] * 3


def test_completed_identity_mismatch_is_not_success(weights, tmp_path):
    data = b"x" * 100
    sha = weights.add(data)
    weights.hook = lambda request, action, number, oid: (
        completed(request, sha, len(data) + 1) if action == "status" else None
    )
    with pytest.raises(MultipartFaultError) as info:
        weights.preupload(sha, write(tmp_path, data))
    assert info.value.name == "OBJECT_INTEGRITY" and info.value.error_code == "E2020"
    assert not weights.states[sha]["done"] and actions(weights) == ["status"]


def test_feature_unavailable_falls_back_only_in_auto_mode(weights, tmp_path, monkeypatch):
    data = b"f" * 64
    sha = weights.add(data)
    weights.hook = lambda request, action, number, oid: (
        fault(request, "FEATURE_UNAVAILABLE", action, status=503) if action == "status" else None
    )
    monkeypatch.setattr(constants, "UPLOAD_MULTIPART_MODE", "auto")
    with pytest.raises(MultipartFallbackError):
        weights.preupload(sha, write(tmp_path, data))
    monkeypatch.setattr(constants, "UPLOAD_MULTIPART_MODE", "required")
    with pytest.raises(MultipartError) as info:
        weights.preupload(sha, write(tmp_path, data))
    assert not isinstance(info.value, MultipartFallbackError)


def test_weight_target_validation_is_strict(weights):
    settings = MultipartSettings.load(weights.api.legacy.endpoint)
    sha = "a" * 64
    assert settings.validate_target(MultipartTarget.aigc_weights("https://example.test", sha, 10)) == WEIGHTS_URL
    for url in (
        "https://other.test/api/v1/models/aigc/weights",
        f"{WEIGHTS_URL}?sha256={sha}",
        "https://example.test/api/v1/models/aigc/upload",
        WEIGHTS_URL + "#frag",
    ):
        with pytest.raises(InvalidParameter):
            settings.validate_target(MultipartTarget("aigc_weights", url, "", "aigc_weights", sha, 10))
    with pytest.raises(InvalidParameter):
        settings.validate_target(MultipartTarget("aigc_weights", WEIGHTS_URL, "", "aigc_weights", "A" * 64, 10))
