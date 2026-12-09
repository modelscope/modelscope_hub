# Copyright (c) Alibaba, Inc. and its affiliates.
"""Poly-first dispatch in ``install_agent`` (``modelscope_hub.agent._poly``).

Mock-only: polyweaver is faked through ``sys.modules`` so the suite never needs
it installed, and the plugin path is a sentinel that records it was reached.
The three answers under test are the engine's contract: ``None`` (fall back to
the plugin), a success outcome, and a final failure outcome that must NOT fall
back. The plugin's own behaviour is covered by ``tests/test_agent_plugin.py``.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from modelscope_hub import constants
from modelscope_hub.agent import _plugin, _poly
from modelscope_hub.errors import NotSupportedError

REPO = "owner/my-agent"
COMMANDS = "polyweaver.agenthub._commands"


class _CallLog(list):
    """A call log carrying the fake's knobs (a plain list has no __dict__)."""

    state: Any = None


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(constants.ENV_AGENT_ENGINE, raising=False)
    monkeypatch.delenv(constants.ENV_AGENT_PLUGIN_REPO, raising=False)


@pytest.fixture
def fake_poly(monkeypatch):
    """Inject a fake ``polyweaver.agenthub._commands``; return its call log.

    ``state`` knobs on the returned list object: ``rc`` (exit code),
    ``exc`` (exception to raise from cmd_download), ``check_error``
    (check_framework refusal message).
    """
    calls: list[dict[str, Any]] = _CallLog()
    state = SimpleNamespace(rc=0, exc=None, check_error=None)
    calls.state = state  # type: ignore[attr-defined]

    module = ModuleType(COMMANDS)

    def check_framework(framework, label="framework", direction=None):
        return state.check_error

    def cmd_download(framework, repo, name=None, target=None, local_dir=None, dry_run=False, **kwargs):
        calls.append(
            {
                "framework": framework,
                "repo": repo,
                "name": name,
                "target": target,
                "local_dir": local_dir,
                "dry_run": dry_run,
                **kwargs,
            }
        )
        if state.exc is not None:
            raise state.exc
        return state.rc

    module.check_framework = check_framework  # type: ignore[attr-defined]
    module.cmd_download = cmd_download  # type: ignore[attr-defined]
    for name in ("polyweaver", "polyweaver.agenthub", COMMANDS):
        monkeypatch.setitem(sys.modules, name, module if name == COMMANDS else ModuleType(name))
    # Source-framework inference is always attempted; default it to "no
    # metadata" so no test touches the network unless it opts in explicitly.
    monkeypatch.setattr(_poly, "AgentApi", lambda **kwargs: SimpleNamespace(repo_info=lambda *a: None))
    return calls


@pytest.fixture
def no_poly(monkeypatch):
    """Make the poly import fail whether or not a real polyweaver is installed."""
    for name in ("polyweaver", "polyweaver.agenthub", COMMANDS):
        monkeypatch.setitem(sys.modules, name, None)


@pytest.fixture
def plugin_sentinel(monkeypatch):
    """Record that the plugin path was reached, then stop before any network."""
    reached: list[str] = []

    def fake_fetch(repo_id, **kwargs):
        reached.append(repo_id)
        raise NotSupportedError("plugin path reached")

    monkeypatch.setattr(_plugin, "fetch_plugin", fake_fetch)
    return reached


def _state(calls):
    return calls.state  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# poly handles it: success is final, no plugin fetch
# ---------------------------------------------------------------------------
def test_poly_success_skips_plugin(fake_poly, plugin_sentinel, tmp_path):
    outcome = _plugin.install_agent(REPO, framework="qwenpaw", local_dir=str(tmp_path))
    assert outcome.ok, outcome.error
    assert outcome.operation == "poly_download"
    assert outcome.plugin is None
    assert outcome.result.ok is True
    assert outcome.result.root == str(tmp_path)
    assert plugin_sentinel == []

    call = fake_poly[0]
    assert call["framework"] == "qwenpaw"
    assert call["repo"] == REPO
    assert call["local_dir"] == str(tmp_path)
    assert call["dry_run"] is False
    assert call["endpoint"]  # HubConfig always resolves one


def test_poly_forwards_name_dry_run_and_credentials(fake_poly, plugin_sentinel):
    outcome = _plugin.install_agent(
        REPO,
        name="sub",
        framework="ms-agent",
        dry_run=True,
        endpoint="https://pre.modelscope.cn",
        token="tok",
    )
    assert outcome.ok, outcome.error
    call = fake_poly[0]
    assert call["name"] == "sub"
    assert call["dry_run"] is True
    assert call["endpoint"] == "https://pre.modelscope.cn"
    assert call["token"] == "tok"
    assert plugin_sentinel == []


def test_unknown_engine_value_behaves_as_auto(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_ENGINE, "bogus")
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert outcome.ok, outcome.error
    assert fake_poly  # poly still tried


# ---------------------------------------------------------------------------
# None: fall back to the plugin, unchanged
# ---------------------------------------------------------------------------
def test_poly_absent_falls_back(no_poly, plugin_sentinel):
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="qwenpaw")
    assert plugin_sentinel == [constants.DEFAULT_AGENT_PLUGIN_REPO]


def test_poly_exception_falls_back_in_auto(fake_poly, plugin_sentinel):
    _state(fake_poly).exc = RuntimeError("boom")
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="qwenpaw")
    assert plugin_sentinel == [constants.DEFAULT_AGENT_PLUGIN_REPO]


def test_unsupported_framework_falls_back(fake_poly, plugin_sentinel):
    _state(fake_poly).check_error = "framework 'workbuddy' is read-only"
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="workbuddy")
    assert fake_poly == []  # refused before cmd_download ran
    assert plugin_sentinel


def test_no_framework_and_no_metadata_falls_back(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setattr(_poly, "AgentApi", lambda **kwargs: SimpleNamespace(repo_info=lambda *a: None))
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO)
    assert fake_poly == []
    assert plugin_sentinel


# ---------------------------------------------------------------------------
# final failure: poly ran to a verdict, never fall back
# ---------------------------------------------------------------------------
def test_nonzero_exit_is_final_even_in_auto(fake_poly, plugin_sentinel):
    _state(fake_poly).rc = 5
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert not outcome.ok
    assert outcome.exit_code == 5
    assert outcome.operation == "poly_download"
    assert plugin_sentinel == []


def test_forced_poly_exception_fails_without_fallback(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_ENGINE, "poly")
    _state(fake_poly).exc = RuntimeError("boom")
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert not outcome.ok
    assert outcome.exit_code == 1
    assert "boom" in outcome.error
    assert plugin_sentinel == []


def test_forced_poly_absent_fails(no_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_ENGINE, "poly")
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert not outcome.ok
    assert "polyweaver is not installed" in outcome.error
    assert plugin_sentinel == []


def test_forced_poly_unsupported_framework_fails(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_ENGINE, "poly")
    _state(fake_poly).check_error = "framework 'workbuddy' is read-only"
    outcome = _plugin.install_agent(REPO, framework="workbuddy")
    assert not outcome.ok
    assert "read-only" in outcome.error
    assert plugin_sentinel == []


# ---------------------------------------------------------------------------
# pinned plugin / engine=plugin: poly is skipped entirely
# ---------------------------------------------------------------------------
def test_explicit_plugin_repo_skips_poly(fake_poly, plugin_sentinel):
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="qwenpaw", plugin_repo=constants.DEFAULT_AGENT_PLUGIN_REPO)
    assert fake_poly == []
    assert plugin_sentinel == [constants.DEFAULT_AGENT_PLUGIN_REPO]


def test_env_plugin_repo_skips_poly(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_PLUGIN_REPO, "modelscope/custom-plugin")
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="qwenpaw")
    assert fake_poly == []
    assert plugin_sentinel == ["modelscope/custom-plugin"]


def test_engine_plugin_skips_poly(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setenv(constants.ENV_AGENT_ENGINE, "plugin")
    with pytest.raises(NotSupportedError, match="plugin path reached"):
        _plugin.install_agent(REPO, framework="qwenpaw")
    assert fake_poly == []
    assert plugin_sentinel


# ---------------------------------------------------------------------------
# framework inference from repo metadata
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["Framework", "framework"])
def test_framework_inferred_from_repo_info(fake_poly, plugin_sentinel, monkeypatch, key):
    seen: list[tuple[str, str]] = []

    def repo_info(owner, name):
        seen.append((owner, name))
        return {key: "ms-agent"}

    monkeypatch.setattr(_poly, "AgentApi", lambda **kwargs: SimpleNamespace(repo_info=repo_info))
    outcome = _plugin.install_agent(REPO)
    assert outcome.ok, outcome.error
    assert seen == [("owner", "my-agent")]
    assert fake_poly[0]["framework"] == "ms-agent"
    assert fake_poly[0]["target"] is None  # same framework: no conversion


def test_explicit_framework_converts_from_repo_framework(fake_poly, plugin_sentinel, monkeypatch):
    """--framework is the install target: the repo's own framework stays the
    source and polyweaver is asked to convert, not to filter through the target
    layout."""
    monkeypatch.setattr(
        _poly, "AgentApi", lambda **kwargs: SimpleNamespace(repo_info=lambda *a: {"Framework": "ms-agent"})
    )
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert outcome.ok, outcome.error
    call = fake_poly[0]
    assert call["framework"] == "ms-agent"  # source = repo's declaration
    assert call["target"] == "qwenpaw"  # target = user's override


def test_explicit_framework_matching_metadata_skips_conversion(fake_poly, plugin_sentinel, monkeypatch):
    monkeypatch.setattr(
        _poly, "AgentApi", lambda **kwargs: SimpleNamespace(repo_info=lambda *a: {"Framework": "qwenpaw"})
    )
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert outcome.ok, outcome.error
    assert fake_poly[0]["framework"] == "qwenpaw"
    assert fake_poly[0]["target"] is None


def test_explicit_framework_without_metadata_installs_as_is(fake_poly, plugin_sentinel):
    """Metadata unreachable (default fixture): the given framework doubles as
    the source; placement without conversion, the pre-fix behaviour."""
    outcome = _plugin.install_agent(REPO, framework="qwenpaw")
    assert outcome.ok, outcome.error
    assert fake_poly[0]["framework"] == "qwenpaw"
    assert fake_poly[0]["target"] is None
