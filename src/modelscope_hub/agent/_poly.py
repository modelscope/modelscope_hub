# Copyright (c) Alibaba, Inc. and its affiliates.
"""Poly-first install engine for ``ms agent install``.

When a locally installed ``polyweaver`` (the PolyWeaver Python core) can handle
the agent's framework, ``ms agent install`` runs it instead of fetching and
executing a remote plugin. The plugin path is kept intact as the fallback while
the engine matures; deleting it is a later, separate change.

Three answers, deliberately distinct
------------------------------------
:func:`try_poly_install` returns ``None`` to mean "not handled here, use the
plugin" -- polyweaver absent, framework unknown or unsupported, or (in ``auto``
mode) an unexpected crash before any verdict. It returns an ``InstallOutcome``
when polyweaver *did* run to a verdict: success, or a reported failure. A
reported failure (non-zero exit) is final and never falls back: polyweaver may
already have written files, and letting the plugin retry on top could
double-apply an install.

Engine selection
----------------
``MODELSCOPE_AGENT_ENGINE`` picks the behaviour: ``auto`` (default) tries
polyweaver first and falls back to the plugin; ``poly`` requires polyweaver and
turns every "not handled" into a failure instead of a fallback; ``plugin``
skips polyweaver entirely (the pre-poly behaviour). An explicit ``--plugin-repo``
or ``MODELSCOPE_AGENT_PLUGIN_REPO`` also skips polyweaver: naming a plugin is a
decision to run *that* plugin, not a suggestion.

Import discipline
-----------------
polyweaver is imported lazily through :func:`importlib.import_module`, never at
module import time: it is an optional companion, and its own hub bridge imports
``modelscope_hub`` back, so a top-level import here would be circular. Nothing
in this module requires polyweaver to be installed for the hub to work.
"""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace

from .. import constants
from ..config import HubConfig
from ._api import AgentApi
from ._plugin import InstallOutcome

logger = logging.getLogger("modelscope_hub.agent")

#: Operation name carried by a poly-handled :class:`InstallOutcome`. Distinct
#: from the plugin entry names so the CLI can say which engine ran.
POLY_OPERATION = "poly_download"

_COMMANDS_MODULE = "polyweaver.agenthub._commands"
_ENGINES = ("auto", "poly", "plugin")


def _selected_engine() -> str:
    raw = (os.environ.get(constants.ENV_AGENT_ENGINE) or "").strip().casefold()
    if not raw:
        return constants.DEFAULT_AGENT_ENGINE
    if raw not in _ENGINES:
        logger.warning("Unknown %s=%r; using 'auto'.", constants.ENV_AGENT_ENGINE, raw)
        return constants.DEFAULT_AGENT_ENGINE
    return raw


def _not_handled(engine: str, reason: str) -> InstallOutcome | None:
    """Map a "poly cannot do this" reason to the engine's contract."""
    if engine == "poly":
        return InstallOutcome(ok=False, error=reason, operation=POLY_OPERATION, exit_code=1)
    logger.debug("polyweaver not used: %s", reason)
    return None


def _infer_framework(repo: str, config: HubConfig) -> str | None:
    """Read the repo's framework metadata, tolerating both JSON spellings.

    Best effort: the metadata endpoint rejects anonymous callers, so an
    anonymous install of a public repo simply has no framework to infer and
    falls through to the plugin (or the user passes ``--framework``).
    """
    owner, name = repo.split("/", 1)
    try:
        info = AgentApi(endpoint=config.endpoint, token=config.token).repo_info(owner, name)
    except Exception as exc:
        logger.debug("polyweaver framework inference failed for %s: %s", repo, exc)
        return None
    if not isinstance(info, dict):
        return None
    framework = info.get("Framework") or info.get("framework")
    return str(framework) if framework else None


def try_poly_install(
    repo: str,
    *,
    name: str | None = None,
    framework: str | None = None,
    local_dir: str | None = None,
    dry_run: bool = False,
    endpoint: str | None = None,
    token: str | None = None,
) -> InstallOutcome | None:
    """Try to install *repo* with the local polyweaver engine.

    ``None`` means the caller should continue with the plugin path; an
    :class:`InstallOutcome` is a final verdict (see the module docstring).

    ``local_dir`` maps to polyweaver's workspace-root override: omitted, the
    agent lands in the framework's own default workspace -- this is an install,
    not a fetch-only staging transport. ``yes`` / ``force`` / ``quiet`` are
    deliberately not forwarded: polyweaver's download has its own safety
    semantics (backup before overwrite, merge instead of clobber) and no
    matching switches.
    """
    engine = _selected_engine()
    if engine == "plugin":
        return None

    try:
        commands = importlib.import_module(_COMMANDS_MODULE)
    except ImportError:
        return _not_handled(engine, "polyweaver is not installed; install it or use the agent plugin.")

    config = HubConfig(endpoint=endpoint, token=token)

    # ``framework`` is the install *target* (the plugin path's --framework
    # semantics). polyweaver's download takes the repo's own framework as the
    # source and runs the IR conversion only when ``target`` differs, so the
    # source is inferred even when a target is given: an override must convert
    # assets, not merely filter them through the target's layout. When the
    # metadata is unreachable (e.g. anonymous install of a public repo), the
    # given framework doubles as the source and no conversion is attempted.
    repo_framework = _infer_framework(repo, config)
    target = framework or repo_framework
    if not target:
        return _not_handled(
            engine,
            f"cannot determine the framework of {repo}; pass --framework or use the agent plugin.",
        )
    source = repo_framework or target

    try:
        reason = commands.check_framework(target, direction="write")
        if reason:
            return _not_handled(engine, str(reason))
        rc = commands.cmd_download(
            source,
            repo,
            name=name,
            target=target if target != source else None,
            local_dir=local_dir,
            dry_run=dry_run,
            endpoint=config.endpoint,
            token=config.token,
        )
    except Exception as exc:
        if engine == "poly":
            return InstallOutcome(
                ok=False,
                error=f"polyweaver install failed: {exc.__class__.__name__}: {exc}",
                operation=POLY_OPERATION,
                exit_code=1,
            )
        logger.warning("polyweaver install raised %s; falling back to the agent plugin.", exc)
        return None

    rc = int(rc or 0)
    if rc != 0:
        # polyweaver ran to a verdict and may already have written files; a
        # plugin retry on top could double-apply, so this failure is final.
        return InstallOutcome(
            ok=False,
            error=f"polyweaver download reported failure (exit {rc}); see its output above.",
            operation=POLY_OPERATION,
            exit_code=rc,
        )

    root = str(Path(local_dir).expanduser()) if local_dir else None
    return InstallOutcome(ok=True, operation=POLY_OPERATION, result=SimpleNamespace(ok=True, root=root))
