<p align="center">
    <br>
    <img src="https://modelscope.oss-cn-beijing.aliyuncs.com/modelscope.gif" width="400"/>
    <br>
<p>

<div align="center">

The official Python SDK & CLI for [ModelScope Hub](https://modelscope.cn) — download, upload, and manage AI assets from one unified interface.

[![PyPI](https://img.shields.io/pypi/v/modelscope-hub)](https://pypi.org/project/modelscope-hub/)
[![Python](https://img.shields.io/pypi/pyversions/modelscope-hub)](https://pypi.org/project/modelscope-hub/)
[![license](https://img.shields.io/github/license/modelscope/modelscope_hub.svg)](https://github.com/modelscope/modelscope_hub/blob/main/LICENSE)
[![open issues](https://isitmaintained.com/badge/open/modelscope/modelscope_hub.svg)](https://github.com/modelscope/modelscope_hub/issues)
[![GitHub pull-requests](https://img.shields.io/github/issues-pr/modelscope/modelscope_hub.svg)](https://github.com/modelscope/modelscope_hub/pulls)
[![GitHub latest commit](https://badgen.net/github/last-commit/modelscope/modelscope_hub)](https://github.com/modelscope/modelscope_hub/commits/main)

[modelscope.cn](https://modelscope.cn) | [modelscope.ai](https://modelscope.ai)

</div>

## Why modelscope-hub?

`modelscope-hub` connects your code to the [ModelScope](https://modelscope.cn) ecosystem — models, datasets, Studio spaces, skills, and MCP servers — through a single `HubApi` class or the `ms-hub` CLI.

- **Unified repo interface** — one set of methods for models, datasets, studios, skills, and MCP servers
- **OpenAPI-first** — built on the ModelScope OpenAPI surface with transparent legacy fallback
- **Production-grade downloads** — HTTP Range resume, parallel range download for large files, per-file retry with backoff, SHA256 integrity checks, file lock for multiprocess safety, offline mode, progress callbacks, and intra-cloud acceleration
- **Full lifecycle CLI** — download, upload, deploy, manage secrets, inspect cache — all from the terminal
- **Deep ecosystem integration** — seamless access to 100K+ models and datasets on ModelScope Hub; works with the `modelscope` training framework, Studio deployment platform, and MCP server infrastructure

---

## News

**v0.7.2** (2026-11-24)
- **Fix**: download counting — a snapshot download (`download_repo`, `snapshot_download`, `ms-hub download`, report mode) sends one `snapshot-identifier` per task, shared by every file, retry, resumed transfer and range part, instead of a new one per file; a resumed report-mode task keeps its identifier. Standalone file downloads (`download_file`, `model_file_download`, `dataset_file_download`, CLI file arguments) no longer send one, so the Hub counts them per file. Cached dataset meta files no longer trigger a download request

**v0.7.1** (2026-11-10)
- **Fix**: the intra-cloud region probe is bounded per hop by `MODELSCOPE_DOWNLOAD_REGION_PROBE_TIMEOUT_SECONDS` (default `1`), so a slow probe falls back to the default route instead of stalling the download

**v0.7.0** (2026-11-09)
- **Feature**: `modelscope_hub.kernels` loads optimized kernels from ModelScope (`kernels` extra); `modelscope_hub.compat.hf_hub_patcher` redirects `huggingface_hub` calls to ModelScope (`hf` extra); uploads route through the commit API instead of a git clone + push
- **Enhance**: offline cache compatibility — `resolve_cached_snapshot` and `local_files_only` resolve standard and legacy cache layouts without network access or writes, legacy model-root links keep pre-snapshot paths valid, `ms-hub cache clear` validates scope and supports `--dry-run`, and `MODELSCOPE_CACHE` takes precedence over the `MS_CACHE_HOME` alias

<details>
<summary>v0.6.1 and older</summary>

**v0.6.1** (2026-10-30)
- **Feature**: `ms-hub download --total-timeout` (and `HubApi(download_total_timeout=...)`) sets a per-file time budget that overrides the environment variable; `0` means no limit
- **Behaviour**: a transfer that keeps making progress is no longer capped by default — `MODELSCOPE_DOWNLOAD_TOTAL_TIMEOUT` now defaults to `0` (was `3600`), while idle timeouts, the low-speed watchdog and bounded retries still apply; set a positive value to restore a cap
- **Fix**: a stop caused by an expired budget keeps its partial data and is reported as pending, so a plain re-run resumes it instead of requiring `--retry-failed`; trickling response headers stay bounded by the idle timeout when no overall budget is set
- **Quality**: budget and cancellation messages are English and name both the budget and the variable that relaxes it

**v0.6.0** (2026-10-29)
- **Feature**: model and dataset writes moved to OpenAPI — repository creation, category set/update, detail reads, model option lists and repository settings; `get_model`/`get_dataset` keep the historical `Visibility` enum, while `gated_mode=True/False` is the separate application switch
- **Breaking**: `approval_mode`, the `gated` request parameter and `--approval-mode` are removed; passing them through `**kwargs` raises `TypeError` before any request
- **Enhance**: creation keeps the v0.5.1 legacy request format when `gated_mode` is explicit, and category/zone and set-only fields are validated before sending

**v0.5.1** (2026-10-26)
- **Feature**: `HubApi.download_repo_report` and `ms-hub download --continue-on-error` continue past isolated file failures and return a `COMPLETE`/`PARTIAL` report; `--retry-failed` reruns them and exit code `3` means partial. `download_repo` and `snapshot_download` stay strict
- **Enhance**: recovery hints live in one hidden JSON per task (no embedded database), state is advisory and re-validated against actual size/hash, failed pages are isolated, and listings stream with bounded queues

**v0.5.0** (2026-10-24)
- **Feature**: downloads verify size and SHA-256 before replacing files, with safe resume, bounded retries, idle and total timeouts, low-speed detection, cancellation and per-file locks; an incomplete snapshot raises `FileDownloadError` (CLI exit code `1`) and keeps completed files
- **Enhance**: every request sends the same `modelscope_hub/<version>` User-Agent, with custom information appended and CLI/compat markers propagated; errors name the next step
- **Behaviour**: downloads and listings honour the new `MODELSCOPE_DOWNLOAD_*` and `MODELSCOPE_REPO_TREE_PAGE_*` variables listed in the environment-variable table

**v0.4.6** (2026-10-09)
- **Fix**: cross-region downloads cache a confirmed OSS-internal resolution per storage route (repository, revision and redirect endpoint) and probe routes in parallel, so a metadata route miss no longer suppresses the LFS probe or stalls the transfer

**v0.4.5** (2026-09-21)
- **Feature**: `ms agent install -r owner/name` installs an agent through a framework plugin published as a model repository, gated three times — explicit `--plugin-repo`/`MODELSCOPE_AGENT_PLUGIN_REPO`, a case-sensitive owner allow-list checked before any request, and a non-persisted trust prompt showing the manifest digest
- **Enhance**: upload recovery retries commit-only failures without re-uploading blobs, splits policy rejections down to single files, aborts after three fully failed batches with a resumable tracker, and only warns about capacity limits
- **Fix**: an `HTTP 200` create-commit answer carrying `Success:false` is reported as an error instead of a silent success

**v0.4.4** (2026-09-20)
- **Feature**: commit batching — at most `UPLOAD_COMMIT_BATCH_MAX_OPERATIONS` (256) actions and an 8 MiB estimated request body per commit, clamped to the server's 2000-action ceiling, with LFS pointers excluded from the body budget; oversized inline files get their own batch, and `path_in_repo` is normalised consistently below the API layer
- **Fix**: a repository tree page answering `403` mid-enumeration is retried instead of aborting a listing that spans hundreds of requests

**v0.4.3** (2026-09-15)
- **Fix**: an agent list answering `200` with `OperationNotAllowed` is reported as a permission error instead of an empty result; MCP list replies with legacy `200` + `success:false` envelopes are decoded as errors

**v0.4.2** (2026-09-10)
- **Feature**: `delete_files` on `HubApi` and the compat `HubApi` deletes explicit paths or glob patterns resolved against the remote file list, applied as commit `delete` actions

**v0.4.1** (2026-09-09)
- **Feature**: deletions go through the commit path like uploads (`delete_files` on the commit manager), because the direct repository DELETE endpoint rejects API-token authentication

**v0.4.0** (2026-09-01)
- **Feature**: complete OpenAPI coverage for Agent-IDP, MCP, and Studios — Agent Ed25519 identities, OIDC discovery/JWKS and signed JWT issuance (`HubApi`, `ms-hub agent-idp`); Studio lists, variables and configuration options; hosted MCP discovery; protected visibility and runtime metadata; read-only tokens can log in and rejected writes name the required tier. Agent private JWKs are only written to an explicitly requested owner-only file.
- **Fix**: Studio compat calls no longer leak connection options or API tokens, or drop cover images; errors distinguish permission, quota and conflicts; anonymous Studio info and log pagination work
- **Enhance**: MCP verb negotiation and Studio-owner listings adapt to endpoint behaviour
- **Quality**: the vendored OpenAPI spec and operation registry flag unimplemented published Agent-IDP, MCP, and Studios endpoints

**v0.3.1** (2026-09-01)
- **Refactor**: upload environment variables now state their units and semantics; deprecated names remain supported with warnings
- **Fix**: logout works; download locks avoid same-basename contention; `whoami` and legacy responses normalise pre-production field names

**v0.3.0** (2026-08-19)
- **Feature**: this package owns all four console scripts (`modelscope`, `ms`, `modelscope-hub`, `ms-hub`), adds `HubApi.get_current_username()`, and supports both agent visibility wire formats
- **Fix**: large `repo/files` listings are re-enumerated when the server silently truncates results

**v0.2.0** (2026-08-01)
- **Breaking**: `HubApi.login()` now raises `NetworkError` / `ServerError` / `RequestTimeoutError` for non-authentication failures instead of always raising `AuthenticationError` — widen `except AuthenticationError` to `HubError` if you catch *any* login failure
- **Fix**: network, timeout and 5xx errors during login are no longer misreported as an invalid token; a failed login no longer deletes stored credentials; bare and upper-case endpoints are accepted (e.g. `--endpoint modelscope.ai`)
- **Enhancement**: a rejected login probes the peer ModelScope site and suggests `--endpoint` when the token is valid there; `--verbose` prints the full error cause chain

**v0.1.9** (2026-07-31)
- **Fix**: two stale unit tests that failed in downstream distro sandboxes ([#46](https://github.com/modelscope/modelscope_hub/issues/46), NixOS): align the `mcp deploy` call-shape assertion and the `parse_timestamp` timezone-normalization contract
- **Feature**: `ms-hub mcp deploy` prints the operational URL after deployment; new `--auth-check` and repeatable `--env KEY=VALUE` options; `--transport-type` now validates against `sse`/`streamable_http`
- **CI**: new `citest` workflow — mock-mode test suite (no credentials/network, mirrors distro build sandboxes) on Python 3.10/3.12/3.14 plus ruff/mypy hard gates; releases now require a green test gate before publishing; added a `pre-commit` config
- **Quality**: ruff & mypy debt cleared to zero; lint/type-check targets aligned to the supported Python floor (3.10)

**v0.1.8** (2026-07-21)
- **Feature**: `ms-hub agent` raw file transfer (download/upload/list) for remote agent repos; visibility support for agent hub; cache checksum verification (`ms-hub cache verify`)
- **Fix**: forward `progress_callbacks` through `HubApi.download_repo` so custom download-progress callbacks work end-to-end; harden legacy (pre-1.38) cache auto-detection (reuse existing `{cache}/models/...` and default `{cache}/hub/models/...` layouts); normal (non-LFS) file upload
- **Packaging**: rename console scripts to `modelscope-hub` / `ms-hub` to avoid a file conflict with the `modelscope` package (e.g. FreeBSD pkg)

**v0.1.7** (2026-07-07)
- **Feature**: intra-/inter-region cloud download acceleration, with a source marker in the progress bar
- **Fix**: align `snapshot_download` cache path with the CLI; add legacy cache fallback
- **Refactor**: inter-region config via env var only (removed the `--inter-regions` CLI arg); cache the region probe

**v0.1.6** (2026-07-03)
- **Refactor**: replace the extra-field whitelist with a reserved-field blocklist for more permissive param passthrough

**v0.1.5** (2026-06-30)
- **Fix**: adaptive commit batch size for uploads

**v0.1.4** (2026-06-26)
- **Feature**: `gated_mode` parameter for `create_repo`; `ms-hub create --gated/--no-gated` flags
- **Refactor**: unify visibility / gated_mode semantics in the SDK layer
- **Fix**: `create_repo` extra-kwargs whitelist + type validation; correct visibility mapping (`private` bool is authoritative)

**v0.1.3** (2026-06-23)
- **Feature**: add `AlreadyExistsError` (E3026) and fix the `exist_ok` mechanism; align `list_repos`/`RepoInfo` with the OpenAPI response format
- **Fix**: `clear-cache` supports all cache layouts (standard/flat/legacy); add `last_modified` mapping and `to_dict()` for `RepoInfo`/`PagedResult`

**v0.1.2** (2026-06-23)
- **Fix**: unify `list_datasets`/`get_dataset` return format and align parameters

**v0.1.1** (2026-06-22)
- **Fix**: legacy API for msdatasets loading

**v0.1.0** (2026-06-18)
- **Feature**: Configurable upload failure thresholds (consecutive failures & total wait time)
- **Fix**: compatibility && error handling
  - Legacy cache path compatibility — compat layer preserves flat `{cache_dir}/{owner}/{name}/` layout
  - Type safety in legacy path resolution (handle both `str` and `Path` config values)
  - Improved error handling and response normalization in compatibility APIs

**v0.0.9** (2026-06-12)
- **Feature**: `get_model` support `revision`; expanded param passthrough for repo/model ops
- **Fix**: Pattern normalization accepts iterable inputs (tuple, etc.); `parse_timestamp` robust timezone conversion for ISO 8601, floats, milliseconds

**v0.0.8** (2026-06-10)
- **Feature**: `ms-hub list --all` auto-pagination; `ms-hub create --skill-file` zip upload; `ms-hub list --envs`
- **Fix**: Download per-file lock & stale detection & atomic merge; `--disable-tqdm` for folder upload
- **Security**: Redact tokens from git/API error output
- **Refactor**: Centralize env var registry; unify `MODELSCOPE_DOMAIN` → `MODELSCOPE_ENDPOINT`

**v0.0.5** (2026-06-05)
- Fix `list_repos` pagination and dataset visibility issues
- OpenAPI spec alignment: pagination limits, retry, auth, request body

**v0.0.4** (2026-06-05)
- Flatten CLI to top-level commands (`ms-hub create/info/list/delete`)
- Migrate credentials to `~/.modelscope/credentials/`
- Fix dataset/skill download, blob upload auth, error code refactor

</details>

---

## Installation

```bash
pip install modelscope-hub
```

Requires Python 3.10+. Lightweight — only `requests`, `tqdm`, `filelock`, `urllib3`.

### Command names

This package installs every ModelScope console script, and all four are the same
program — pick whichever reads best in your shell:

| Command | Use it for |
| --- | --- |
| `modelscope` | the primary, brand-level command |
| `ms` | short form of `modelscope` |
| `modelscope-hub` | explicit hub-only invocation |
| `ms-hub` | short form of `modelscope-hub` |

Owning all four in one distribution is deliberate: when the umbrella
[`modelscope`](https://github.com/modelscope/modelscope) SDK also declared
`modelscope` / `ms`, installing or upgrading either package could overwrite or
delete the other's scripts and leave you with no CLI at all. OS packagers (such
as FreeBSD pkg) likewise refuse to let two ports own the same path. The SDK now
contributes its extra commands as plugins instead.

So `modelscope` and `ms` work on a hub-only install too. Commands that belong to
the full SDK (`pipeline`, `server`, `studio`, `modelcard`, …) appear once you
also `pip install modelscope`; until then `--help` says so. The two `*-hub`
aliases always report just this package, which is handy for scripts that must
pin the lightweight client:

```bash
ms-hub --version      # modelscope-hub X.Y.Z
modelscope --version  # modelscope A.B.C (modelscope-hub X.Y.Z)
```

---

## Quick Start

### Authenticate

```bash
ms-hub login
# or pass a token directly
ms-hub login --token $MODELSCOPE_API_TOKEN
```

Get your token at [modelscope.cn/my/access/token](https://modelscope.cn/my/access/token) or [modelscope.ai/my/access/token](https://modelscope.ai/my/access/token).

```python
from modelscope_hub import HubApi

api = HubApi(token="your-token")
user = api.whoami()
print(user.username)
```

### Download

```bash
# Full snapshot
ms-hub download Qwen/Qwen3-0.6B

# Single file
ms-hub download Qwen/Qwen3-0.6B config.json

# With filters
ms-hub download Qwen/Qwen3-0.6B --include "*.safetensors" --exclude "*.bin"

# Directly into a local directory (bypasses cache)
ms-hub download Qwen/Qwen3-0.6B --local-dir ./my-model
```

```python
path = api.download_file("Qwen/Qwen3-0.6B", "model", "config.json")

snapshot = api.download_repo(
    "Qwen/Qwen3-0.6B", "model",
    allow_patterns=["*.safetensors", "*.json"],
    max_workers=8,
)

# Offline mode — return cached path without network access
path = api.download_file("Qwen/Qwen3-0.6B", "model", "config.json", local_files_only=True)
```

Downloads validate available size and SHA-256 metadata before replacing files, with safe resume, bounded retries, timeouts, and cancellation. Incomplete snapshots raise `FileDownloadError` (CLI exit code `1`), preserving completed files for subsequent retries.

Download counting: each `download_repo` / `snapshot_download` call is one snapshot download. Every file request it makes, including retries, resumed transfers and range parts, carries the same `snapshot-identifier`. The dataset service deduplicates this identifier for two hours; standalone `download_file` calls send no identifier and use fractional per-file counting. Cached files issue no download requests.

The dataset count is recorded at the first eligible file request, not when the whole download succeeds; filtered snapshots can count as one download, and cancellation does not roll it back. The server's asynchronous updates and two-hour deduplication TTL do not provide exactly-once counting for arbitrary task durations. Model and archive counting use separate server logic.

### Load kernels (`modelscope_hub.kernels`)

`modelscope_hub.kernels` is a drop-in wrapper around the [`kernels`](https://github.com/huggingface/kernels) library that downloads optimized compute kernels from ModelScope instead of the Hugging Face Hub. A kernel repository is an ordinary ModelScope model repository mirroring the HF kernel layout (`build/<variant>/...` plus `v1`-style version branches or tags):

```bash
pip install "modelscope-hub[kernels]"
```

```python
from modelscope_hub.kernels import get_kernel

# Download optimized kernels from the ModelScope hub
activation = get_kernel("kernels-community/activation", version=1)
```

Also available: `has_kernel()` (environment compatibility check), `get_kernel_variants()` (build-variant decisions), `get_local_kernel()` (load from a local path, dependencies from ModelScope), `install_kernel()` (download to the local cache without importing — CI pre-installation / offline preparation), `install_kernel_all_variants()` (download every build variant plus the dependency tree), `lock_kernels()` (resolve the dependency tree against ModelScope and write a `kernels.lock` file — the in-process equivalent of `kernels lock`), `get_locked_kernel()` (load a kernel pinned by a lockfile, downloading missing pieces), and `load_kernel()` (import an already-installed locked kernel; never downloads). The same lockfile can be created from the command line with `ms-hub kernels lock [project_dir]`, which reads `[tool.kernels.dependencies]` from `pyproject.toml`. Under `patch_kernels_hub()` every other networked `kernels` entry point (the `layer`/`kernelize` APIs, benchmarks, etc.) is redirected the same way, because the whole library routes through one Hub API factory. The upstream `kernels lock` console script runs in its own process and therefore cannot pick up the in-process patch; use `lock_kernels()` or `ms-hub kernels lock` instead.

Notes:

- The kernel loading, variant resolution, and dependency logic of `kernels` are reused unchanged — only its Hub API factory is swapped for a ModelScope-backed shim while a `modelscope_hub.kernels` call is in flight, so a plain `import kernels` elsewhere keeps using the Hugging Face Hub. `patch_kernels_hub()` / `unpatch_kernels_hub()` / `patch_scope()` switch this explicitly if you need it globally; the `modelscope` package's `patch_hub()` builds on the same implementation.
- `version=N` resolves against the repository's `v<N>` branches/tags. A mirror that only carries `master` exposes it as kernel version `v1` automatically.
- Kernel lockfiles record hub-specific commit hashes: a lockfile created against the Hugging Face Hub cannot resolve on ModelScope (the two hubs have different git histories). Create the lockfile in the ModelScope environment (`lock_kernels()`, `install_kernel_all_variants`, or `ms-hub kernels lock`) so it records ModelScope commits; a commit-hash revision that cannot be found raises with a note explaining this.
- ModelScope has no trusted-publisher flag, so untrusted publishers are rejected by default: only `kernels-community` is trusted out of the box. Extend the allowlist with `MS_KERNELS_TRUSTED_PUBLISHERS` (comma-separated), or allow specific repositories / all repositories through the trust parameters of `get_kernel` (its docstring mirrors the kernel library's API).
- The mirror must contain kernels built for your exact Torch version and platform (`kernels` selects `build/torchXY-...-<cpu>-<os>/`); a repository whose builds predate `kernels` 0.17 metadata cannot be loaded until it is rebuilt with a current `kernel-builder`.

### Continuous dataset downloads

For migration jobs, `download_repo_report` continues past isolated file failures and returns an explicit `COMPLETE` or `PARTIAL` report. The original `download_repo` and `snapshot_download` remain strict by default.

```python
from modelscope_hub import HubApi, DownloadRetryPolicy

api = HubApi(endpoint="https://www.modelscope.ai")
report = api.download_repo_report(
    "owner/dataset", "dataset", revision="master", local_dir="./data",
    tracker_path="./.ms_download_state.json", max_workers=8,
    retry_policy=DownloadRetryPolicy(),
)
for entry in report.iter_files("VERIFIED"):
    consume_verified_file(entry.path)
print(report.status, report.succeeded, report.failed, report.deferred, report.report_path)
report.close()  # Release temporary per-file results after consumption.
```

- Recovery defaults: at most **2 extra retries per file**, shared by range parts and integrity recovery; failed-request inactivity and waits have a **60-second cumulative budget**. Idle/header waits are limited to **15 seconds**, low-speed checks use a **10-second window**, and cooldowns longer than **5 seconds** defer the file instead of tying up a worker. Size/hash mismatches get at most one full re-download. Healthy transfer time is **not** capped by default: a transfer that keeps making progress runs to completion, and `MODELSCOPE_DOWNLOAD_TOTAL_TIMEOUT` only applies when set to a positive value.
- Each task uses **one hidden JSON file** outside downloaded contents (`cache_dir/.download_state/.ms_download_<key>.json` by default), with no embedded database dependency. It combines sparse failures, recovery budgets, failed pages, and the latest call's summary under `report`; `report.report_path` equals `report.tracker_path`. Reruns and batches replace the same file, without extra report JSON or JSONL files. Successful files have no persistent per-file records; a healthy run writes only its scope header and final summary, not an update per file. Its scope is endpoint/repository/revision/output, independent of batch filters. Standard reusable lock files remain separate from JSON metadata.
- The same JSON keeps the task's `snapshot-identifier`: reruns of an unfinished task (`PARTIAL` or `CANCELLED`) reuse it, so the dataset service can deduplicate resumed requests within its two-hour window; the run after a `COMPLETE` one starts a new task. Keeping it adds no writes beyond the scope header, exceptional records and the final summary.
- State is advisory, never the sole evidence of success. Every rerun validates actual files against current size/hash metadata, even if hints say `FAILED` or `DEFERRED`; a repaired valid file clears its stale hint without network IO. Otherwise failures remain isolated until metadata changes or `retry_failed=True`. Missing or corrupt hints allow bounded fresh recovery; load/write problems are logged and exposed in `report.state_warnings`, not treated as data corruption or success. A crash during recovery preserves its budget if hints were saved; healthy in-flight files need no markers and resume from actual partial files. Old database-format trackers are not read or migrated: select a new JSON path; existing correct data is reused through validation.
- Dataset pages are streamed with bounded queues. Failed pages are recorded and isolated across calls; later pages/roots can continue. Two consecutive failed pages stop that root, and `listing_complete=False` prevents false success. The next run can use `retry_failed=True` or an authoritative `file_list` iterable to recover incomplete enumeration. Model listings that hit an unrecoverable server cap also return a partial report.
- Counts and `report.iter_files()` cover **this call's selection**. Per-file results stream from an anonymous temporary spool owned by the live report, so earlier report objects remain independent of later batches without permanent manifests or an in-memory list of every file. Call `report.close()` after consumption; garbage collection also releases its spool. `results_path` is empty. The single JSON retains only the latest summary, not historical reports or a verified-file manifest: reconstructing a report from it cannot provide per-file results; rerun actual-file validation instead. Aggregate batch counts for the whole migration. Only `VERIFIED` entries may be uploaded; changed files must be checked again before use, and partial reports must not authorize deleting source data. A pinned revision or authoritative manifest is recommended. Reuse the same tracker and output across ten-file batches; a tracker cannot be shared by simultaneous writers.
- Credential loss or a full/read-only disk pauses further work and sets `global_error`; Ctrl+C writes a `CANCELLED` report and remains interruptible. DNS and blocked filesystem calls remain OS-constrained. Caller-provided iterables must also be responsive to cancellation.

```bash
ms-hub download owner/dataset --repo-type dataset --local-dir ./data --continue-on-error
# Explicit repair run after the source is fixed
ms-hub download owner/dataset --repo-type dataset --local-dir ./data --continue-on-error --retry-failed
# Cap each file at one hour, e.g. for a scheduled job with a fixed window
ms-hub download owner/dataset --repo-type dataset --local-dir ./data --total-timeout 3600
```

A file stopped by `--total-timeout` keeps its partial data and is reported as pending rather than failed, so a plain re-run resumes it; `--retry-failed` stays reserved for genuinely suspect files.

CLI exit codes: `0` complete, `3` partial after remaining known files have been processed, `1` global failure, `130` interrupted. Schedulers must treat `3` as partial completion, not an instruction to retry the whole task indefinitely. The SDK's `modelscope_hub.compat.snapshot_download(..., continue_on_error=True, tracker_path=...)` preserves a string return path and logs the report location; use `HubApi.download_repo_report` to read results directly. Older `modelscope.hub.snapshot_download` wrappers may not accept the new options: import the compat function from `modelscope_hub` directly until the wrapper is updated.

### Upload

```bash
ms-hub upload my-org/my-model ./weights.safetensors
ms-hub upload my-org/my-model ./output --repo-type model --commit-message "add weights"
```

```python
api.upload_file("my-org/my-model", "model", "./weights.safetensors", "weights.safetensors")
api.upload_folder("my-org/my-model", "model", "./output", path_in_repo="")
```

### Create a Repository

```bash
ms-hub create my-org/my-model --repo-type model --visibility private
```

```python
api.create_repo("my-org/my-model", "model", visibility="private", license="apache-2.0")
```

### Visibility and gated access

The SDK keeps its historical `Visibility` integer enum: `PRIVATE=1`,
`INTERNAL=3`, `PUBLIC=5`. Application gating is a separate boolean switch,
`gated_mode=True` / `False`, and is not deprecated. It is effective for private
repositories; with explicit public/internal visibility it is warned about and
ignored. Either explicit boolean with no visibility still implies private.

Use the same high-level spelling as v0.5.1. A gated repository requires an
approved application to download; the boolean switch does not select an
approval policy:

```python
api.create_repo(
    "my-org/my-data", "dataset", visibility="private",
    gated_mode=True,
)

# Turn the application switch off; the repository becomes ordinary private.
api.update_repo_settings("my-org/my-data", "dataset", gated_mode=False)
```

Ordinary creation prefers OpenAPI. Explicit `gated_mode=True/False` creation
retains the legacy `Visibility` plus `ProtectedMode=1/2` request format to keep
v0.5.1 behaviour. Settings adapt the boolean to the OpenAPI access mode internally;
`True` enables gating with the server's `auto` approval default, `False` leaves an
ordinary private repository, and `None` leaves the control unchanged.

High-level `visibility` accepts the historical enum/labels, not `"gated"`.
`approval_mode` and `gated` request parameters have been removed, including the
`--approval-mode` CLI flag; passing them through `**kwargs` raises `TypeError`
before any request. This does not remove the existing `RepoInfo.gated` boolean
response field or the native `gated_mode` string in new detail responses.
`get_repo()` preserves `Visibility` for models/datasets, while raw `get_model()` /
`get_dataset()` retain native OpenAPI fields. Native approval-policy strings
belong only to the low-level `api.openapi` payloads, not to the high-level
`gated_mode` boolean.

```bash
ms-hub create my-org/my-data --repo-type dataset --visibility private --gated
```

`visibility="internal"` (visible within an organisation) has no equivalent in
the OpenAPI surface, so those requests continue to use the legacy endpoint.

### Model and dataset zones

Models belong to the `base`, `aigc`, or `science` zone; datasets to `base` or
`science`. A new repository is always `base`. Upload the files first, then set
the zone — the AIGC endpoint checks that each weight path already exists:

```python
api.create_repo("my-org/my-lora", "model", visibility="private")
api.upload_folder("my-org/my-lora", "model", "./my-lora-files")

options = api.list_aigc_model_options()  # enum ids, no credentials needed
api.set_model_category(
    "my-org/my-lora",
    model_category="aigc",
    aigc_type="LoRA",
    base_model_architecture_type=options["base_architectures"][0]["id"],
    base_model_architecture_subtype=options["base_architectures"][0]["subtypes"][0]["id"],
    version_name="v1.0",
    weight_files=[{"path_in_repo": "model.safetensors"}],
    sample_images=[{"url": "https://example.com/sample.png", "prompt": "a cat"}],
)

# Detail reads can lag behind writes; wait briefly before resolving a new version name.
import time

for _ in range(10):
    detail = api.get_model("my-org/my-lora")
    if any(v.get("version_name") == "v1.0" for v in detail.get("versions", [])):
        break
    time.sleep(1)
else:
    raise TimeoutError("The new version is not visible yet; retry the detail read later.")

# Edit a version's metadata in place, addressed by version name or numeric id.
api.update_model_category("my-org/my-lora", version_name="v1.0", trigger_words=["anime"])

# Read the zone fields back; which keys are present depends on the category.
detail = api.get_model("my-org/my-lora")
print(detail["model_category"], [v["version_id"] for v in detail.get("versions", [])])
```

Enum values (`aigc_type`, architectures, subject areas, `task`, `license`) come
from the options endpoints; pass each option's `id`, not its `label`. An
existing version's weights are immutable — changing them means creating a new
version with `set_model_category`.

### Deploy a Studio

```bash
ms-hub deploy my-org/chat-demo --repo-type studio
ms-hub logs my-org/chat-demo --log-type run
ms-hub stop my-org/chat-demo --repo-type studio
```

```python
api.deploy_repo("my-org/chat-demo", "studio")
api.get_repo_logs("my-org/chat-demo", log_type="run")
api.stop_repo("my-org/chat-demo", "studio")
```

---

## CLI Reference

The CLI is available as both `ms-hub` and `modelscope-hub`.

**Global options** (placed before or after the subcommand):

| Option | Description |
|--------|-------------|
| `--token TOKEN` | API token (overrides env and persisted token) |
| `--endpoint URL` | API endpoint (default: `https://modelscope.cn`) |
| `-v, --verbose` | Enable DEBUG logging (global only) |
| `-V, --version` | Print version and exit (global only) |

> `--token` and `--endpoint` can be placed either before or after the subcommand:
> `ms-hub --token xxx download ...` and `ms-hub download ... --token xxx` are equivalent.

### `ms-hub login`

Authenticate and persist your token locally.

```bash
ms-hub login                          # interactive prompt
ms-hub login --token $MY_TOKEN        # non-interactive
```

| Option | Description |
|--------|-------------|
| `--token TOKEN` | API token; prompted interactively if omitted |

#### Token permission levels

Tokens are issued with one of three permission levels, set when you create the
token at [modelscope.cn/my/myaccesstoken](https://modelscope.cn/my/myaccesstoken):

| Level | Can do |
|-------|--------|
| `read` | Browse and download; list your Studios, secrets and variables |
| `write` | Everything above, plus create/upload/deploy and change settings |
| `admin` | Everything above, plus administrative operations |

What this means in practice:

- **A read-only token can log in.** `ms-hub login` succeeds and prints a warning
  that git and session credentials were not issued, so pushes and uploads will
  need a `write` token. Downloads and browsing work normally.
- **A rejected write is explicit.** Attempting a write with a read-only token
  fails with `[E3002] Permission denied` and a suggestion naming the level the
  operation requires, rather than leaving you to guess.
- **Quota exhaustion is not a permission problem.** The service reports both as
  HTTP 403; the SDK separates them into `PermissionDeniedError` and
  `QuotaExceededError` (the latter is never retried, since retrying an exhausted
  quota only delays the error).
- **Public reads never fail because of a token.** For public endpoints the SDK
  retries once without credentials, so a read-scoped or stale token cannot hide
  data any anonymous caller can see.

> The SDK cannot tell you which level *your* token has: the API does not report
> it. Check the token settings page if you are unsure.

### `ms-hub whoami`

Show the user associated with the current token.

```bash
ms-hub whoami
ms-hub whoami --token $MY_TOKEN   # check a specific token without logging in
```

### `ms-hub download`

Download a single file or a full repository snapshot.

```bash
ms-hub download Qwen/Qwen3-0.6B                                  # full snapshot
ms-hub download Qwen/Qwen3-0.6B config.json                      # single file
ms-hub download Qwen/Qwen3-0.6B --include "*.safetensors"         # filter by glob
ms-hub download Qwen/Qwen3-0.6B --local-dir ./out --max-workers 8 # direct download
ms-hub download my-org/my-data --repo-type dataset --revision v2   # dataset at tag
```

| Argument / Option | Required | Description |
|-------------------|----------|-------------|
| `repo_id` | yes | Repository identifier (`owner/name`) |
| `files...` | no | Specific file paths; omit for full snapshot |
| `--repo-type {model,dataset}` | no | Default: `model` |
| `--revision REV` | no | Branch, tag, or commit hash (default: `master`) |
| `--local-dir DIR` | no | Download directly here (bypasses cache layout) |
| `--cache-dir DIR` | no | Override default cache directory |
| `--include GLOB...` | no | Only download matching files; repeatable |
| `--exclude GLOB...` | no | Skip matching files; repeatable |
| `--max-workers N` | no | Parallel download threads (default: `4`) |
| `--force` | no | Re-download even if cached |

<details>
<summary>Advanced examples</summary>

```bash
# Download multiple specific files at once
ms-hub download Qwen/Qwen3-0.6B config.json tokenizer.json generation_config.json

# Download only safetensors, skip GGUF and bin weights
ms-hub download Qwen/Qwen3-0.6B --include "*.safetensors" --exclude "*.bin" "*.gguf"

# Download a dataset at a specific tag into a local directory
ms-hub download my-org/my-data --repo-type dataset --revision v2 --local-dir ./data

# Use a custom cache directory and 8 parallel threads
ms-hub download Qwen/Qwen3-0.6B --cache-dir /data/hub-cache --max-workers 8

# Force re-download even if already cached
ms-hub download Qwen/Qwen3-0.6B config.json --force

# Download all skills from a collection (legacy flag)
ms-hub download --collection my-org/skill-collection

# Enable parallel range download for large files (env var)
MODELSCOPE_DOWNLOAD_PARALLELS=4 ms-hub download Qwen/Qwen3-0.6B

# Use the modelscope.ai endpoint (global option, before subcommand)
ms-hub --endpoint https://modelscope.ai download Qwen/Qwen3-0.6B
```

</details>

### `ms-hub upload`

Upload a file or folder to a repository.

```bash
ms-hub upload my-org/my-model ./weights.safetensors                       # single file
ms-hub upload my-org/my-model ./output models/ --repo-type model          # folder → subdir
ms-hub upload my-org/my-model . --include "*.py" --commit-message "code"  # filtered folder
```

| Argument / Option | Required | Description |
|-------------------|----------|-------------|
| `repo_id` | yes | Repository identifier |
| `local_path` | no | Local file or folder (default: inferred from repo name) |
| `path_in_repo` | no | Destination path inside the repo |
| `--repo-type {model,dataset}` | no | Default: `model` |
| `--revision REV` | no | Target branch (default: `master`) |
| `--commit-message MSG` | no | Commit message |
| `--commit-description DESC` | no | Extended commit description |
| `--include GLOB...` | no | Include filter for folder mode; repeatable |
| `--exclude GLOB...` | no | Exclude filter for folder mode; repeatable |
| `--max-workers N` | no | Parallel upload threads |
| `--use-cache / --no-cache` | no | Enable/disable resumable upload cache (default: on) |
| `--disable-tqdm` | no | Disable progress bars |

<details>
<summary>Advanced examples</summary>

```bash
# Upload a single file with a custom commit message
ms-hub upload my-org/my-model ./weights.safetensors --commit-message "add fp16 weights"

# Upload a folder into a subdirectory of the repo
ms-hub upload my-org/my-model ./output models/ --repo-type model

# Upload only Python files from the current directory
ms-hub upload my-org/my-model . --include "*.py" --commit-message "update code"

# Upload only safetensors, skip checkpoints
ms-hub upload my-org/my-model ./output --include "*.safetensors" --exclude "*.ckpt" "*.bin"

# Upload to a dataset repo on a specific branch
ms-hub upload my-org/my-data ./data --repo-type dataset --revision dev

# Upload with extended commit description
ms-hub upload my-org/my-model ./weights.safetensors \
  --commit-message "v2 weights" \
  --commit-description "Retrained with extended dataset, 3 epochs, lr=2e-5"

# Resumable upload: interrupted uploads resume automatically via cache
ms-hub upload my-org/my-model ./large-folder
# If interrupted, just re-run the same command — already uploaded files are skipped

# Disable upload cache (no resume, fresh upload every time)
ms-hub upload my-org/my-model ./output --no-cache

# Disable progress bars (useful for CI/CD pipelines)
ms-hub upload my-org/my-model ./output --disable-tqdm
```

</details>

### `ms-hub create` / `ms-hub info` / `ms-hub list` / `ms-hub delete`

Repository management.

```bash
ms-hub create my-org/my-model --repo-type model --visibility private
ms-hub create my-org/demo --repo-type studio --sdk-type gradio
ms-hub info my-org/my-model --repo-type model
ms-hub list --repo-type model --owner my-org --page-size 20
ms-hub list --repo-type studio --owner my-org
ms-hub delete my-org/my-model --repo-type model --yes
```

> **Deletion permission:** `delete_repo` / `ms-hub delete` needs repository deletion permission; ordinary write permission alone is not sufficient. An admin-level token has been verified to work. Tokens without the required permission are refused (`10010101003` for models, `10020301011` for datasets) and directed to the [web console](https://modelscope.cn). Retrying a permission rejection with the same token will not help.
>
> `delete_files` uses the legacy commit/session path. File-deletion permission is distinct from repository-deletion permission; a write token may delete files even when it cannot delete the repository.

<details>
<summary><code>ms-hub create</code> options</summary>

| Argument / Option | Required | Description |
|-------------------|----------|-------------|
| `repo_id` | yes | Repository identifier |
| `--repo-type` | yes | `model`, `dataset`, `studio`, or `skill` |
| `--visibility` | no | `public`, `private` or `internal`. For Studios also `protected` (app public, code repository hidden) |
| `--license` | no | SPDX license identifier (e.g. `apache-2.0`) |
| `--chinese-name` | no | Display name in Chinese |
| `--description` | no | Repository description |
| `--exist-ok` | no | No error if repository already exists |
| `--gated` / `--no-gated` | no | Historical application switch; explicit public/internal visibility takes precedence |
| `--sdk-type` | no | Studio SDK: `gradio`, `streamlit`, `docker`, `static` |
| `--sdk-version` | no | Studio SDK version |
| `--base-image` | no | Studio base Docker image |
| `--cover-image` | no | Studio cover image URL |
| `--hardware` | no | Studio hardware spec |

</details>

### `ms-hub deploy` / `ms-hub stop` / `ms-hub logs` / `ms-hub settings`

Manage Studio and MCP deployments.

```bash
ms-hub deploy my-org/chat-demo --repo-type studio
ms-hub logs my-org/chat-demo --log-type run --keyword ERROR --page-size 50
ms-hub settings my-org/chat-demo cpu=4 memory=8192
ms-hub stop my-org/chat-demo --repo-type studio
```

<details>
<summary>Options</summary>

| Command | `--repo-type` | Key Options |
|---------|---------------|-------------|
| `ms-hub deploy <repo_id>` | `{studio,mcp}` (default: `studio`) | — |
| `ms-hub stop <repo_id>` | `{studio,mcp}` (default: `studio`) | — |
| `ms-hub logs <repo_id>` | `{studio}` only | `--log-type {run,build}`, `--keyword`, `--page`, `--page-size` |
| `ms-hub settings <repo_id> key=val...` | `{studio,skill}` (default: `studio`) | Key-value pairs passed to backend |

> **Note:** `ms-hub logs` only supports Studio spaces. MCP server logs are not available via this command.
> `ms-hub settings` supports Studio and Skill repos; for MCP servers use `ms-hub mcp deploy` with configuration payload.

</details>

### `ms-hub secret` / `ms-hub studio variable`

Manage a Studio's environment variables. Two commands, because the disclosure
differs: a **secret**'s value is never returned by the API, a **variable**'s value
is publicly visible.

```bash
# Secrets — values are write-only
ms-hub secret add my-org/demo API_KEY sk-xxx
ms-hub secret list my-org/demo
ms-hub secret update my-org/demo API_KEY sk-new
ms-hub secret delete my-org/demo API_KEY --yes

# Plaintext variables — values are readable by anyone
ms-hub studio variable add my-org/demo MODEL_NAME Qwen2.5-7B
ms-hub studio variable list my-org/demo
ms-hub studio variable update my-org/demo MODEL_NAME Qwen2.5-14B
ms-hub studio variable delete my-org/demo MODEL_NAME --yes
```

<details>
<summary>Subcommands</summary>

| Subcommand | Arguments | Description |
|------------|-----------|-------------|
| `add` | `repo_id key value` | Add a new entry |
| `list` | `repo_id` | List entries (`secret` shows keys only; `variable` shows keys and values) |
| `update` | `repo_id key value` | Update a value |
| `delete` | `repo_id key [--yes]` | Delete an entry |

`ms-hub secret` accepts `--repo-type` (default: `studio`, currently the only supported type).

> **Put anything sensitive in a secret.** A plaintext variable's value is public.

</details>

### `ms-hub studio`

Browse Studio spaces and the runtime resources they can be configured with.

```bash
# Browse
ms-hub studio list --search chat --sort likes --page-size 20
ms-hub studio list --owner my-org --status all
ms-hub studio list --mcp-support --hardware-type xgpu

# Discover valid values for --hardware / --base-image / --sdk-version
ms-hub studio hardware --sdk-type gradio
ms-hub studio hardware --studio my-org/demo
ms-hub studio base-images
ms-hub studio sdk-versions --sdk-type gradio

# Runtime management (also available as the top-level deploy/stop/logs/settings)
ms-hub studio deploy my-org/demo
ms-hub studio logs my-org/demo --type build
ms-hub studio settings my-org/demo --visibility protected
```

<details>
<summary>Subcommands</summary>

| Subcommand | Arguments | Key Options |
|------------|-----------|-------------|
| `list` | — | `--search`, `--owner`, `--sort {default,last_modified,view_num,likes}`, `--status {running,all}`, `--mcp-support`/`--no-mcp-support`, `--hardware-type {xgpu,amd}`, `--page`, `--page-size` |
| `hardware` | — | `--sdk-type`, `--studio owner/name` |
| `base-images` | — | — |
| `sdk-versions` | — | `--sdk-type` (default `gradio`; only gradio publishes versions) |
| `deploy` / `stop` | `studio_id` | — |
| `logs` | `studio_id` | `--type {run,build}`, `--keyword`, `--page`, `--page-size` (max 500) |
| `settings` | `studio_id [key=val...]` | `--display-name`, `--description`, `--license`, `--cover-image`, `--sdk-type`, `--sdk-version`, `--base-image`, `--hardware`, `--visibility`, `--private`/`--public` |
| `secret` | see above | — |
| `variable` | see above | — |

`--visibility` accepts three values: `public` (code and app public), `protected`
(app public, code repository hidden) and `private`. `--private` / `--public`
remain as shorthands.

Paid hardware tiers are selected as `--hardware paid/<instance_type>`; run
`ms-hub studio hardware` to see the available identifiers.

`--status` defaults to `all` whenever `--owner` is given, so listing your own
spaces includes stopped ones. Without `--owner` the server's own default applies
(running spaces only).

</details>

### `ms-hub mcp`

Manage MCP (Model Context Protocol) servers.

```bash
ms-hub mcp list --search weather --page-size 10
ms-hub mcp list --hosted            # only your own hosted servers, with live URLs
ms-hub mcp info my-org/weather-mcp
ms-hub mcp deploy my-org/weather-mcp
ms-hub mcp undeploy my-org/weather-mcp
```

<details>
<summary>Subcommands</summary>

| Subcommand | Arguments | Key Options |
|------------|-----------|-------------|
| `list` | — | `--search`, `--hosted`, `--page`, `--page-size` |
| `info` | `server_id` | — |
| `deploy` | `server_id` | `--transport-type`, `--expiration-minutes`, `--auth-check`, `--env KEY=VALUE` |
| `undeploy` | `server_id` | — |

`--hosted` lists the servers you currently have hosted along with their
`operational_urls`. It takes no search or paging options, because the underlying
endpoint accepts none.

> Discovery is capped at `page * page_size <= 100` by the service.

</details>

### `ms-hub cache`

Inspect and clean the local download cache.

```bash
ms-hub cache scan
ms-hub cache scan --cache-dir /data/cache
ms-hub cache verify Qwen/Qwen3-0.6B
ms-hub cache verify Qwen/Qwen3-0.6B --local-dir ./Qwen3-0.6B
ms-hub cache clear --repo-type model --yes
ms-hub cache clear --repo-id my-org/old-model --repo-type model --yes
ms-hub cache clear --repo-type model --dry-run
```


<details>
<summary>Options</summary>

| Subcommand | Key Options |
|------------|-------------|
| `scan` | `--cache-dir DIR` |
| `verify REPO_ID` | `--repo-type`, `--revision`, `--cache-dir`, `--local-dir`, `--fail-on-missing-files`, `--fail-on-extra-files` |
| `clear` | `--repo-type`, `--repo-id`, `--cache-dir`, `--yes`, `--dry-run` |

</details>

### `ms-hub agent`

Remote agent repositories: raw file transfer (`download`, `upload`, `list`) and framework-aware `install` (local poly-core first, plugin fallback).

```bash
ms-hub agent download -r user/my-agent --local-dir ./my-agent   # download raw files
ms-hub agent upload   -r user/my-agent --local-dir ./my-agent   # upload raw
ms-hub agent install  -r user/my-agent                          # install into the framework
```

`download` / `upload` / `list` transfer files as-is, with **no framework awareness**.

`install` is different: it tries a local poly-core (PolyWeaver) installation first, and otherwise fetches an official plugin and hands the agent id to it, leaving every framework decision to the engine. See [`ms-hub agent install`](#ms-hub-agent-install) for the details and the security model.

> **Framework-aware operations** (cross-framework `convert`, `watch`/bidirectional sync, `status`, `backups`, `restore`, `stop`) live in **[modelscope-agent](https://github.com/modelscope/ms-agent)** — use `ms-agent agent ...` instead. For example, to download and convert in one step: `ms-agent agent download -f qoder -r user/my-agent --target-framework qwenpaw`.

<details>
<summary>Subcommands</summary>

#### `ms-hub agent download`

Download all files of a remote agent repository to a local directory (raw, no conversion).

```bash
ms-hub agent download -r user/my-agent
ms-hub agent download -r user/my-agent --local-dir ./my-agent --revision master
```

| Option | Required | Description |
|--------|----------|-------------|
| `-r, --repo REPO` | yes | Remote repo identifier (`owner/name`) |
| `--local-dir DIR` | no | Destination directory (default: `./<repo-name>` under CWD) |
| `--revision REV` | no | Repository revision (default: `master`) |

#### `ms-hub agent upload`

Upload files from a local path (file or directory) to a remote agent repository (raw, no conversion). Creates the repo if it does not exist.

```bash
ms-hub agent upload -r user/my-agent --local-dir ./my-agent
ms-hub agent upload -r user/my-agent --local-dir ./my-agent --dry-run
```

| Option | Required | Description |
|--------|----------|-------------|
| `-r, --repo REPO` | yes | Remote repo identifier (`owner/name`) |
| `--local-dir DIR` | no | Source path (file or directory) to upload (default: CWD) |
| `--revision REV` | no | Repository revision (default: `master`) |
| `--dry-run` | no | List files that would be uploaded without uploading |

#### `ms-hub agent install`

Download an agent and install it through the local **poly-core** engine or its **framework plugin**. A plugin with an `install` entry point places the agent into the framework's workspace; one that only transports bytes writes the repository's files into a destination directory and leaves placement to whatever runs next. The command reports which happened (`Installed …` vs `Fetched …`).

**Poly-first**: when a local `poly_core` (PolyWeaver) installation can handle the agent's framework, it runs instead of the remote plugin — no plugin code is downloaded or executed. The plugin fallback is transitional: it stays while the engine matures and will be removed once poly-core is stable. `MODELSCOPE_AGENT_ENGINE` selects the behaviour: `auto` (default, poly first with plugin fallback), `poly` (poly only, no fallback), `plugin` (pre-poly behaviour). Pinning a plugin with `--plugin-repo` or `MODELSCOPE_AGENT_PLUGIN_REPO` always skips poly. A poly run prints `engine: poly-core …`; its reported failure is final and does not retry through the plugin.

```bash
ms-hub agent install -r user/my-agent
```

| Option | Required | Description |
|--------|----------|-------------|
| `-r, --repo REPO` | yes | Agent repository to install (`owner/name`) |
| `--plugin-revision REV` | no | Plugin revision (default: `master`; pin a tag for reproducible installs) |
| `-n, --name NAME` | no | Sub-agent name, passed through to the engine |
| `--framework FW` | no | Target framework: poly-core converts the repo's assets to it; on the plugin path it overrides framework detection |
| `--local-dir DIR` | no | Plugin path: where the agent repository is **downloaded**, not where it is installed. Omitted, downloads go to `$MODELSCOPE_CACHE/agent/agent-staging/<owner>--<name>-<timestamp>/` and are cleaned up on success. Poly path: overrides the framework workspace root itself |
| `--dry-run` | no | Report instead of writing. Poly path: poly-core prints its plan. Plugin path: the plugin is still downloaded, imported and run — only its writes are suppressed |
| `-y, --yes` / `--force` / `-q, --quiet` | no | Plugin path: passed through to the plugin. Poly path: only `--quiet` applies (suppresses hub output; poly-core prints its own) |

Exit codes: `0` success, `2` a gate refused or the command line is wrong, otherwise **the engine's own code** — the plugin install layer uses `3` (already exists), `4` (refused to overwrite), `5` (install or self-check failed), `6` (framework mismatch); the poly path passes poly-core's exit code through.

##### Supported scope

This package supports **no frameworks**; what can be installed is a property of the plugin build it fetches, so the authoritative list is printed every run:

```
plugin: modelscope/agent-hub-plugin@v0.3.1 (version 0.3.1)
entry : agent_hub_plugin.install()          # negotiated: install > fetch_raw > download
scope : frameworks ms-agent, qwenpaw | operations fetch_raw, install, list_backups, restore | planned convert (P2), upload (P1)
Installed user/my-agent
```

`planned` names operations the plugin declares but has not implemented; calling one returns `ok=False` naming the planned release.

##### Security model

Where the plugin may come from is fixed at compile time, not at the command line:

1. **Owner allow-list** — `modelscope_hub.constants.AGENT_PLUGIN_TRUSTED_OWNERS`, currently `modelscope` and `AI-ModelScope`. Checked before anything is downloaded, with no environment override and no per-invocation confirmation: an allow-listed plugin is fetched and run. Widening the list is a reviewed code change.
2. **Manifest integrity** — `plugin.json`'s `content_sha256` is verified against the files on disk before import. That proves the bytes are the ones the manifest described; it is **not** authenticity, since the manifest is unsigned and ships beside the code it describes. Origin rests on the allow-list alone.

Which build is about to run is logged before the import. The plugin receives your `--endpoint` and your API token, since it needs credentials to fetch the agent.

Plugins from other owners are not supported. The package format is documented for maintainers in the `modelscope_hub.agent._plugin` module docstring.

##### Python API

```python
from modelscope_hub.agent import install_agent

outcome = install_agent("owner/my-agent", plugin_revision="v0.3.1")
print(outcome.ok, outcome.operation, outcome.exit_code, outcome.error)
```

</details>

### `ms-hub agent-idp`

Agent-IDP manages an Agent's **identity and signing key**, not its repository files. Use `ms-hub agent` for raw Agent repository transfer; use `ms-hub agent-idp` to register an Ed25519 public key, inspect OIDC metadata, and issue a short-lived JWT.

```bash
# Private JWK storage is always explicit; the command prints only its public JWK.
ms-hub agent-idp keygen --private-key-out ./agent.jwk
ms-hub agent-idp create --agent-name my-agent --private-key-file ./agent.jwk
ms-hub agent-idp issue-token --agent-id agent_id:modelscope:agent_xxx --audience my-hub --private-key-file ./agent.jwk

# These discovery endpoints are public and do not require login.
ms-hub agent-idp configuration
ms-hub agent-idp jwks
```

Protect the private JWK file: it is created with mode `0600` on POSIX, never copied into the SDK configuration or cache, and must not be committed. External key stores can pass a public JWK with `--public-jwk-file` for registration or rotation.

```python
from modelscope_hub import HubApi, generate_agent_key_pair

api = HubApi(token="ms-write-token")
private_jwk, public_jwk = generate_agent_key_pair()
identity = api.create_agent_identity({"agent_name": "my-agent", "public_key": public_jwk.to_dict()})
token = api.issue_agent_token_with_private_key(private_jwk, agent_id=identity.agent_id, audience="my-hub")
```

---

## SDK API Overview

All operations go through a single entry point:

```python
from modelscope_hub import HubApi

# Connect to modelscope.cn (default)
api = HubApi(token="...")

# Or connect to modelscope.ai
api = HubApi(token="...", endpoint="https://modelscope.ai")
```

<details>
<summary><strong>Full method reference</strong></summary>

| Category | Method | Description |
|----------|--------|-------------|
| **Auth** | `login(token)` | Persist and verify token |
| | `logout()` | Clear stored credentials |
| | `whoami()` | Get current user info |
| **Repo** | `create_repo(repo_id, repo_type, ...)` | Create a repository |
| | `get_repo(repo_id, repo_type)` | Get repository metadata |
| | `get_model(repo_id)` / `model_info(repo_id)` | Model detail, including zone fields |
| | `get_dataset(repo_id)` / `dataset_info(repo_id)` | Dataset detail, including science fields |
| | `list_repos(repo_type, ...)` | Paginated listing (`model`, `dataset`, `studio`, `skill`, `mcp`) |
| | `delete_repo(repo_id, repo_type)` | Delete a repository *(needs deletion permission — see note below)* |
| | `repo_exists(repo_id, repo_type)` | Check existence |
| **Zones** | `set_model_category(repo_id, model_category=...)` | Move a model into `base` / `aigc` / `science` |
| | `update_model_category(repo_id, ...)` | Edit a model's zone fields in place |
| | `set_dataset_category(repo_id, dataset_category=...)` | Move a dataset into `base` / `science` |
| | `update_dataset_category(repo_id, ...)` | Edit a dataset's science fields in place |
| | `list_aigc_model_options()` | AIGC enums (types, architectures, content categories) |
| | `list_science_model_options()` | Science model subject areas |
| | `list_science_dataset_options()` | Science dataset subject areas |
| | `list_model_options()` | Valid model `task` and `license` values |
| **Files** | `upload_file(repo_id, repo_type, local, remote)` | Upload a single file |
| | `upload_folder(repo_id, repo_type, folder, ...)` | Upload a directory |
| | `download_file(repo_id, repo_type, file, ...)` | Download a single file (with retry, resume, offline mode) |
| | `download_repo(repo_id, repo_type, ...)` | Download full snapshot (parallel, file lock, progress callbacks) |
| | `list_repo_files(repo_id, repo_type)` | List files in a repo |
| | `delete_files(repo_id, repo_type, paths)` | Remove files *(cookie-auth only)* |
| **Version** | `list_repo_revisions(repo_id, repo_type)` | List branches and tags |
| | `create_repo_tag(repo_id, repo_type, tag)` | Create a tag |
| **Deploy** | `deploy_repo(repo_id, repo_type)` | Deploy Studio or MCP |
| | `stop_repo(repo_id, repo_type)` | Stop deployment |
| | `get_repo_logs(repo_id, ...)` | Fetch logs |
| | `update_repo_settings(repo_id, repo_type, ...)` | Update settings (`model`, `dataset`, `studio`, `skill`) |
| **Secrets** | `add_secret(repo_id, key, value)` | Add a secret |
| | `list_secrets(repo_id)` | List secret keys (values are never returned) |
| | `update_secret(repo_id, key, value)` | Update a secret |
| | `delete_secret(repo_id, key)` | Delete a secret |
| **Variables** | `add_variable(repo_id, key, value)` | Add a plaintext variable *(value is public)* |
| | `list_variables(repo_id)` | List variables with their values |
| | `update_variable(repo_id, key, value)` | Update a variable |
| | `delete_variable(repo_id, key)` | Delete a variable |
| **Studio resources** | `list_studio_hardware(...)` | Hardware tiers a Studio can run on |
| | `list_studio_base_images()` | Available base images |
| | `list_studio_sdk_versions(...)` | Available SDK versions |
| **MCP** | `list_mcp_servers(...)` | List available MCP servers |
| | `list_operational_mcp_servers()` | List your hosted servers, with live URLs |
| | `get_mcp_server(server_id)` | Get server details |
| | `deploy_mcp_server(server_id)` | Deploy an MCP server |
| | `undeploy_mcp_server(server_id)` | Undeploy an MCP server |
| **Agent-IDP** | `create_agent_identity(payload)` | Register an Agent Ed25519 public key |
| | `get_agent_identity(agent_id)` / `update_agent_identity(...)` / `delete_agent_identity(agent_id)` | Manage identity metadata |
| | `reset_agent_key_pair(agent_id, payload)` / `pause_agent(agent_id, paused=...)` | Rotate a key or control token issuance |
| | `list_user_agent_identities(...)` / `list_agent_token_records(...)` | List identities and non-sensitive issuance records |
| | `issue_agent_token_with_private_key(...)` | Locally sign and exchange a short-lived JWT |
| | `get_agent_id_configuration()` / `get_agent_id_jwks()` | Anonymous OIDC discovery and JWT verification keys |
| **Cache** | `scan_cache(cache_dir)` | Inspect local cache |
| | `clear_cache(cache_dir, ...)` | Free disk space |

> **Deletion restrictions:**
> - `delete_repo` needs repository deletion permission. Insufficient permission is rejected (`10010101003` / `10020301011`); use an authorised token or the [web console](https://modelscope.cn). An admin-level token has been verified to work. The SDK uses the legacy endpoint; the current OpenAPI contract has no repository-deletion route.
> - `delete_files` uses the legacy commit/session path and checks file-deletion permission separately. It does not inherit the OpenAPI file-deletion endpoint's 100-path limit. Editing a tag revision may be rejected by repository policy.

> **Token permission levels:** every write method needs a token issued with
> `write` permission or higher. A rejected write raises `PermissionDeniedError`
> whose `suggestion` names the required level; an exhausted quota raises
> `QuotaExceededError` instead. See [Token permission levels](#token-permission-levels).

</details>

---

## Ecosystem Integration

`modelscope-hub` is the hub connectivity layer for the ModelScope ecosystem:

```
┌────────────────────────────────────────────────┐
│              ModelScope Platform                │
│   modelscope.cn  ·  modelscope.ai              │
│                                                │
│  Models · Datasets · Studios · Skills · MCP    │
└───────────────────┬────────────────────────────┘
                    │  OpenAPI / Legacy API
                    ▼
            ┌───────────────┐
            │ modelscope-hub│  ← this library
            │  SDK  +  CLI  │
            └───┬───────┬───┘
                │       │
        ┌───────┘       └────────┐
        ▼                        ▼
  modelscope framework    your application
  (training · eval)       (inference · deploy)
```

- **Browse & discover** — search 100K+ models and datasets via `list_repos` / `ms-hub repo list`
- **Download & cache** — pull model weights, tokenizer configs, or entire datasets into a managed cache or a local directory; supports offline mode via `local_files_only`
- **Train & fine-tune** — use with the [modelscope](https://github.com/modelscope/modelscope) framework: train locally, then push results back
- **Deploy** — launch a Studio space or MCP server directly from the CLI or SDK
- **Automate** — integrate into CI/CD pipelines with environment-variable auth and `--yes` flags for non-interactive operation

---

## Configuration

Run `ms-hub list --envs` to see all configurable environment variables with their current values.

Token is persisted locally after `ms-hub login` and auto-loaded in subsequent sessions.

<details>
<summary>Environment variables</summary>

**Core:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_API_TOKEN` | — | API authentication token |
| `MODELSCOPE_ENDPOINT` | `https://modelscope.cn` | API endpoint URL |
| `MODELSCOPE_CACHE` | `~/.cache/modelscope` | Local cache directory; takes precedence over the legacy `MS_CACHE_HOME` alias |
| `MODELSCOPE_HOME` | `~/.modelscope` | SDK config directory |
| `MODELSCOPE_PREFER_AI_SITE` | `false` | Prefer `modelscope.ai` over `modelscope.cn` |

**Network:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_API_TIMEOUT` | `60` | HTTP request timeout (seconds) |
| `MODELSCOPE_API_CONNECT_TIMEOUT` | `10` | HTTP connect timeout (seconds) |
| `MODELSCOPE_API_MAX_RETRIES` | `5` | Regular API retries; downloads and file listings use separate retry policies |
| `MODELSCOPE_OPTIONS_CACHE_TTL` | `300` | Seconds to cache the model/dataset enum option endpoints; `0` disables caching |
| `MODELSCOPE_REPO_TREE_PAGE_TIMEOUT_SECONDS` | `15` | Per-page listing timeout (seconds) |
| `MODELSCOPE_REPO_TREE_PAGE_MAX_ATTEMPTS` | `4` | Maximum attempts per listing page, including the initial request |
| `MODELSCOPE_REPO_TREE_PAGE_RETRY_MAX_DELAY_SECONDS` | `8` | Maximum listing retry delay (seconds) |
| `MODELSCOPE_REPO_TREE_LIST_TIMEOUT_SECONDS` | `3600` | Total repository listing time budget (seconds) |

**Download:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS` | `1` | Parallel range-download streams |
| `MODELSCOPE_DOWNLOAD_PARALLEL_THRESHOLD_MB` | `500` | Parallel download threshold (MB) |
| `MODELSCOPE_DOWNLOAD_CHUNK_SIZE_MB` | `1` | Streaming chunk size (MB) |
| `MODELSCOPE_DOWNLOAD_PART_SIZE_MB` | `160` | Parallel range chunk size (MB) |
| `MODELSCOPE_DOWNLOAD_MAX_RETRIES` | `5` | Single-layer transport retries; `0` disables them; integrity retries are separately bounded |
| `MODELSCOPE_DOWNLOAD_TIMEOUT` | `60` | Idle read timeout for streams and range parts, not the whole file (seconds) |
| `MODELSCOPE_DOWNLOAD_TOTAL_TIMEOUT` | `0` | Per-file time budget, including locks, probes, transfers, retries, and validation (seconds); `0` imposes no overall limit |
| `MODELSCOPE_DOWNLOAD_MIN_BYTES_PER_SECOND` | `1024` | Minimum rate per connection (B/s); `0` disables low-speed detection |
| `MODELSCOPE_DOWNLOAD_LOW_SPEED_WINDOW_SECONDS` | `60` | Minimum-rate observation window (seconds) |
| `MODELSCOPE_DOWNLOAD_RETRY_MAX_DELAY_SECONDS` | `60` | Maximum download Retry-After or backoff delay (seconds) |
| `MODELSCOPE_DOWNLOAD_FILE_LOCK_TIMEOUT_SECONDS` | `600` | Maximum wait for another process's file lock (seconds) |
| `MODELSCOPE_DOWNLOAD_FILE_LOCK` | `true` | File lock for multiprocess download safety |
| `MODELSCOPE_DOWNLOAD_INTRA_CLOUD` | `true` | Alibaba cloud intra-cloud acceleration |
| `MODELSCOPE_DOWNLOAD_INTRA_CLOUD_REGION` | (auto) | Override intra-cloud region ID |
| `MODELSCOPE_DOWNLOAD_REGION_PROBE_TIMEOUT_SECONDS` | `1` | Per-hop timeout for the intra-cloud region probe (seconds) |
| `MODELSCOPE_DOWNLOAD_INTER_CLOUD_REGIONS` | | Comma-separated peer regions for cross-region internal acceleration (e.g. `cn-hangzhou,cn-zhangjiakou`) |

**Upload:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_UPLOAD_MAX_CONCURRENT_WORKERS` | `min(8, cpu+4)` | Default parallel worker threads |
| `MODELSCOPE_UPLOAD_CACHE_ENABLED` | `true` | Enable resumable upload cache; only committed files are skipped on a later run |
| `MODELSCOPE_UPLOAD_IGNORE_FILE_PATTERN` | — | File pattern excluded by legacy `push_to_hub` uploads |
| `MODELSCOPE_UPLOAD_MAX_FILE_SIZE_MB` | `102400` | Advisory single-file warning threshold (MB); uploads continue above it |
| `MODELSCOPE_UPLOAD_MAX_FILE_COUNT` | `100000` | Advisory total file-count warning threshold; uploads continue above it |
| `MODELSCOPE_UPLOAD_MAX_FILES_PER_DIRECTORY` | `50000` | Advisory per-directory file-count warning threshold |
| `MODELSCOPE_UPLOAD_NORMAL_FILES_TOTAL_SIZE_MB` | `500` | Advisory total inline-file size warning threshold (MB) |
| `MODELSCOPE_UPLOAD_LFS_FORCE_THRESHOLD` | `64KiB` | Route larger non-metadata files through LFS; accepts byte-unit suffixes |
| `MODELSCOPE_UPLOAD_COMMIT_BATCH_MAX_OPERATIONS` | `256` | Target actions per commit, clamped to the server hard ceiling |
| `MODELSCOPE_UPLOAD_COMMIT_MAX_INLINE_BYTES` | `8MiB` | Estimated commit request-body budget used as the secondary batch constraint |
| `MODELSCOPE_UPLOAD_COMMIT_MAX_ATTEMPTS` | `5` | Maximum attempts for one transient commit failure |
| `MODELSCOPE_UPLOAD_BLOB_CONNECT_TIMEOUT_SECONDS` | `30` | Blob upload connect timeout (seconds) |
| `MODELSCOPE_UPLOAD_BLOB_READ_TIMEOUT_SECONDS` | `3600` | Blob upload read timeout (seconds) |
| `MODELSCOPE_UPLOAD_MULTIPART_MODE` | `auto` | Resumable multipart mode: `off`, `auto`, or `required`; explicit API/CLI options override this value |
| `MODELSCOPE_UPLOAD_MULTIPART_THRESHOLD` | `64MiB` | Minimum eligible repository LFS source size; `0` enables multipart for every non-empty eligible LFS source; does not apply to LoRA weight pre-uploads |
| `MODELSCOPE_UPLOAD_MULTIPART_PART_SIZE` | `0` | Requested part size; `0` uses the server plan |
| `MODELSCOPE_UPLOAD_MULTIPART_TRUSTED_ORIGINS` | — | Comma-separated additional exact HTTPS Mirror origins |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_CONCURRENT_REQUESTS` | `8` | Total multipart and ordinary blob request slots per enabled call |
| `MODELSCOPE_UPLOAD_MULTIPART_PART_WORKERS` | `4` | Maximum concurrent part requests per blob |
| `MODELSCOPE_UPLOAD_MULTIPART_HASH_WORKERS` | `2` | Maximum concurrent multipart source scanners |
| `MODELSCOPE_UPLOAD_MULTIPART_IO_CHUNK_SIZE` | `1MiB` | Multipart source reader and scanner buffer size |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_RESPONSE_BYTES` | `4MiB` | Maximum buffered multipart JSON response size |
| `MODELSCOPE_UPLOAD_MULTIPART_LOCK_TIMEOUT_SECONDS` | `600` | Maximum local multipart state-lock wait (seconds) |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_RECOVERY_ROUNDS` | `3` | Maximum repair rounds per blob |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_RECOVERY_ACTIONS` | `8` | Maximum recovery actions per blob |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_REINITIALIZATIONS` | `1` | Maximum new sessions after the initial init |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_TOKEN_REFRESHES` | `2` | Maximum authenticated token refreshes per blob |
| `MODELSCOPE_UPLOAD_MULTIPART_MAX_RETRY_AFTER_SECONDS` | `60` | Longest multipart Retry-After delay honored (seconds) |
| `MODELSCOPE_UPLOAD_MULTIPART_CONTROL_READ_TIMEOUT_SECONDS` | `300` | Read timeout for multipart init/status/complete requests (seconds); the server allows 240 s |
| `MODELSCOPE_UPLOAD_MULTIPART_COMPLETE_SETTLE_SECONDS` | `15` | Wait between status polls after an uncertain complete outcome (seconds) |
| `MODELSCOPE_UPLOAD_MULTIPART_PURE_PYTHON_MAX_BYTES` | `0` | Optional pure Python size limit; `0` disables it. A positive limit makes `auto` use ordinary blob PUT above that size; `required` only warns |
| `MODELSCOPE_SHA256_LIBCRYPTO_PATH` | — | Absolute path of a libcrypto shared library for the native SHA256 prefix engine; when unset, common system libraries are probed |

Resumable multipart defaults to `auto`. Eligible repository LFS sources at least 64 MiB use multipart; smaller files keep the ordinary path. The repository threshold can be set to `0` and does not apply to LoRA weight pre-uploads from the compat `create_model` / `create_model_tag` AIGC path. Explicit `multipart="off"` or `--multipart off` keeps the legacy behavior. `required` disables capability fallback but still respects the repository size threshold. Every session runs status-first, initializes only on `UPLOAD_NOT_FOUND`, sends only pending or dirty parts, and confirms completion before the existing commit or model/tag creation flow.

The whole-file and part digests use Python's `hashlib`; SHA256 prefix state uses a self-tested native libcrypto engine and falls back to pure Python when unavailable. There is no default pure Python file-size limit; a positive `MODELSCOPE_UPLOAD_MULTIPART_PURE_PYTHON_MAX_BYTES` opts into a performance guard. Pure Python is much slower, so production-sized throughput tests should verify the native engine. `auto` falls back only on `FEATURE_UNAVAILABLE` before multipart work is admitted; repository blobs use ordinary PUT and compat weights use legacy pre-upload. Other errors remain subject to protocol validation and bounded recovery. Service interoperability, full regression, and throughput/RSS validation remain release gates.

For pre-release testing, configure `MODELSCOPE_ENDPOINT=https://pre.modelscope.cn` and `MODELSCOPE_UPLOAD_MULTIPART_TRUSTED_ORIGINS=https://pre-lfs.modelscope.cn` before importing the SDK. Keep the release defaults for the main acceptance run; use `MODELSCOPE_UPLOAD_MULTIPART_THRESHOLD=0` only for an additional all-size LFS coverage run. Trusted origins are exact HTTPS entries, not wildcard domains. These settings select client behavior and do not enable the server-side feature switch.

Capacity thresholds are advisory and emit warnings without blocking upload. Structural errors (invalid paths, missing inputs, changed files) still fail immediately, while the server's per-commit action ceiling is always enforced by splitting. A manual rerun retries every file not marked committed, including files whose previous run ended with a non-retryable error.

**Agent:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_AGENT_ENGINE` | `auto` | Install engine for `ms agent install`: `auto` (local poly-core first, plugin fallback), `poly` (poly-core only), `plugin` (remote plugin only) |
| `MODELSCOPE_AGENT_PLUGIN_REPO` | `modelscope/agent-hub-plugin` | Model repository id (`owner/name`) of the agent plugin; setting it skips poly-core |

**Logging:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELSCOPE_LOG_LEVEL` | `INFO` | SDK log level (`DEBUG`/`INFO`/`WARNING`/`ERROR`) |
| `MODELSCOPE_NO_DEPRECATION_WARNINGS` | — | Suppress deprecation warnings |

**Kernels:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MS_KERNELS_TRUSTED_PUBLISHERS` | — | Comma-separated kernel publishers trusted in addition to the built-in allowlist (see [Load kernels](#load-kernels-modelscope_hubkernels)) |

> Old variable names (e.g. `API_TIMEOUT`, `DOWNLOAD_RETRY_TIMES`, `UPLOAD_USE_CACHE`) are
> deprecated and remain temporarily supported. They emit a `FutureWarning` and will be removed
> in a future version. Run `ms-hub list --envs` to see which deprecated names are active in your
> environment.

</details>

---

## Backward Compatibility

`modelscope-hub` provides a compatibility layer for code written against the old `modelscope.hub` API surface. The old SDK can delegate directly to `modelscope_hub.compat`:

```python
from modelscope_hub.compat import snapshot_download, model_file_download
from modelscope_hub.compat import LegacyHubApi as HubApi
```

All legacy parameter names (`allow_file_pattern`, `ignore_file_pattern`, `cookies`, etc.) are accepted and mapped to the new implementation.

### Behaviour changes when model/dataset writes moved to OpenAPI

Model and dataset creation and settings now use the `/openapi/v1` endpoints.
Inputs those endpoints cannot express keep using the legacy ones, so existing
calls continue to work; three observable differences remain:

| Change | Detail |
|--------|--------|
| Gated repositories in metadata | The historical `Visibility` enum is preserved. New OpenAPI `"gated"` responses map to `Visibility.PRIVATE` with `gated=True`, rather than leaking a raw string as in 0.5.1 against that response. Older payloads without `visibility` could instead be misclassified as PUBLIC from `private: false`; both parsing cases are handled. |
| Default license | When `license` is omitted the Hub applies its own default (`apache-2.0`) instead of the SDK sending `Apache-2.0`. Only affects calls that take the OpenAPI route. |
| `LegacyHubApi.create_dataset(description=...)` | The argument was previously accepted and then dropped; it is now sent. |

Unchanged on purpose:

- **`gated_mode=True` / `gated_mode=False`** keep the exact legacy request
  (`Visibility=PRIVATE` plus `ProtectedMode=1`/`2`), including warn-and-ignore for
  explicit public/internal visibility and implicit private for either boolean
  when visibility is omitted. `ms-hub create --gated/--no-gated` stays unchanged.
- High-level `approval_mode`, `gated`, `visibility="gated"` and string-valued
  `gated_mode` are not supported. The removed request aliases must not leak into
  legacy extra fields. Native OpenAPI payload/response fields remain unchanged.
- `delete_files()` still commits deletions directly, so it keeps glob support
  and has no 100-path ceiling.
- `visibility="internal"`, licenses outside the OpenAPI enum, a `task` on a
  dataset, and extra request fields all still reach the legacy endpoint.
- The AIGC creation path in `modelscope_hub.compat`
  (`create_model(aigc_model=...)`, `create_model_tag(aigc_model=...)`) is
  untouched.

---

## Development

```bash
git clone https://github.com/modelscope/modelscope_hub.git
cd modelscope_hub
make install    # pip install -e ".[dev]"
make test       # unit tests (no network)
make lint       # ruff check
make typecheck  # mypy
```

See `make help` for all available targets.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

## Citation

```bibtex
@Misc{modelscope-hub,
  title = {modelscope-hub: The official Python client to connect with ModelScope Hub.},
  author = {The ModelScope Team},
  howpublished = {\url{https://github.com/modelscope/modelscope_hub}},
  year = {2026}
}
```
