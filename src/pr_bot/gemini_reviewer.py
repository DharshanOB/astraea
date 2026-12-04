"""Vertex AI / Gemini API / OpenCode reviewer grounded in 4-layer compiler & CPG evidence."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from indexer.permission_auditor import verify_helper_classification_ast
from pr_bot.analyzer import PRReviewReport, RepoReviewReport, _sanitize_md_inline
from pr_bot.claim_verifier import extract_ai_inline_comments, verify_review_claims
from pr_bot.prompts import (
    _UNTRUSTED_DATA_RULE,
    DEFAULT_PROMPT_TOKEN_BUDGET,
    _has_frappe_context,
    _sanitize_fenced_text,
    _uses_compiler_lowering,
    build_pr_reply_prompt,
    build_review_prompt,
    build_system_instruction,
)

__all__ = [
    "DEFAULT_PROMPT_TOKEN_BUDGET",
    "build_pr_reply_prompt",
    "build_review_prompt",
    "build_system_instruction",
    "classify_custom_guard_helpers",
    "extract_ai_inline_comments",
    "generate_pr_reply",
    "generate_vertex_gemini_review",
    "has_ai_credentials",
    "verify_review_claims",
]


_CONSUMER_OAUTH_PROJECTS: frozenset[str] = frozenset({"aicode-consumers"})


def _resolve_cli_binary(
    env_var: str,
    binary_name: str,
    fallback_paths: tuple[Path, ...],
) -> str | None:
    """Locate a CLI executable from env override, PATH, or standard install locations."""
    override = os.environ.get(env_var, "").strip()
    if override:
        override_path = Path(override).expanduser()
        if override_path.is_file() and os.access(override_path, os.X_OK):
            return str(override_path)
        found_override = shutil.which(override)
        if found_override is not None:
            return found_override
    found = shutil.which(binary_name)
    if found is not None:
        return found
    for candidate in fallback_paths:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _resolve_agy_binary() -> str | None:
    """Locate the Antigravity CLI (`agy`) executable if installed."""
    return _resolve_cli_binary(
        "AGY_BIN",
        "agy",
        (Path.home() / ".local" / "bin" / "agy",),
    )


def _resolve_opencode_binary() -> str | None:
    """Locate the OpenCode CLI (`opencode`) executable if installed."""
    return _resolve_cli_binary(
        "OPENCODE_BIN",
        "opencode",
        (
            Path.home() / ".opencode" / "bin" / "opencode",
            Path.home() / ".local" / "bin" / "opencode",
        ),
    )


def _default_agy_token_path() -> Path:
    """Return the Antigravity ACP token path (honoring `AGY_TOKEN_PATH` override)."""
    override = os.environ.get("AGY_TOKEN_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gemini" / "antigravity-acp" / "acp_token.json"


def _read_adc_project(creds_path: str) -> tuple[str | None, bool]:
    """Read `project_id` / `quota_project_id` from a JSON credentials file."""
    if not creds_path or not os.path.isfile(creds_path):
        return None, False
    try:
        with open(creds_path, encoding="utf-8") as fh:
            cdata = json.load(fh)
    except Exception:
        return None, False
    if not isinstance(cdata, dict):
        return None, False
    raw_proj = cdata.get("project_id") or cdata.get("quota_project_id")
    proj_str = str(raw_proj).strip() if raw_proj else ""
    if not proj_str:
        return None, False
    return proj_str, proj_str in _CONSUMER_OAUTH_PROJECTS


def _has_antigravity_cli_auth() -> bool:
    """Return True when `agy` CLI is installed and has a session token or explicit opt-in."""
    if _resolve_agy_binary() is None:
        return False
    if os.environ.get("ASTRAEA_USE_AGY_CLI", "").lower() in {"1", "true", "yes"}:
        return True
    return _default_agy_token_path().is_file()


def _resolved_gcp_project(project: str | None = None) -> tuple[str | None, bool]:
    """Resolve GCP project ID and whether it is a consumer OAuth project."""
    explicit = (
        project
        or os.environ.get("GCP_PROJECT_ID")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("CLOUDSDK_CORE_PROJECT")
    )
    if explicit and str(explicit).strip():
        proj = str(explicit).strip()
        return proj, proj in _CONSUMER_OAUTH_PROJECTS
    return _read_adc_project(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", ""))


_DEFAULT_OPENCODE_BASE_URL = "https://opencode.ai/inference"
_DEFAULT_OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go"
_OPENCODE_USER_AGENT = "astraea-review/0.1"
_CONSUMER_OAUTH_ERROR = (
    "Antigravity consumer OAuth token (aicode-consumers) cannot call Vertex AI directly; "
    "install the 'agy' CLI or provide GEMINI_API_KEY or a GCP --vertex-project."
)


def _resolved_explicit_api_key(api_key: str | None = None) -> str | None:
    """Return an explicitly passed API key argument if non-empty."""
    stripped = str(api_key).strip() if api_key else ""
    return stripped or None


def _resolved_env_api_key() -> str | None:
    """Return a Vertex or Gemini Developer API key from environment variables."""
    raw = (
        os.environ.get("VERTEX_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    stripped = str(raw).strip() if raw else ""
    return stripped or None


def _resolved_opencode_api_key() -> str | None:
    """Return `OPENCODE_API_KEY` from the environment when set and non-empty."""
    raw = os.environ.get("OPENCODE_API_KEY", "").strip()
    return raw or None


def _is_opencode_free_model(model: str) -> bool:
    """Return True when `model` names an OpenCode free-tier model."""
    bare = model.strip().lower()
    for prefix in ("opencode-go/", "opencode/"):
        if bare.startswith(prefix):
            bare = bare[len(prefix) :]
            break
    return bare == "big-pickle" or bare.endswith("-free")


def _has_opencode_cli_auth() -> bool:
    """Return True when `opencode` CLI is installed with `OPENCODE_API_KEY` or explicit opt-in."""
    if _resolve_opencode_binary() is None:
        return False
    if os.environ.get("ASTRAEA_USE_OPENCODE_CLI", "").lower() in {"1", "true", "yes"}:
        return True
    return _resolved_opencode_api_key() is not None


def _resolve_opencode_google_base_url(model: str | None = None) -> str:
    """Resolve the OpenCode Console/Go Gemini-compatible base URL (without `/v1beta`)."""
    raw = os.environ.get("OPENCODE_BASE_URL", "").strip().rstrip("/")
    if not raw:
        if model and model.strip().startswith("opencode-go/"):
            raw = _DEFAULT_OPENCODE_GO_BASE_URL
        else:
            raw = _DEFAULT_OPENCODE_BASE_URL
    if raw.endswith("/v1beta"):
        raw = raw[: -len("/v1beta")].rstrip("/")
    if not raw.endswith("/google"):
        raw = f"{raw}/google"
    return raw


def _opencode_session_id() -> str:
    """Build a stable session identifier for OpenCode routing and prompt caching."""
    explicit = os.environ.get("OPENCODE_SESSION_ID", "").strip()
    if explicit:
        return explicit
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
    if run_id:
        attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1").strip() or "1"
        return f"ses_astraea_{run_id}_{attempt}"
    return f"ses_astraea_{os.getpid()}"


def _should_use_opencode(
    project: str | None = None,
    api_key: str | None = None,
) -> bool:
    """Return True when calls should route through OpenCode Console inference."""
    if _resolved_explicit_api_key(api_key):
        return False
    explicit_proj = str(project).strip() if project else ""
    if explicit_proj and explicit_proj not in _CONSUMER_OAUTH_PROJECTS:
        return False
    return _resolved_opencode_api_key() is not None


def _should_use_opencode_cli(
    *,
    model: str,
    project: str | None = None,
    api_key: str | None = None,
) -> bool:
    """Return True when OpenCode calls should execute via the `opencode` CLI."""
    if _resolved_explicit_api_key(api_key):
        return False
    explicit_proj = str(project).strip() if project else ""
    if explicit_proj and explicit_proj not in _CONSUMER_OAUTH_PROJECTS:
        return False
    if _resolve_opencode_binary() is None:
        return False
    if os.environ.get("ASTRAEA_USE_OPENCODE_CLI", "").lower() in {"1", "true", "yes"}:
        return True
    # OpenCode blocks HTTP clients on free-tier chat models (403); run them inside `opencode` CLI.
    return _resolved_opencode_api_key() is not None and _is_opencode_free_model(model)


def _normalize_model_name(model: str, *, using_opencode: bool) -> str:
    """Strip an `opencode/` or `opencode-go/` prefix for OpenCode's Gemini endpoint."""
    if using_opencode:
        for prefix in ("opencode-go/", "opencode/"):
            if model.startswith(prefix):
                return model[len(prefix) :]
    return model


def _build_generation_config(
    types_mod: Any,
    *,
    system_instruction: str,
    temperature: float,
    using_opencode: bool,
    effective_model: str,
    response_mime_type: str | None = None,
) -> Any:
    """Construct `GenerateContentConfig`, omitting temperature for OpenCode reasoning models."""
    kwargs: dict[str, Any] = {"system_instruction": system_instruction}
    if response_mime_type is not None:
        kwargs["response_mime_type"] = response_mime_type
    # OpenCode marks non-Gemini-3 / reasoning models as temperature=false; omit custom temp there.
    if not using_opencode or effective_model.startswith("gemini-3"):
        kwargs["temperature"] = temperature
    return types_mod.GenerateContentConfig(**kwargs)


def has_ai_credentials(vertex_project: str | None = None) -> bool:
    """Return True if OpenCode, Gemini, GCP Vertex AI ADC/project, or Antigravity auth exists."""
    if _resolved_opencode_api_key() or _resolved_env_api_key() or _has_opencode_cli_auth():
        return True
    proj, is_consumer = _resolved_gcp_project(vertex_project)
    if proj and not is_consumer:
        return True
    creds_file = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if creds_file and os.path.isfile(creds_file) and not is_consumer:
        return True
    return _has_antigravity_cli_auth()


def _should_use_antigravity_cli(
    project: str | None = None,
    api_key: str | None = None,
) -> bool:
    """Return True when Gemini calls should route through the local `agy` CLI."""
    if (
        _resolved_explicit_api_key(api_key)
        or _should_use_opencode(project=project, api_key=api_key)
        or _resolved_env_api_key()
    ):
        return False
    proj, is_consumer = _resolved_gcp_project(project)
    if proj and not is_consumer:
        return False
    creds_file = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if creds_file and os.path.isfile(creds_file) and not is_consumer:
        return False
    return _has_antigravity_cli_auth()


DEFAULT_HTTP_TIMEOUT_MS = 600_000


def _create_direct_genai_client(
    genai_mod: Any,
    types_mod: Any,
    api_key: str,
    *,
    use_vertex: bool,
    retry_opts: Any,
    http_opts: Any,
) -> Any:
    """Construct a `google.genai.Client` for an explicit or env Gemini/Vertex key."""
    if use_vertex:
        return genai_mod.Client(vertexai=True, api_key=api_key, http_options=http_opts)
    dev_http_opts = types_mod.HttpOptions(
        api_version="v1beta",
        timeout=DEFAULT_HTTP_TIMEOUT_MS,
        retry_options=retry_opts,
    )
    return genai_mod.Client(api_key=api_key, http_options=dev_http_opts)


def _create_genai_client(
    project: str | None = None,
    location: str = "global",
    api_key: str | None = None,
    model: str | None = None,
) -> Any:
    """Create a configured `google.genai.Client` for OpenCode, API key, or Vertex AI."""
    from google import genai
    from google.genai import types

    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
    retry_opts = types.HttpRetryOptions(
        attempts=3,
        initial_delay=1.0,
        max_delay=8.0,
        exp_base=2.0,
        http_status_codes=[500, 502, 503],
    )
    http_opts = types.HttpOptions(timeout=DEFAULT_HTTP_TIMEOUT_MS, retry_options=retry_opts)

    explicit_key = _resolved_explicit_api_key(api_key)
    if explicit_key:
        return _create_direct_genai_client(
            genai,
            types,
            explicit_key,
            use_vertex=use_vertex,
            retry_opts=retry_opts,
            http_opts=http_opts,
        )

    explicit_proj = str(project).strip() if project else ""
    if explicit_proj:
        if explicit_proj in _CONSUMER_OAUTH_PROJECTS:
            raise ValueError(_CONSUMER_OAUTH_ERROR)
        return genai.Client(
            vertexai=True,
            project=explicit_proj,
            location=location,
            http_options=http_opts,
        )

    opencode_key = _resolved_opencode_api_key()
    if opencode_key:
        opencode_http_opts = types.HttpOptions(
            base_url=_resolve_opencode_google_base_url(model=model),
            api_version="v1beta",
            timeout=DEFAULT_HTTP_TIMEOUT_MS,
            retry_options=retry_opts,
            headers={
                "Authorization": f"Bearer {opencode_key}",
                "User-Agent": _OPENCODE_USER_AGENT,
                "x-opencode-session": _opencode_session_id(),
            },
        )
        return genai.Client(api_key=opencode_key, http_options=opencode_http_opts)

    env_key = _resolved_env_api_key()
    if env_key:
        return _create_direct_genai_client(
            genai,
            types,
            env_key,
            use_vertex=use_vertex,
            retry_opts=retry_opts,
            http_opts=http_opts,
        )

    resolved_project, is_consumer = _resolved_gcp_project(None)
    if is_consumer:
        raise ValueError(_CONSUMER_OAUTH_ERROR)
    google_app_creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if resolved_project or (google_app_creds and os.path.isfile(google_app_creds)):
        kwargs: dict[str, Any] = {"vertexai": True, "http_options": http_opts}
        if resolved_project:
            kwargs["project"] = resolved_project
            kwargs["location"] = location
        return genai.Client(**kwargs)

    raise ValueError(
        "Provide either GEMINI_API_KEY/GOOGLE_API_KEY, OPENCODE_API_KEY, or a GCP --vertex-project."
    )


def _format_opencode_cli_model(model: str) -> str:
    """Ensure `provider/model` format required by `opencode run --model`."""
    cleaned = model.strip()
    if not cleaned:
        return "opencode/big-pickle"
    if "/" not in cleaned:
        return f"opencode/{cleaned}"
    return cleaned


def _generate_with_opencode_cli(
    prompt: str,
    system_instruction: str,
    model: str | None = None,
    timeout_seconds: int = 300,
) -> str:
    """Invoke `opencode run --standalone --format json` in an isolated tool-free sandbox."""
    opencode_bin = _resolve_opencode_binary()
    if opencode_bin is None:
        raise RuntimeError("OpenCode CLI ('opencode') executable not found.")

    cli_model = _format_opencode_cli_model(model or "opencode/big-pickle")
    combined = (
        f"{system_instruction}\n\n"
        "IMPORTANT: Do NOT invoke tools, run commands, or read/modify files. "
        "Base your answer strictly on the embedded context below.\n\n"
        f"{prompt}"
    )

    with tempfile.TemporaryDirectory(prefix="astraea-opencode-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg_dir = tmp_path / "xdg_config" / "opencode"
        data_dir = tmp_path / "xdg_data"
        state_dir = tmp_path / "xdg_state"
        work_dir = tmp_path / "work"
        for d in (cfg_dir, data_dir, state_dir, work_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
        }
        if _resolved_opencode_api_key():
            # Allow opencode-go/<model> (including Go free models) to use OIDC OPENCODE_API_KEY.
            cfg["providers"] = {"opencode-go": {"env": ["OPENCODE_API_KEY"]}}
        (cfg_dir / "opencode.json").write_text(json.dumps(cfg), encoding="utf-8")

        env = dict(os.environ)
        env["HOME"] = tmp_dir
        env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg_config")
        env["XDG_DATA_HOME"] = str(data_dir)
        env["XDG_STATE_HOME"] = str(state_dir)
        env["OPENCODE_DB"] = ":memory:"

        cmd = [
            opencode_bin,
            "run",
            "--standalone",
            "--format",
            "json",
            "--model",
            cli_model,
        ]
        proc = subprocess.run(
            cmd,
            input=combined,
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 30,
            check=False,
            shell=False,
        )

    text_parts: list[str] = []
    errors: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        ev_type = obj.get("type")
        if ev_type == "text":
            part = obj.get("part")
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        elif ev_type == "error":
            err = obj.get("error")
            if isinstance(err, dict):
                errors.append(str(err.get("message") or err.get("type") or err))
            else:
                errors.append(str(err))

    if errors:
        raise RuntimeError(f"OpenCode CLI failed: {'; '.join(errors)}")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(
            f"OpenCode CLI exited with code {proc.returncode}: {detail[:500]}"
        )
    return "\n".join(p for p in text_parts if p).strip()


def _generate_with_antigravity_cli(
    prompt: str,
    system_instruction: str,
    model: str | None = None,
    timeout_seconds: int = 300,
    json_schema: str | None = None,
) -> str:
    """Invoke Antigravity CLI (`agy`) in headless stream-json mode via stdin."""
    agy_bin = _resolve_agy_binary()
    if agy_bin is None:
        raise RuntimeError("Antigravity CLI ('agy') executable not found.")

    cmd: list[str] = [
        agy_bin,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--print-timeout",
        f"{timeout_seconds}s",
    ]
    if model:
        cmd.extend(["--model", model])
    if json_schema:
        cmd.extend(["--json-schema", json_schema])

    combined = (
        f"{system_instruction}\n\n"
        "IMPORTANT: Do NOT invoke tools, run commands, or read/modify files. "
        "Base your answer strictly on the embedded context below.\n\n"
        f"{prompt}"
    )
    stdin_payload = json.dumps({"event": "user", "message": {"content": combined}}) + "\n"
    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=timeout_seconds + 30,
        check=False,
        shell=False,
    )

    deltas: list[str] = []
    result_obj: dict[str, Any] | None = None
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        event = obj.get("event")
        if event == "step_update":
            su = obj.get("step_update")
            if isinstance(su, dict):
                delta = su.get("text_delta")
                if isinstance(delta, str):
                    deltas.append(delta)
        elif event == "result":
            res = obj.get("result")
            if isinstance(res, dict):
                result_obj = res
        elif "status" in obj and "response" in obj:
            result_obj = obj

    if result_obj is not None:
        status = str(result_obj.get("status", ""))
        if status == "SUCCESS":
            response_text = str(result_obj.get("response") or "".join(deltas))
            return response_text.strip()
        err_msg = str(result_obj.get("error") or proc.stderr.strip())
        raise RuntimeError(f"Antigravity CLI failed ({status}): {err_msg}")

    if proc.returncode == 0 and deltas:
        return "".join(deltas).strip()
    raise RuntimeError(
        f"Antigravity CLI exited with code {proc.returncode}: {proc.stderr.strip()[:500]}"
    )


_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_IN_LONG_RE = re.compile(r"retry\s+in\s+\d+\s*[hm]", re.IGNORECASE)
_RETRY_DELAY_FIELD_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")
_MAX_RATE_LIMIT_RETRY_DELAY_S = 90.0


def _extract_raw_retry_delay_seconds(msg: str) -> float | None:
    """Extract raw retry delay in seconds from an exception message, if present."""
    match = _RETRY_IN_RE.search(msg) or _RETRY_DELAY_FIELD_RE.search(msg)
    if match is None:
        return None
    return float(match.group(1))


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for short-window 429 rate-limit errors (skipping zero/daily quotas)."""
    msg = str(exc)
    lower_msg = msg.lower()
    if "limit: 0" in lower_msg or "perday" in lower_msg or "per day" in lower_msg:
        return False
    if _RETRY_IN_LONG_RE.search(msg) is not None:
        return False
    raw_delay = _extract_raw_retry_delay_seconds(msg)
    if raw_delay is not None and raw_delay > _MAX_RATE_LIMIT_RETRY_DELAY_S:
        return False
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 429 or status_code == 429:
        return True
    return "429" in msg and (
        "RESOURCE_EXHAUSTED" in msg or "Too Many Requests" in msg or "rate" in lower_msg
    )


def _parse_retry_delay_seconds(exc: Exception, default: float) -> float:
    """Extract server-advised retry delay (plus 1s buffer, clamped to [1, 65]s)."""
    raw_delay = _extract_raw_retry_delay_seconds(str(exc))
    if raw_delay is not None:
        return min(max(raw_delay + 1.0, 1.0), 65.0)
    return min(max(default, 1.0), 65.0)


def _is_deadline_or_timeout_error(exc: Exception) -> bool:
    """Return True for 504 DEADLINE_EXCEEDED or request timeout failures."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 504 or status_code == 504:
        return True
    msg = str(exc).upper()
    return (
        "504" in msg
        or "DEADLINE_EXCEEDED" in msg
        or "GATEWAY TIMEOUT" in msg
        or "TIMED OUT" in msg
        or "TIMEOUT" in type(exc).__name__.upper()
    )


def _is_context_limit_error(exc: Exception) -> bool:
    """Return True when the API rejects the request for exceeding model token limits."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    msg = str(exc).upper()
    if code == 400 or status_code == 400 or "INVALID_ARGUMENT" in msg:
        return any(
            needle in msg
            for needle in (
                "TOKEN",
                "EXCEEDS THE MAXIMUM",
                "CONTEXT LENGTH",
                "TOO LONG",
                "1048576",
            )
        )
    return "INPUT TOKEN COUNT" in msg or "MAXIMUM NUMBER OF TOKENS" in msg


def _generate_content_with_retry(
    client: Any,
    *,
    model: str,
    contents: str,
    config: Any,
    max_retries: int = 2,
) -> Any:
    """Invoke `client.models.generate_content` with retryDelay-aware 429 backoff."""
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            if attempt >= max_retries or not _is_rate_limit_error(exc):
                raise
            delay = _parse_retry_delay_seconds(
                exc,
                default=15.0 if attempt == 0 else 35.0,
            )
            time.sleep(delay)
    raise RuntimeError("Unreachable retry loop exit")


def _generate_text_with_retry(
    client: Any,
    *,
    model: str,
    contents: str,
    config: Any,
    max_retries: int = 2,
) -> str:
    """Stream model output when supported to avoid unary 504 timeouts, with 429 backoff."""
    stream_fn = getattr(client.models, "generate_content_stream", None)
    if not callable(stream_fn):
        resp = _generate_content_with_retry(
            client,
            model=model,
            contents=contents,
            config=config,
            max_retries=max_retries,
        )
        text = getattr(resp, "text", None)
        return str(text).strip() if text else ""

    for attempt in range(max_retries + 1):
        try:
            parts: list[str] = []
            for chunk in stream_fn(model=model, contents=contents, config=config):
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    parts.append(str(chunk_text))
            return "".join(parts).strip()
        except Exception as exc:
            if attempt >= max_retries or not _is_rate_limit_error(exc):
                raise
            delay = _parse_retry_delay_seconds(
                exc,
                default=15.0 if attempt == 0 else 35.0,
            )
            time.sleep(delay)
    raise RuntimeError("Unreachable retry loop exit")


def _extract_json_payload(raw: str) -> Any:
    """Parse JSON from a model response, tolerating markdown fences or surrounding prose."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except ValueError:
                continue
    raise ValueError("No JSON object or array found in response.")


def _index_helper_verdicts(
    parsed: Any,
    batch: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Normalize single-helper, list, or keyed-dict JSON verdicts into a lookup map."""
    indexed: dict[str, dict[str, Any]] = {}
    if isinstance(parsed, dict):
        if len(batch) == 1 and "role" in parsed and not isinstance(parsed["role"], dict):
            indexed[str(batch[0]["content_hash"])] = parsed
            return indexed
        nested = parsed.get("helpers") or parsed.get("results")
        if isinstance(nested, list):
            return _index_helper_verdicts(nested, batch)
        for key, val in parsed.items():
            if isinstance(val, dict):
                indexed[str(key)] = val
        return indexed
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            chash = item.get("content_hash")
            sym = item.get("symbol_name")
            if chash:
                indexed[str(chash)] = item
            if sym:
                indexed[str(sym)] = item
    return indexed


_VALID_HELPER_ROLES = frozenset({"AUTH_GUARD", "SANITIZER", "TAINT_PROPAGATOR", "NEUTRAL"})


def _classify_helper_batch(
    batch: list[dict[str, Any]],
    *,
    use_opencode_cli: bool,
    use_agy: bool,
    using_opencode: bool,
    effective_model: str,
    model: str,
    client: Any,
    types_mod: Any,
    store: Any | None,
) -> dict[str, tuple[str, str]]:
    """Classify a single batch of <=15 helper functions and verify verdicts against AST."""
    helper_schema = {
        "type": "object",
        "properties": {
            "role": {"type": "string"},
            "rationale": {"type": "string"},
        },
        "required": ["role", "rationale"],
    }
    sys_inst = "Respond strictly with valid JSON." + _UNTRUSTED_DATA_RULE

    if len(batch) == 1:
        helper = batch[0]
        src = _sanitize_fenced_text(str(helper.get("source_text", "")))
        sym = _sanitize_md_inline(helper.get("symbol_name", ""))
        prompt = (
            f"Classify Python/Frappe helper `{sym}` into EXACTLY ONE role: "
            "AUTH_GUARD (enforces auth/HMAC/role checks or aborts on failure), "
            "SANITIZER (validates/restricts types or escapes inputs), "
            "TAINT_PROPAGATOR (passes caller data to sinks), or NEUTRAL.\n"
            f'Reply with JSON `{{"role": "...", "rationale": "..."}}` only.\n```\n{src}\n```'
        )
        schema_str = json.dumps(helper_schema)
    else:
        entries: list[str] = []
        for idx, helper in enumerate(batch, start=1):
            chash = str(helper["content_hash"])
            src = _sanitize_fenced_text(str(helper.get("source_text", "")))
            sym = _sanitize_md_inline(helper.get("symbol_name", ""))
            entries.append(
                f"### Helper {idx}: id=`{chash}` symbol=`{sym}`\n```\n{src}\n```"
            )
        joined_entries = "\n\n".join(entries)
        prompt = (
            "Classify Python/Frappe helper functions below into EXACTLY ONE role each: "
            "AUTH_GUARD (enforces auth/HMAC/role checks or aborts on failure), "
            "SANITIZER (validates/restricts types or escapes inputs), "
            "TAINT_PROPAGATOR (passes caller data to sinks), or NEUTRAL.\n"
            "Reply strictly with a single JSON object mapping each helper's `id` "
            'to `{"role": "...", "rationale": "..."}`.\n\n'
            f"{joined_entries}"
        )
        schema_str = json.dumps(
            {"type": "object", "additionalProperties": helper_schema}
        )

    if use_opencode_cli:
        raw = _generate_with_opencode_cli(
            prompt=prompt,
            system_instruction=sys_inst,
            model=model,
            timeout_seconds=120,
        )
    elif use_agy:
        raw = _generate_with_antigravity_cli(
            prompt=prompt,
            system_instruction=sys_inst,
            model=model,
            timeout_seconds=120,
            json_schema=schema_str,
        )
    else:
        resp = _generate_content_with_retry(
            client,
            model=effective_model,
            contents=prompt,
            config=_build_generation_config(
                types_mod,
                system_instruction=sys_inst,
                temperature=0.0,
                using_opencode=using_opencode,
                effective_model=effective_model,
                response_mime_type="application/json",
            ),
        )
        raw = str(getattr(resp, "text", "") or "").strip()

    parsed_by_key: dict[str, dict[str, Any]] = {}
    try:
        parsed_by_key = _index_helper_verdicts(_extract_json_payload(raw), batch)
    except (ValueError, TypeError):
        parsed_by_key = {}

    batch_out: dict[str, tuple[str, str]] = {}
    for helper in batch:
        chash = str(helper["content_hash"])
        raw_src = str(helper.get("source_text", ""))
        raw_sym = str(helper.get("symbol_name", ""))
        sym = _sanitize_md_inline(raw_sym)
        entry = (
            parsed_by_key.get(chash)
            or parsed_by_key.get(raw_sym)
            or parsed_by_key.get(sym)
            or {}
        )
        cand_role = str(entry.get("role", "NEUTRAL")).upper()
        role = cand_role if cand_role in _VALID_HELPER_ROLES else "NEUTRAL"
        rationale = str(entry.get("rationale", ""))[:200]
        ok, reject_reason = verify_helper_classification_ast(raw_src, role)
        if not ok:
            false_role = role
            role = "NEUTRAL"
            rationale = f"[Rejected false {false_role} claim: {reject_reason}] {rationale}".strip()[
                :240
            ]
        batch_out[chash] = (role, rationale)
        if store is not None:
            store.save_symbol_summary(chash, role, rationale)
    return batch_out


def classify_custom_guard_helpers(
    candidate_helpers: list[dict[str, Any]],
    store: Any | None = None,
    project: str | None = None,
    location: str = "global",
    model: str = "gemini-4-hydrogen",
    api_key: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Bottom-up Stage 4 classifier: summarize & cache custom helpers in batched calls."""
    out: dict[str, tuple[str, str]] = {}
    uncached: list[dict[str, Any]] = []
    seen_uncached: set[str] = set()
    for helper in candidate_helpers:
        chash = str(helper.get("content_hash", ""))
        if not chash:
            continue
        cached = store.get_symbol_summary(chash) if store is not None else None
        if cached is not None:
            out[chash] = cached
        elif chash not in seen_uncached:
            seen_uncached.add(chash)
            uncached.append(helper)

    if not uncached:
        return out

    use_opencode_cli = _should_use_opencode_cli(model=model, project=project, api_key=api_key)
    use_agy = (
        False
        if use_opencode_cli
        else _should_use_antigravity_cli(project=project, api_key=api_key)
    )
    using_opencode = _should_use_opencode(project=project, api_key=api_key)
    effective_model = _normalize_model_name(model, using_opencode=using_opencode)
    client: Any = None
    types_mod: Any = None
    if not use_opencode_cli and not use_agy:
        from google.genai import types

        types_mod = types
        client = _create_genai_client(
            project=project,
            location=location,
            api_key=api_key,
            model=model,
        )

    for start in range(0, len(uncached), 15):
        out.update(
            _classify_helper_batch(
                uncached[start : start + 15],
                use_opencode_cli=use_opencode_cli,
                use_agy=use_agy,
                using_opencode=using_opencode,
                effective_model=effective_model,
                model=model,
                client=client,
                types_mod=types_mod,
                store=store,
            )
        )
    return out


def _prune_guarded_witness_paths(
    report: PRReviewReport | RepoReviewReport,
    candidate_helpers: list[dict[str, Any]],
    verdicts: dict[str, tuple[str, str]],
) -> None:
    """Prune witness paths and escalation findings guarded by verified Stage-4 helpers."""
    guarded_keys: set[tuple[str, str]] = set()
    guarded_bare_syms: set[str] = set()
    for helper in candidate_helpers:
        chash = str(helper.get("content_hash", ""))
        role = verdicts.get(chash, ("NEUTRAL", ""))[0]
        if role in ("AUTH_GUARD", "SANITIZER"):
            h_file = str(helper.get("file_path", ""))
            h_sym = str(helper.get("symbol_name", ""))
            if h_file:
                guarded_keys.add((h_file, h_sym))
            elif h_sym:
                guarded_bare_syms.add(h_sym)

    if not (guarded_keys or guarded_bare_syms) or not getattr(report, "witness_paths", None):
        return

    def _is_guarded_step(step: dict[str, Any]) -> bool:
        s_file = str(step.get("file_path", ""))
        s_sym = str(step.get("symbol_name", ""))
        return (s_file, s_sym) in guarded_keys or s_sym in guarded_bare_syms

    report.witness_paths = [
        wp
        for wp in report.witness_paths
        if not any(_is_guarded_step(s) for s in (wp.get("steps") or [])[1:-1])
    ]
    active_sources = {
        (str(wp.get("source_file", "")), str(wp.get("source_symbol", "")))
        for wp in report.witness_paths
    }
    active_syms = {str(wp.get("source_symbol", "")) for wp in report.witness_paths}
    report.findings = [
        f
        for f in report.findings
        if f.category != "GUEST_PRIVILEGE_ESCALATION"
        or (f.file_path, f.symbol_name) in active_sources
        or (not any(sf for sf, _ in active_sources) and f.symbol_name in active_syms)
    ]


_FALLBACK_COMPACT_PROMPT_TOKENS = 60_000
_logger = logging.getLogger(__name__)


_PROGRESSIVE_FALLBACK_BUDGETS: tuple[int, ...] = (500_000, 200_000, 60_000)


def generate_vertex_gemini_review(
    report: PRReviewReport | RepoReviewReport,
    diff_text: str = "",
    project: str | None = None,
    location: str = "global",
    model: str = "gemini-4-hydrogen",
    api_key: str | None = None,
    max_prompt_tokens: int | None = DEFAULT_PROMPT_TOKEN_BUDGET,
    store: Any | None = None,
) -> str:
    """Call Gemini via API key, OpenCode Console/CLI, Vertex AI, or Antigravity CLI (`agy`)."""
    use_opencode_cli = _should_use_opencode_cli(model=model, project=project, api_key=api_key)
    use_agy = (
        False
        if use_opencode_cli
        else _should_use_antigravity_cli(project=project, api_key=api_key)
    )
    using_opencode = _should_use_opencode(project=project, api_key=api_key)
    effective_model = _normalize_model_name(model, using_opencode=using_opencode)
    client: Any = None
    if not use_opencode_cli and not use_agy:
        client = _create_genai_client(
            project=project,
            location=location,
            api_key=api_key,
            model=model,
        )

    candidate_helpers = getattr(report, "candidate_helpers", None) or []
    if candidate_helpers:
        verdicts = classify_custom_guard_helpers(
            candidate_helpers,
            store=store,
            project=project,
            location=location,
            model=model,
            api_key=api_key,
        )
        _prune_guarded_witness_paths(report, candidate_helpers, verdicts)

    is_pr = hasattr(report, "changed_functions")
    sys_inst = build_system_instruction(
        "pr" if is_pr else "repo",
        has_frappe=_has_frappe_context(report, diff_text),
        has_native_lowering=_uses_compiler_lowering(report, diff_text),
        include_inline_comment_schema=is_pr,
    )

    def _invoke_with_budget(token_budget: int | None) -> str:
        prompt = build_review_prompt(report, diff_text, max_prompt_tokens=token_budget)
        if use_opencode_cli:
            return _generate_with_opencode_cli(
                prompt=prompt,
                system_instruction=sys_inst,
                model=model,
            )
        if use_agy:
            return _generate_with_antigravity_cli(
                prompt=prompt,
                system_instruction=sys_inst,
                model=model,
            )
        from google.genai import types

        return _generate_text_with_retry(
            client,
            model=effective_model,
            contents=prompt,
            config=_build_generation_config(
                types,
                system_instruction=sys_inst,
                temperature=0.2,
                using_opencode=using_opencode,
                effective_model=effective_model,
            ),
        )

    try:
        return _invoke_with_budget(max_prompt_tokens)
    except Exception as exc:
        if not (_is_deadline_or_timeout_error(exc) or _is_context_limit_error(exc)):
            raise
        last_exc: Exception = exc
        for budget in _PROGRESSIVE_FALLBACK_BUDGETS:
            if max_prompt_tokens is not None and int(max_prompt_tokens) <= budget:
                continue
            _logger.warning(
                "Gemini review failed (%s); retrying with compact %d-token context.",
                last_exc,
                budget,
            )
            try:
                return _invoke_with_budget(budget)
            except Exception as retry_exc:
                last_exc = retry_exc
                if not (
                    _is_deadline_or_timeout_error(retry_exc)
                    or _is_context_limit_error(retry_exc)
                ):
                    raise
        raise last_exc from None


def generate_pr_reply(
    question: str,
    diff_text: str = "",
    prior_review: str = "",
    thread_history: list[dict[str, str]] | None = None,
    file_path: str | None = None,
    line: int | None = None,
    diff_hunk: str = "",
    file_snippet: str = "",
    report: PRReviewReport | None = None,
    project: str | None = None,
    location: str = "global",
    model: str = "gemini-4-hydrogen",
    api_key: str | None = None,
    max_prompt_tokens: int | None = DEFAULT_PROMPT_TOKEN_BUDGET,
) -> str:
    """Generate a targeted reply to a PR comment via Gemini API, OpenCode, Vertex AI, or `agy`."""
    prompt = build_pr_reply_prompt(
        question=question,
        diff_text=diff_text,
        prior_review=prior_review,
        thread_history=thread_history,
        file_path=file_path,
        line=line,
        diff_hunk=diff_hunk,
        file_snippet=file_snippet,
        report=report,
        max_prompt_tokens=max_prompt_tokens,
    )
    sys_inst = build_system_instruction(
        "reply",
        has_frappe=_has_frappe_context(report, f"{diff_text}\n{diff_hunk}\n{file_snippet}"),
        has_native_lowering=_uses_compiler_lowering(report, diff_text),
    )
    use_opencode_cli = _should_use_opencode_cli(model=model, project=project, api_key=api_key)
    if use_opencode_cli:
        return _generate_with_opencode_cli(
            prompt=prompt,
            system_instruction=sys_inst,
            model=model,
        )
    use_agy = _should_use_antigravity_cli(project=project, api_key=api_key)
    if use_agy:
        return _generate_with_antigravity_cli(
            prompt=prompt,
            system_instruction=sys_inst,
            model=model,
        )

    from google.genai import types

    using_opencode = _should_use_opencode(project=project, api_key=api_key)
    effective_model = _normalize_model_name(model, using_opencode=using_opencode)
    client = _create_genai_client(
        project=project,
        location=location,
        api_key=api_key,
        model=model,
    )
    return _generate_text_with_retry(
        client,
        model=effective_model,
        contents=prompt,
        config=_build_generation_config(
            types,
            system_instruction=sys_inst,
            temperature=0.2,
            using_opencode=using_opencode,
            effective_model=effective_model,
        ),
    )
