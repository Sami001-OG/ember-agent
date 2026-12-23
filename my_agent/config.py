"""Configuration for the agent, loaded from environment variables / .env."""

from __future__ import annotations

import json
import os
from math import isfinite
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

from .model_defaults import DEFAULT_MODEL

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
# Capture the launcher-exported installation directory from the real
# environment BEFORE any `.env` file is loaded, so a workspace `.env`
# cannot redirect which installation `.env` is read. Only an absolute
# path is honoured: a relative one would depend on the caller's cwd.
_install_dir_raw = os.getenv("EMBER_INSTALL_DIR", "").strip()
INSTALL_ROOT: Path | None = (
    Path(_install_dir_raw).resolve()
    if _install_dir_raw and Path(_install_dir_raw).is_absolute()
    else None
)
del _install_dir_raw
# The workspace is the directory the user launched Ember from, not the
# installed package directory. This keeps `pip install .` from editing
# site-packages and loading a site-packages `.env`.
PROJECT_ROOT = Path(os.getenv("EMBER_PROJECT_ROOT") or Path.cwd()).resolve()
DEFAULT_HOOKS_DIR = PROJECT_ROOT / ".agent_hooks"
DEFAULT_MAX_TOKENS = 4096
ANSWER_CONTINUATION_CHAR_LIMIT = 262_144

_loaded_env_files: set[Path] = set()


def _load_env_once(path: Path) -> None:
    """Load ``path`` via python-dotenv at most once.

    Precedence is enforced by call order with ``override=False``:
    real shell environment > project `.env` > installation `.env` >
    bundled/package `.env`. ``load_dotenv`` honours
    ``PYTHON_DOTENV_DISABLED`` and never executes file contents.
    """
    if os.getenv("PYTHON_DOTENV_DISABLED", "").lower() in {"1", "true", "t", "yes", "y"}:
        return
    if not path.is_file():
        return
    resolved = path.resolve()
    if resolved in _loaded_env_files:
        return
    _loaded_env_files.add(resolved)
    load_dotenv(resolved, override=False)


_load_env_once(PROJECT_ROOT / ".env")
if INSTALL_ROOT is not None:
    _load_env_once(INSTALL_ROOT / ".env")
if PACKAGE_ROOT != PROJECT_ROOT and (PACKAGE_ROOT / ".env").is_file():
    _load_env_once(PACKAGE_ROOT / ".env")


def _csv(name: str, default: str = "") -> set[str]:
    return {x.strip() for x in os.getenv(name, default).split(",") if x.strip()}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _path(name: str, default: Path | str) -> Path:
    """Treat an empty environment value as unset, and expand ``~``."""
    raw = os.getenv(name, "").strip()
    return Path(raw or str(default)).expanduser()


@dataclass
class Config:
    # Model: "provider/model". Only the bundled routes (the two NVIDIA NIM
    # models and the free OpenCode Zen DeepSeek 1214) are available without
    # connecting a provider; a provider key is still required. Other routes
    # require an explicit `/connect` or custom endpoint.
    model: str = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    api_key: str | None = os.getenv("LLM_API_KEY") or None
    base_url: str | None = os.getenv("LLM_BASE_URL") or None
    custom_models_file: Path = _path(
        "CUSTOM_MODELS_FILE", PROJECT_ROOT / "custom_models.json").resolve()
    model_cache_ttl: int = _int("MODEL_CACHE_TTL", 3600)
    model_auto_fetch: bool = os.getenv(
        "MODEL_AUTO_FETCH", "1") not in {"0", "false", "no"}
    temperature: float = _float("TEMPERATURE", 0.2)
    reasoning_effort: str = os.getenv("REASONING_EFFORT", "")
    reasoning_effort_auto: bool = os.getenv(
        "REASONING_EFFORT_AUTO", "1") not in {"0", "false", "no"}
    # Opt-in local heuristic: REASONING_EFFORT=adaptive. The default
    # (auto with no level) is provider-managed and sends no local effort.
    reasoning_effort_adaptive: bool = False
    persist_continuations: bool = field(default_factory=lambda: os.getenv(
        "PERSIST_CONTINUATIONS", "1").strip().lower() not in {"0", "false", "no", "off"})
    personality: str = os.getenv("PERSONALITY", "")
    # Let the model name a new session from its first request. The supported
    # entrypoints enable this through load_config; direct Config construction
    # stays opt-in so scripted harnesses do not issue extra provider calls.
    ai_session_names: bool = False
    # Interactive mode: the model, not the harness, chooses its workflow.
    model_led: bool = False
    max_tokens: int | None = _int("MAX_TOKENS", 0) or None
    max_answer_segments: int = _int("MAX_ANSWER_SEGMENTS", 3)
    smooth_stream: bool = os.getenv("SMOOTH_STREAM", "1").lower() not in {"0", "false", "no"}
    max_steps: int = _int("MAX_STEPS", 0)
    step_checkpoint_fraction: float = _float("STEP_CHECKPOINT_FRACTION", 0.8)
    max_repair_attempts: int = _int("MAX_REPAIR_ATTEMPTS", 3)
    repeat_failure_limit: int = _int("REPEAT_FAILURE_LIMIT", 3)
    task_timeout: int = _int("TASK_TIMEOUT", 0)
    # Optional per-turn/session budgets. 0 disables each cap.
    max_turn_tokens: int = _int("MAX_TURN_TOKENS", 0)
    max_turn_cost: float = _float("MAX_TURN_COST", 0.0)
    max_session_cost: float = _float("MAX_SESSION_COST", 0.0)
    unknown_cost_policy: str = field(
        default_factory=lambda: os.getenv("UNKNOWN_COST_POLICY", "stop").lower())
    max_tool_calls: int = _int("MAX_TOOL_CALLS", 0)
    max_tool_calls_per_step: int = _int("MAX_TOOL_CALLS_PER_STEP", 0)
    # 0 keeps sessions forever; positive values prune at entrypoint startup.
    session_retention_days: int = _int("SESSION_RETENTION_DAYS", 0)
    session_max_count: int = _int("SESSION_MAX_COUNT", 0)

    # Model fallback chain: tried in order when the active model errors.
    fallback_models: list[str] = field(default_factory=lambda: [
        x.strip() for x in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if x.strip()
    ])

    # Deferred tool catalog: only DIRECT_TOOLS schemas + control tools are sent.
    tool_catalog_mode: str = os.getenv("TOOL_CATALOG_MODE", "deferred").lower()
    tool_catalog_budget: int = _int("TOOL_CATALOG_BUDGET", 18000)
    mcp_catalog_budget: int = _int("MCP_CATALOG_BUDGET", 4096)
    prompt_cache: bool = os.getenv("PROMPT_CACHE", "1") not in {"0", "false", "no"}
    anthropic_cache_ttl: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_CACHE_TTL", "5m").lower())
    trace_request_cache: bool = os.getenv("TRACE_REQUEST_CACHE", "0") == "1"
    stable_system_prefix: bool = field(
        default_factory=lambda: os.getenv("STABLE_SYSTEM_PREFIX", "1") == "1")
    stable_policy_prefix: bool = field(
        default_factory=lambda: os.getenv("STABLE_POLICY_PREFIX", "1") == "1")
    anthropic_cache_history: bool = field(
        default_factory=lambda: os.getenv("ANTHROPIC_CACHE_HISTORY", "0") == "1")
    # Legacy route-specific switches remain valid for existing installations.
    tokenrouter_final_tool_cache: bool = os.getenv("TOKENROUTER_FINAL_TOOL_CACHE", "1") == "1"
    # auto: retain schemas only on endpoints with known tool-disable support.
    # always: keep tools with tool_choice=none on any OpenAI-compatible route.
    # never: omit tools on the final request.
    final_tool_cache: str = os.getenv("FINAL_TOOL_CACHE", "auto").lower()
    tokenrouter_stable_system_prefix: bool = field(
        default_factory=lambda: os.getenv("TOKENROUTER_STABLE_SYSTEM_PREFIX", "1") == "1")
    tokenrouter_stable_policy_prefix: bool = field(
        default_factory=lambda: os.getenv("TOKENROUTER_STABLE_POLICY_PREFIX", "1") == "1")
    stable_workspace_context: bool = field(
        default_factory=lambda: os.getenv("STABLE_WORKSPACE_CONTEXT", "1") == "1")
    prompt_cache_key: str = os.getenv("PROMPT_CACHE_KEY", "")
    llm_transport: str = field(
        default_factory=lambda: os.getenv("LLM_TRANSPORT", "auto").strip().lower())
    responses_cache_mode: str = field(
        default_factory=lambda: os.getenv(
            "RESPONSES_CACHE_MODE", "implicit").strip().lower())
    responses_cache_ttl: str = field(
        default_factory=lambda: os.getenv(
            "RESPONSES_CACHE_TTL", "30m").strip().lower())
    responses_cache_retention: str = field(
        default_factory=lambda: os.getenv(
            "RESPONSES_CACHE_RETENTION", "").strip().lower())
    responses_previous_response: bool = field(default_factory=lambda: os.getenv(
        "RESPONSES_PREVIOUS_RESPONSE", "0").strip().lower() in {"1", "true", "yes", "on"})
    responses_diagnostics: bool = field(default_factory=lambda: os.getenv(
        "RESPONSES_DIAGNOSTICS", "1").strip().lower() not in {"0", "false", "no", "off"})
    cache_warming: bool = field(default_factory=lambda: os.getenv(
        "CACHE_WARMING", "0").strip().lower() in {"1", "true", "yes", "on"})
    cache_aware_compaction: bool = field(default_factory=lambda: os.getenv(
        "CACHE_AWARE_COMPACTION", "0").strip().lower() in {"1", "true", "yes", "on"})
    compact_prompt_metadata: bool = field(
        default_factory=lambda: os.getenv("COMPACT_PROMPT_METADATA", "0") == "1")
    compact_report_metadata: bool = field(
        default_factory=lambda: os.getenv("COMPACT_REPORT_METADATA", "0") == "1")
    compact_read_numbers: bool = field(
        default_factory=lambda: os.getenv("COMPACT_READ_NUMBERS", "0") == "1")
    compact_task_context: bool = field(
        default_factory=lambda: os.getenv("COMPACT_TASK_CONTEXT", "0") == "1")
    # Keep the system message byte-stable on OpenAI-compatible routes by
    # carrying volatile harness context in the current user turn.
    cache_aligned_context: bool = field(
        default_factory=lambda: os.getenv("CACHE_ALIGNED_CONTEXT", "0") == "1")
    preload_workspace_map: bool = field(
        default_factory=lambda: os.getenv("PRELOAD_WORKSPACE_MAP", "1") == "1")

    # Context economics -----------------------------------------------------
    compression_threshold: float = _float("COMPRESSION_THRESHOLD", 0.5)
    hygiene_threshold: float = _float("HYGIENE_THRESHOLD", 0.85)
    worker_max: int = _int("WORKER_MAX", 4)
    worker_pending: int = _int("WORKER_PENDING", 128)
    worker_timeout: int = _int("WORKER_TIMEOUT", 120)

    # Verify-after-edit loop. Empty command = auto-detect from the workspace.
    # Merged-harness subsystems
    goals_file: Path = _path(
        "AGENT_GOALS_FILE",
        _path("AGENT_SESSION_DIR", PROJECT_ROOT / ".sessions") / ".agent_goals.json",
    ).resolve()
    permissions_file: Path = _path(
        "AGENT_PERMISSIONS_FILE", PROJECT_ROOT / "permissions.json").resolve()
    hooks_dir: Path = _path("AGENT_HOOKS_DIR", DEFAULT_HOOKS_DIR).resolve()
    hooks_enabled: bool = os.getenv("AGENT_ENABLE_HOOKS", "").lower() in {"1", "true", "yes"}
    policies_json: str = os.getenv("AGENT_POLICIES", "")
    danger_patterns: bool = os.getenv("DANGER_PATTERNS", "1") not in {"0", "false", "no"}
    credential_refresh_command: str = os.getenv("CREDENTIAL_REFRESH_COMMAND", "")
    background_tasks: bool = os.getenv("BACKGROUND_TASKS", "1") not in {"0", "false", "no"}
    # One foreground writer per project. Forked read-only work can opt out.
    workspace_lease: bool = os.getenv("WORKSPACE_LEASE", "1") not in {"0", "false", "no"}
    # Background agents wait this long for the workspace before reporting busy.
    workspace_lease_wait: float = _float("WORKSPACE_LEASE_WAIT", 0.0)
    # Internal: subagents/background agents skip parent-process MCP wiring.
    # A real field (not a pinned attribute) so replace()/overridden() keep it.
    _no_mcp: bool = field(default=False, repr=False)

    approval_timeout: int = _int("APPROVAL_TIMEOUT", 300)
    goal_max_turns: int = _int("GOAL_MAX_TURNS", 20)
    checkpoints: bool = os.getenv("CHECKPOINTS", "1") not in {"0", "false", "no"}
    checkpoint_max_files: int = _int("CHECKPOINT_MAX_FILES", 500)
    auto_verify: bool = os.getenv("AUTO_VERIFY", "1") not in {"0", "false", "no"}
    verify_command: str = os.getenv("VERIFY_COMMAND", "")
    verify_timeout: int = _int("VERIFY_TIMEOUT", 180)

    # Permissions: auto | approval | hybrid
    autonomy_mode: str = os.getenv("AUTONOMY_MODE", "hybrid").lower()
    read_only_tools: bool = False
    # Set only by `ember --dangerously-skip-permissions` (never by default).
    dangerously_skip_permissions: bool = False
    auto_approve_tools: set[str] = field(default_factory=lambda: _csv(
        "AUTO_APPROVE_TOOLS",
        "calculator,current_time,read_file,list_directory,glob,grep,web_search,"
        "web_fetch,todo,memory,session_search,clarify,undo",
    ))
    deny_tools: set[str] = field(default_factory=lambda: _csv("DENY_TOOLS"))
    dangerous_tools: set[str] = field(default_factory=lambda: _csv(
        "DANGEROUS_TOOLS", "terminal,execute_code,write_file,patch"
    ))
    shell_allow: list[str] = field(default_factory=lambda: [
        x.strip() for x in os.getenv("SHELL_ALLOW", "").split("|") if x.strip()
    ])

    # Toolsets: comma-separated list, or "all"
    toolsets: set[str] = field(default_factory=lambda: _csv(
        "TOOLSETS", "core,web,intel"
    ) or {"core", "web", "intel"})

    workdir: Path = _path("AGENT_WORKDIR", PROJECT_ROOT).resolve()
    session_dir: Path = _path(
        "AGENT_SESSION_DIR", PROJECT_ROOT / ".sessions").resolve()
    memory_file: Path = _path(
        "AGENT_MEMORY_FILE", PROJECT_ROOT / ".agent_memory.json").resolve()
    formatter: bool = os.getenv("FORMATTER", "1") not in {"0", "false", "no"}
    format_command: str = os.getenv("FORMAT_COMMAND", "")
    shell_timeout: int = _int("SHELL_TIMEOUT", 60)
    shell_timeout_min: int = _int("SHELL_TIMEOUT_MIN", 5)
    shell_timeout_max: int = _int("SHELL_TIMEOUT_MAX", 900)
    shell_timeout_adaptive: bool = os.getenv(
        "SHELL_TIMEOUT_ADAPTIVE", "1") not in {"0", "false", "no"}
    shell_timeout_rules: str = os.getenv("SHELL_TIMEOUT_RULES", "")
    max_output: int = _int("MAX_OUTPUT", 20000)
    compress_tool_output: bool = os.getenv(
        "COMPRESS_TOOL_OUTPUT", "1") not in {"0", "false", "no"}
    structural_shell: bool = os.getenv(
        "STRUCTURAL_SHELL", "1") not in {"0", "false", "no"}
    sandbox: str = os.getenv("SANDBOX", "auto").lower()
    behaviour_probes: bool = os.getenv(
        "BEHAVIOUR_PROBES", "1") not in {"0", "false", "no"}
    adaptive_planning: bool = os.getenv(
        "ADAPTIVE_PLANNING", "1") not in {"0", "false", "no"}
    calibrate_effort: bool = os.getenv(
        "CALIBRATE_EFFORT", "1") not in {"0", "false", "no"}
    tracing: bool = os.getenv("TRACING", "1") not in {"0", "false", "no"}
    compaction_llm_summary: bool = os.getenv(
        "COMPACTION_LLM_SUMMARY", "0") not in {"0", "false", "no"}
    # When LLM summaries are enabled, append the summary request to the normal
    # cached prefix instead of sending a separate cold summarizer prompt.
    warm_compaction: bool = os.getenv(
        "WARM_COMPACTION", "0") == "1"
    # Total attempts, not retries after the first. ``None`` is the
    # unconfigured default, resolved in __post_init__ so an explicit
    # LLM_MAX_RETRIES=3 is distinguishable from the shipped default 3.
    llm_max_retries: int | None = None
    llm_max_retries_explicit: bool | None = None
    llm_retry_base: float = _float("LLM_RETRY_BASE", 0.8)
    llm_connect_timeout: float = _float("LLM_CONNECT_TIMEOUT", 20)
    llm_header_timeout: float = _float("LLM_HEADER_TIMEOUT", 180)
    llm_read_timeout: float = _float("LLM_READ_TIMEOUT", 180)
    llm_request_timeout: float = _float("LLM_REQUEST_TIMEOUT", 0)
    llm_timeout_overrides: str = field(
        default_factory=lambda: os.getenv("LLM_TIMEOUT_OVERRIDES", ""))
    variance_alert_sigma: float = _float("VARIANCE_ALERT_SIGMA", 3.0)
    compact_after: int = _int("COMPACT_AFTER", 24)  # message trigger in eager mode
    stream: bool = os.getenv("STREAM", "1") not in {"0", "false", "no"}
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    # Diagnostics are written to a rotating, credential-redacted file (never
    # the terminal). Empty log_file = <session_dir>/logs/ember.log.
    log_file: str = os.getenv("EMBER_LOG_FILE", "")
    log_max_bytes: int = _int("EMBER_LOG_MAX_BYTES", 2_000_000)
    log_backups: int = _int("EMBER_LOG_BACKUPS", 3)
    http_log_level: str = os.getenv("HTTP_LOG_LEVEL", "WARNING").upper()
    activity_bar: bool = os.getenv("EMBER_ACTIVITY_BAR", "1") not in {"0", "false", "no"}
    # Subagent orchestration: lineage-capped fan-out (0 budgets disable).
    subagent_max_concurrency: int = _int("SUBAGENT_MAX_CONCURRENCY", 3)
    subagent_max_depth: int = _int("SUBAGENT_MAX_DEPTH", 1)
    subagent_timeout: int = _int("SUBAGENT_TIMEOUT", 600)
    subagent_token_budget: int = _int("SUBAGENT_TOKEN_BUDGET", 0)
    subagent_cost_budget: float = _float("SUBAGENT_COST_BUDGET", 0.0)
    activity_retention: int = _int("ACTIVITY_RETENTION", 200)
    notify_command: str = os.getenv("EMBER_NOTIFY_COMMAND", "")
    # Agent-interface fields: primary agent name/prompt and per-agent allowlist.
    agent_name: str = os.getenv("EMBER_AGENT", "build").strip().lower() or "build"
    agent_prompt: str = ""
    allowed_tools: set[str] = field(default_factory=set)
    wake_on_subagent: bool = field(default_factory=lambda: os.getenv(
        "EMBER_WAKE_ON_SUBAGENT", "0").strip().lower() in {"1", "true", "yes", "on"})
    reduced_motion: bool = field(default_factory=lambda: os.getenv(
        "EMBER_REDUCED_MOTION", "").strip().lower() in {"1", "true", "yes", "on"}
        or os.getenv("EMBER_ANIMATIONS", "").strip().lower() in {"0", "off", "none", "false"})
    keymap_file: Path = _path(
        "EMBER_KEYMAP_FILE", Path.home() / ".config" / "ember" / "keymap.json")
    statusline: str = os.getenv(
        "EMBER_STATUSLINE", "tokens,percent,cost,mode,branch,sandbox")
    mouse_selection: bool = field(default_factory=lambda: os.getenv(
        "EMBER_MOUSE_SELECTION", "1").strip().lower()
        not in {"0", "false", "no", "off"})
    screen_reader: bool = field(default_factory=lambda: os.getenv(
        "EMBER_SCREEN_READER", "0").strip().lower() in {"1", "true", "yes", "on"})

    # Context window management
    context_window: int = _int("CONTEXT_WINDOW", 0)  # 0 = infer from model
    context_reserve: int = _int("CONTEXT_RESERVE", 4096)  # room for the answer
    context_max_tool_result: int = _int("CONTEXT_MAX_TOOL_RESULT", 6000)
    auto_compact: bool = os.getenv("AUTO_COMPACT", "1") not in {"0", "false", "no"}
    context_overflow: str = field(
        default_factory=lambda: os.getenv("CONTEXT_OVERFLOW", "compact").lower())
    # Cache-first by default: rewriting already-sent history invalidates the
    # provider prefix cache, which costs far more than the tokens it saves.
    # Set EAGER_COMPACT=1 to opt back into per-step history collapsing.
    eager_compact: bool = os.getenv("EAGER_COMPACT", "0") not in {"0", "false", "no"}
    context_dump_dir: Path = _path(
        "CONTEXT_DUMP_DIR", PROJECT_ROOT / ".context_dumps").resolve()

    # Skills (multiple roots, first wins on name conflicts)
    skills_dirs: list[Path] = field(default_factory=lambda: [
        Path(p).expanduser().resolve()
        for p in os.getenv("AGENT_SKILLS_DIR", "").split(os.pathsep) if p.strip()
    ])
    mcp_config: Path = _path("MCP_CONFIG", PROJECT_ROOT / "mcp.json").resolve()

    @property
    def effort_mode(self) -> str:
        """User-selected mode, independent of the level chosen for one adaptive turn."""
        if self.reasoning_effort_auto:
            return "adaptive" if self.reasoning_effort_adaptive else "auto"
        return self.reasoning_effort or "auto"

    def __post_init__(self) -> None:
        raw_retries = os.getenv("LLM_MAX_RETRIES")
        if self.llm_max_retries is None:
            self.llm_max_retries = _int("LLM_MAX_RETRIES", 3)
            if self.llm_max_retries_explicit is None:
                self.llm_max_retries_explicit = bool(
                    raw_retries is not None and raw_retries.strip())
        elif self.llm_max_retries_explicit is None:
            # Direct construction with llm_max_retries=... is explicit, even
            # when the value equals the shipped default 3.
            self.llm_max_retries_explicit = True
        else:
            # dataclasses.replace() copies both fields; keep the original
            # provenance instead of treating a copied value as a new override.
            self.llm_max_retries_explicit = bool(self.llm_max_retries_explicit)
        # Normalize the three reasoning-effort modes. The string value is the
        # most specific signal (it arrives from REASONING_EFFORT), so it wins
        # over the legacy AUTO flag when the two disagree:
        #   ""        -> provider-managed: auto=True, adaptive=False
        #   "adaptive"-> local heuristic:  auto=True, adaptive=True, level=""
        #   "high".. -> manual level:      auto=False, adaptive=False
        # Legacy REASONING_EFFORT_AUTO=0 with a named level therefore stays
        # manual, and a named level alone (AUTO defaulting on) also works.
        # An already-adaptive config whose level was selected by the
        # classifier (effort="low", auto=True, adaptive=True) is preserved
        # verbatim so replace()/for_model() copies do not flip modes.
        effort = str(self.reasoning_effort or "").strip().lower()
        if effort in {"auto", "adaptive"}:
            self.reasoning_effort = ""
            self.reasoning_effort_auto = True
            self.reasoning_effort_adaptive = effort == "adaptive"
        elif getattr(self, "reasoning_effort_adaptive", False):
            # Adaptive is only valid together with auto.
            self.reasoning_effort_auto = True
            self.reasoning_effort = effort
        elif effort:
            self.reasoning_effort = effort
            self.reasoning_effort_auto = False
            self.reasoning_effort_adaptive = False
        else:
            self.reasoning_effort = ""
            self.reasoning_effort_adaptive = False
        if self.sandbox == "bwrap":
            self.sandbox = "required"
        if self.sandbox not in {"auto", "limits", "required", "none"}:
            raise ValueError("SANDBOX must be auto, limits, required or none")
        if self.autonomy_mode not in {"auto", "approval", "hybrid"}:
            raise ValueError(f"Invalid AUTONOMY_MODE: {self.autonomy_mode}")
        if self.max_steps < 0:
            raise ValueError("MAX_STEPS must be nonnegative (0 means unlimited)")
        if not 0 <= self.step_checkpoint_fraction < 1:
            raise ValueError("STEP_CHECKPOINT_FRACTION must be at least 0 and below 1")
        if self.final_tool_cache not in {"auto", "always", "never"}:
            raise ValueError("FINAL_TOOL_CACHE must be auto, always, or never")
        if self.anthropic_cache_ttl not in {"5m", "1h"}:
            raise ValueError("ANTHROPIC_CACHE_TTL must be 5m or 1h")
        self.llm_transport = str(self.llm_transport or "").strip().lower()
        if self.llm_transport not in {"auto", "chat", "responses"}:
            raise ValueError("LLM_TRANSPORT must be auto, chat, or responses")
        self.responses_cache_mode = str(
            self.responses_cache_mode or "").strip().lower()
        if self.responses_cache_mode not in {"implicit", "explicit", "off"}:
            raise ValueError(
                "RESPONSES_CACHE_MODE must be implicit, explicit, or off")
        self.responses_cache_ttl = str(
            self.responses_cache_ttl or "").strip().lower()
        if self.responses_cache_ttl not in {"30m", "12h"}:
            raise ValueError("RESPONSES_CACHE_TTL must be 30m or 12h")
        self.responses_cache_retention = str(
            self.responses_cache_retention or "").strip().lower()
        if self.responses_cache_retention not in {"", "in_memory", "24h"}:
            raise ValueError(
                "RESPONSES_CACHE_RETENTION must be empty, in_memory, or 24h")
        if self.context_overflow not in {"compact", "stop"}:
            raise ValueError("CONTEXT_OVERFLOW must be compact or stop")
        if self.unknown_cost_policy not in {"continue", "stop"}:
            raise ValueError("UNKNOWN_COST_POLICY must be continue or stop")
        if not 1 <= self.subagent_max_concurrency <= 16:
            raise ValueError("SUBAGENT_MAX_CONCURRENCY must be between 1 and 16")
        if not 0 <= self.subagent_max_depth <= 5:
            raise ValueError("SUBAGENT_MAX_DEPTH must be between 0 and 5")
        if self.subagent_timeout < 0 or self.subagent_token_budget < 0 \
                or not isfinite(float(self.subagent_cost_budget)) \
                or self.subagent_cost_budget < 0:
            raise ValueError("SUBAGENT_TIMEOUT, SUBAGENT_TOKEN_BUDGET and "
                             "SUBAGENT_COST_BUDGET must be finite and nonnegative")
        if self.activity_retention < 10:
            raise ValueError("ACTIVITY_RETENTION must be at least 10")
        if self.log_max_bytes < 10_000 or not 0 <= self.log_backups <= 10:
            raise ValueError("EMBER_LOG_MAX_BYTES must be at least 10000 and "
                             "EMBER_LOG_BACKUPS between 0 and 10")
        if self.http_log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("HTTP_LOG_LEVEL must be a logging level name")
        for name, value in (
            ("MAX_TURN_TOKENS", self.max_turn_tokens),
            ("MAX_TURN_COST", self.max_turn_cost),
            ("MAX_SESSION_COST", self.max_session_cost),
            ("MAX_TOOL_CALLS", self.max_tool_calls),
            ("MAX_TOOL_CALLS_PER_STEP", self.max_tool_calls_per_step),
            ("SESSION_RETENTION_DAYS", self.session_retention_days),
            ("SESSION_MAX_COUNT", self.session_max_count),
        ):
            if not isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative (0 disables it)")
        for name, value in (
            ("LLM_CONNECT_TIMEOUT", self.llm_connect_timeout),
            ("LLM_HEADER_TIMEOUT", self.llm_header_timeout),
            ("LLM_READ_TIMEOUT", self.llm_read_timeout),
            ("LLM_REQUEST_TIMEOUT", self.llm_request_timeout),
            ("WORKSPACE_LEASE_WAIT", self.workspace_lease_wait),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative (0 disables it)")
        self._timeout_overrides()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.context_dump_dir.mkdir(parents=True, exist_ok=True)
        # Path tools and checkpoints protect default state names already.
        # Register custom locations so a workspace-local state directory is
        # not treated as editable project content.
        from .safety import register_control_path, register_control_root

        workdir = self.workdir.resolve()
        for path in (self.session_dir, self.context_dump_dir):
            if path.resolve() != workdir:
                register_control_root(path)
        state_env = os.getenv("AGENT_STATE_DIR")
        if state_env:
            state = Path(state_env).expanduser().resolve()
            if state != workdir:
                register_control_root(state)
        for path in (self.memory_file, self.goals_file, self.permissions_file,
                     self.mcp_config, self.custom_models_file):
            register_control_path(path)
        auth = os.getenv("EMBER_AUTH_FILE")
        if auth:
            register_control_path(auth)

    def overridden(
        self,
        *,
        model: str | None = None,
        autonomy_mode: str | None = None,
        max_steps: int | None = None,
        toolsets: set[str] | None = None,
        workdir: Path | None = None,
    ) -> "Config":
        changes: dict[str, object] = {}
        if model:
            changes["model"] = model
        if autonomy_mode:
            if autonomy_mode not in {"auto", "approval", "hybrid"}:
                raise ValueError("autonomy_mode must be auto, approval, or hybrid")
            changes["autonomy_mode"] = autonomy_mode
        if max_steps is not None:
            changes["max_steps"] = max_steps
        if toolsets:
            changes["toolsets"] = toolsets
        if workdir:
            workdir = workdir.resolve()
            workdir.mkdir(parents=True, exist_ok=True)
            changes["workdir"] = workdir
        if self.dangerously_skip_permissions:
            # The explicit CLI flag outranks a mode supplied on the command line.
            changes["autonomy_mode"] = "auto"
        return replace(self, **changes)

    def for_model(self, model: str) -> "Config":
        """Keep per-run endpoint overrides and keys on their original provider."""
        if self.model.partition("/")[0] == model.partition("/")[0]:
            return replace(self, model=model)
        return replace(self, model=model, api_key=None, base_url=None)

    def _timeout_overrides(self) -> dict[str, dict[str, float]]:
        try:
            values = json.loads(self.llm_timeout_overrides or "{}")
            if not isinstance(values, dict):
                raise ValueError
            for model, settings in values.items():
                if not model or not isinstance(settings, dict):
                    raise ValueError
                for key, value in settings.items():
                    if (key not in {"connect", "header", "read", "request"}
                            or type(value) not in {int, float}
                            or not isfinite(value) or value < 0):
                        raise ValueError
            return values
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("LLM_TIMEOUT_OVERRIDES must map exact model IDs to "
                             "finite, nonnegative connect/header/read/request seconds") from exc

    def model_timeouts(self) -> dict[str, float]:
        return {
            "connect": self.llm_connect_timeout, "header": self.llm_header_timeout,
            "read": self.llm_read_timeout, "request": self.llm_request_timeout,
        } | self._timeout_overrides().get(self.model, {})


_STRICT_INTS = (
    "MAX_STEPS", "TASK_TIMEOUT", "MAX_TURN_TOKENS", "MAX_TOOL_CALLS",
    "MAX_TOOL_CALLS_PER_STEP", "SESSION_RETENTION_DAYS", "SESSION_MAX_COUNT",
    "WORKER_MAX", "WORKER_PENDING", "WORKER_TIMEOUT", "SHELL_TIMEOUT",
    "VERIFY_TIMEOUT", "SUBAGENT_MAX_CONCURRENCY", "SUBAGENT_MAX_DEPTH",
    "SUBAGENT_TIMEOUT", "SUBAGENT_TOKEN_BUDGET", "EMBER_LOG_MAX_BYTES",
    "EMBER_LOG_BACKUPS", "ACTIVITY_RETENTION",
)
_STRICT_FLOATS = (
    "MAX_TURN_COST", "MAX_SESSION_COST", "WORKSPACE_LEASE_WAIT",
    "LLM_CONNECT_TIMEOUT", "LLM_HEADER_TIMEOUT", "LLM_READ_TIMEOUT",
    "LLM_REQUEST_TIMEOUT", "SUBAGENT_COST_BUDGET",
)


def environment_errors() -> list[str]:
    """Catch malformed safety limits before a typo silently disables them."""
    errors: list[str] = []
    for name, parse in ((*((item, int) for item in _STRICT_INTS),
                         *((item, float) for item in _STRICT_FLOATS))):
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            value = parse(raw)
        except ValueError:
            errors.append(f"{name} must be a finite nonnegative number")
            continue
        if not isfinite(float(value)) or value < 0:
            errors.append(f"{name} must be a finite nonnegative number")
    return errors


def load_config() -> Config:
    errors = environment_errors()
    if errors:
        raise ValueError("; ".join(errors))
    config = Config()
    # Enabled by default: every real CLI/TUI session gets an AI-assigned name
    # unless the explicit local-title opt-in keeps the deterministic first-prompt
    # title. Legacy AI_SESSION_NAMES remains ignored.
    config.ai_session_names = (
        os.getenv("EMBER_LOCAL_SESSION_TITLES", "").strip() != "1")
    if os.getenv("EMBER_SKIP_PERMISSIONS", "").lower() in {"1", "true", "yes", "on"}:
        config.dangerously_skip_permissions = True
        config.autonomy_mode = "auto"
    return config
