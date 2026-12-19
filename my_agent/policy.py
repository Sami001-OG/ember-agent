"""Permission gate: mode policy + ordered rules + saved approvals + hard policies."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Config
from .dangerous import detect as detect_dangerous
from .safety import hardline, is_control, is_sensitive, split_segments
from .security import analyze as analyze_command
from .security import denial_code
from .tools.common import atomic_write_text, safe_path
from .tools.registry import Tool, ToolContext

AskUser = Callable[[str, list[str] | None], str]
INLINE_REVIEW_CHARS = 6000


@dataclass
class Decision:
    allowed: bool
    args: dict
    reason: str = ""
    always: bool = False
    denial_code: str = "permission"


@dataclass
class Rule:
    action: str
    resource: str
    effect: str


class PolicyGate:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.always_allowed: set[str] = set()
        self.rules: list[Rule] = []
        self.policies: list[Rule] = []
        self.saved: dict[tuple[str, str], str] = {}
        self.load_error = ""
        self.approvals_path = config.session_dir / "approvals.json"
        self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        path = Path(self.config.permissions_file)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.rules = self._parse_rules(data.get("rules") if isinstance(data, dict) else data)
        except FileNotFoundError:
            if path.is_symlink():
                self.load_error = "AGENT_PERMISSIONS_FILE points to a missing file"
        except (OSError, ValueError):
            self.load_error = "AGENT_PERMISSIONS_FILE is unreadable or invalid"
        raw = getattr(self.config, "policies_json", "") or ""
        if raw:
            try:
                self.policies = self._parse_rules(json.loads(raw), hard=True)
            except ValueError:
                self.load_error = "AGENT_POLICIES is invalid"
        try:
            grants = json.loads(self.approvals_path.read_text(encoding="utf-8"))
            if isinstance(grants, dict):
                for key, effect in grants.items():
                    if ":" in key and effect == "allow":
                        action, resource = key.split(":", 1)
                        self.saved[(action, resource)] = effect
        except (OSError, ValueError):
            pass  # Losing a saved grant cannot grant authority.

    @staticmethod
    def _parse_rules(data: object, *, hard: bool = False) -> list[Rule]:
        if not isinstance(data, list):
            raise ValueError("expected a list of rules")
        rules = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("expected a rule object")
            action = item.get("action", "*" if hard else None)
            resource = item.get("resource", "*" if hard else None)
            effect = item.get("effect", "deny" if hard else None)
            if (not isinstance(action, str) or not action.strip()
                    or not isinstance(resource, str) or not resource.strip()
                    or effect not in (("deny",) if hard else ("allow", "ask", "deny"))):
                raise ValueError("invalid permission rule")
            rules.append(Rule(action, resource, effect))
        return rules

    def _save_approval(self, action: str, resource: str) -> None:
        self.saved[(action, resource)] = "allow"
        data = {f"{a}:{r}": effect for (a, r), effect in self.saved.items()}
        self.approvals_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.approvals_path, json.dumps(data, indent=2))

    # ------------------------------------------------------------------ #
    def list_rules(self) -> list[dict[str, str]]:
        """Flatten rules, hard policies and saved grants for the UI."""
        rows: list[dict[str, str]] = []
        for rule in self.rules:
            rows.append({"source": "rule", "action": rule.action,
                         "resource": rule.resource, "effect": rule.effect})
        for policy in self.policies:
            rows.append({"source": "policy", "action": policy.action,
                         "resource": policy.resource, "effect": policy.effect})
        for (action, resource), effect in sorted(self.saved.items()):
            rows.append({"source": "saved", "action": action,
                         "resource": resource, "effect": effect})
        return rows

    def revoke(self, selector: str) -> int:
        """Remove saved grants matching ``action:resource`` or a substring."""
        targets: list[tuple[str, str]] = []
        for key in self.saved:
            joined = f"{key[0]}:{key[1]}"
            if joined == selector or selector in joined or selector == key[1]:
                targets.append(key)
        for key in targets:
            self.saved.pop(key, None)
        if targets:
            self._save_grants()
        return len(targets)

    def _save_grants(self) -> None:
        data = {f"{a}:{r}": effect for (a, r), effect in self.saved.items()}
        self.approvals_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.approvals_path, json.dumps(data, indent=2))

    def diff_preview(self, tool: Tool, args: dict) -> str:
        """Unified diff of a proposed file edit, capped for readability."""
        if tool.name == "apply_patch":
            patch_text = str(args.get("patch_text") or "")
            lines = [line for line in patch_text.splitlines()
                     if line.startswith(("*** Add File:", "*** Update File:",
                                         "*** Delete File:", "+", "-"))]
            return "\n".join(lines[:40])[:3000]
        if tool.name not in {"write_file", "patch", "edit"}:
            return ""
        raw_path = str(args.get("path") or "")
        if not raw_path:
            return ""
        try:
            path = Path(raw_path)
            if not path.is_absolute():
                path = Path(self.config.workdir) / path
            path = path.resolve()
            root = Path(self.config.workdir).resolve()
            if (root not in path.parents or is_control(path) or is_sensitive(path)):
                return ""
            before = ""
            if path.is_file():
                with path.open("r", encoding="utf-8") as stream:
                    before = stream.read(INLINE_REVIEW_CHARS + 1)
                if len(before) > INLINE_REVIEW_CHARS:
                    return ""
        except (OSError, UnicodeDecodeError, ValueError):
            return ""
        after = ""
        for key in ("content", "new", "text", "replacement"):
            if isinstance(args.get(key), str):
                after = args[key]
                break
        if not after and tool.name == "patch":
            after = str(args.get("patch") or "")
        if before == after:
            return ""
        diff = list(difflib.unified_diff(
            before.splitlines(), after.splitlines(),
            fromfile=f"a/{path.name}", tofile=f"b/{path.name}", lineterm=""))
        if len(diff) > 40:
            diff = diff[:40] + [f"... {len(diff) - 40} more diff lines"]
        rendered = "\n".join(diff)
        return rendered[:3000]

    def _matches_resource(self, pattern: str, resource: str) -> bool:
        candidates = {resource, resource.lstrip("./")}
        try:
            base = Path(resource)
            if not base.is_absolute():
                base = Path(self.config.workdir) / base
            resolved = str(base.resolve())
            candidates.add(resolved)
            root = Path(self.config.workdir).resolve()
            candidates.add(str(Path(resolved).relative_to(root)))
        except (ValueError, OSError, TypeError):
            pass
        return any(self._match(pattern, value) for value in candidates)

    @staticmethod
    def _match(pattern: str, value: str) -> bool:
        if pattern == "*":
            return True
        regex = "".join(".*" if ch == "*" else "." if ch == "?" else re.escape(ch)
                        for ch in pattern)
        return re.fullmatch(regex, value, flags=re.IGNORECASE) is not None

    def _resource(self, tool: Tool, args: dict) -> tuple[str, str]:
        if tool.name == "terminal":
            return "shell", str(args.get("command", ""))
        if tool.name in {"write_file", "patch", "edit", "read_file"}:
            return ("edit" if tool.name in {"write_file", "patch", "edit"} else "read"), \
                str(args.get("path", ""))
        if tool.name in {"webfetch", "web_fetch", "http_request"}:
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return "webfetch", digest
        if tool.name == "web_search":
            return "websearch", str(args.get("query", ""))
        if tool.name in {"subagent", "delegate_task", "delegate_tasks"}:
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return "subagent", digest
        if tool.name == "apply_patch":
            digest = hashlib.sha256(str(args.get("patch_text") or "").encode()).hexdigest()[:12]
            return "edit", f"patch:{digest}"
        if tool.name == "process":
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return "process", f"{args.get('action', '')}:{digest}"
        if tool.name == "execute_code":
            digest = hashlib.sha256(str(args.get("code") or "").encode()).hexdigest()[:12]
            return "execute_code", digest
        if tool.name in {"trajectory", "worktree"}:
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return tool.name, digest
        if tool.name.startswith("mcp__") or tool.name.startswith("mcp_"):
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return tool.name, digest
        if tool.name in {"goal", "background", "memory", "todo", "verify"}:
            digest = hashlib.sha256(json.dumps(args, sort_keys=True,
                                               default=str).encode()).hexdigest()[:12]
            return tool.name, digest
        return tool.name, str(args.get("query") or args.get("name") or "*")

    def _rule_targets(self, tool: Tool, args: dict, resource: str) -> list[str]:
        if tool.name != "apply_patch":
            return [resource]
        from .tools.builtin import parse_patch_operations

        text = args.get("patch_text")
        targets = list(dict.fromkeys(
            path for _, path, _, _ in parse_patch_operations(text if isinstance(text, str) else "")
        ))
        if not targets:
            raise ValueError("patch must specify at least one file")
        for path in targets:
            target = safe_path(self.config.workdir, path)
            if is_control(target) or is_sensitive(target):
                raise ValueError(f"protected path: {path}")
        return targets

    def _rule_effects(self, action: str, targets: list[str]) -> list[tuple[str, str | None]]:
        return [(target, next((rule.effect for rule in reversed(self.rules)
                               if self._match(rule.action, action) and
                               self._matches_resource(rule.resource, target)), None))
                for target in targets]

    def _policy_denies(self, action: str, targets: list[str]) -> bool:
        return any(policy.effect == "deny" and self._match(policy.action, action)
                   and any(self._matches_resource(policy.resource, target) for target in targets)
                   for policy in self.policies)

    # ------------------------------------------------------------------ #
    @staticmethod
    def permission_label(tool: Tool) -> str:
        """Plain-language category shown in approval prompts."""
        if tool.name == "terminal":
            return "Run shell command"
        if tool.name == "process":
            return "Manage background process (no kernel isolation)"
        if tool.name == "execute_code":
            return "Execute Python (no kernel isolation)"
        if tool.name == "verify":
            return "Run project checks (may execute project code)"
        if tool.name in {"write_file", "apply_patch"}:
            return "Write files"
        if tool.name in {"patch", "edit"}:
            return "Edit a file"
        if tool.name == "read_file":
            return "Read a file"
        if tool.name in {"webfetch", "web_fetch", "http_request", "web_search"}:
            return "Access the network"
        if tool.name in {"subagent", "delegate_task", "delegate_tasks"}:
            return "Start a subagent"
        if tool.name.startswith(("mcp__", "mcp_")):
            return "Call an MCP tool"
        return f"Use {tool.name}"

    @staticmethod
    def permission_target(tool: Tool, args: dict) -> str:
        for key in ("command", "path", "url", "query", "goal", "name",
                    "patch_text", "code"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())[:180]
        return ""

    def check(self, tool: Tool, args: dict, ctx: ToolContext) -> Decision:
        if self.load_error:
            return Decision(False, args, f"{self.load_error}; correct it and restart Ember")
        if self.config.read_only_tools and not tool.read_only:
            return Decision(False, args, "read-only plan mode")
        if tool.name in {"terminal", "process", "execute_code"}:
            action = str(args.get("action") or "start")
            command = str(args.get("command") or args.get("code") or "")
            shell_command = (
                tool.name == "terminal"
                or (tool.name == "process" and action == "start")
            )
            if shell_command or tool.name == "execute_code":
                blocked = hardline(command)
                if blocked:
                    return Decision(False, args,
                                    f"hardline blocked: {', '.join(blocked)}",
                                    denial_code="execution_policy")
            if (shell_command
                    and getattr(self.config, "structural_shell", True)):
                problems = analyze_command(command, self.config.workdir)
                if problems:
                    return Decision(
                        False, args,
                        "structural policy: " + "; ".join(problems),
                        denial_code=denial_code(problems))
        action, resource = self._resource(tool, args)
        try:
            targets = self._rule_targets(tool, args, resource)
        except (ValueError, OSError, RuntimeError) as exc:
            return Decision(False, args, str(exc))
        if self._policy_denies(action, [resource, *targets]):
            return Decision(False, args, "blocked by policy")
        mode = self.config.autonomy_mode
        if tool.name in self.config.deny_tools:
            return Decision(False, args, f"{tool.name} is in DENY_TOOLS")
        allowed_tools = getattr(self.config, "allowed_tools", None) or ()
        if allowed_tools and tool.name not in allowed_tools:
            return Decision(
                False, args,
                f"{tool.name} is not allowed by this agent's tool policy")

        effects = self._rule_effects(action, targets)
        for target, effect in effects:
            if effect == "deny":
                return Decision(False, args, f"rule denies {action}:{target}")
        requires = any(effect == "ask" or (effect is None and self._mode_requires(tool, mode))
                       for _, effect in effects)
        if getattr(self.config, "dangerously_skip_permissions", False):
            return Decision(True, args,
                            "permissions skipped (--dangerously-skip-permissions)")
        if self.saved.get((action, resource)) == "allow":
            requires = False
        if tool.name == "terminal" and self._shell_allowed(str(args.get("command", ""))):
            requires = False
        if (getattr(self.config, "danger_patterns", True)
                and tool.name in {"terminal", "process"}
                and detect_dangerous(str(args.get("command", "")))):
            # Destructive shell work is never silently auto-approved. In an
            # interactive session this becomes an explicit prompt; without an
            # approval channel it fails closed (unless permissions were
            # deliberately disabled).
            requires = True
        if not requires:
            return Decision(True, args, "policy: auto-approved")
        return self._ask(tool, args, ctx, action, resource)

    def _mode_requires(self, tool: Tool, mode: str) -> bool:
        if mode == "approval":
            return True
        if mode == "hybrid":
            return (tool.name in self.config.dangerous_tools
                    or (not tool.read_only and tool.name not in self.config.auto_approve_tools))
        return mode != "auto"

    def _ask(self, tool: Tool, args: dict, ctx: ToolContext,
             action: str, resource: str) -> Decision:
        ask = ctx.ask_user
        if ask is None:
            return Decision(False, args,
                            "no interactive approval channel; request denied")
        rendered = json.dumps(args, ensure_ascii=False, indent=2)
        prompt = f"Permission: {self.permission_label(tool)}\n"
        prompt += f"Tool: {tool.name} · risk {tool.risk}\n"
        target = self.permission_target(tool, args)
        if target:
            prompt += f"Target: {target}\n"
        preview = self.diff_preview(tool, args) if len(rendered) <= INLINE_REVIEW_CHARS else ""
        prompt += f"Diff preview:\n{preview}\n\n" if preview else "\n"
        prompt += rendered
        try:
            answer = ask(prompt, ["a (approve)", "y (always)", "e (edit)", "d (deny)"])
        except (EOFError, TimeoutError):
            return Decision(False, args, "approval channel closed or timed out")
        answer = (answer or "d").strip()
        if not answer.startswith("{"):
            answer = answer.lower()
        if answer.startswith("{"):
            try:
                edited = json.loads(answer)
            except json.JSONDecodeError:
                return Decision(False, args, "invalid edited arguments")
            problem = self._validate_args(tool, edited) or self._edited_problem(tool, edited)
            if problem:
                return Decision(False, args, problem)
            decision = Decision(True, edited, "user supplied edited arguments")
        elif answer in {"d", "deny", "n", "no"}:
            return Decision(False, args, "denied by user")
        elif answer in {"e", "edit"}:
            try:
                edited = json.loads(ask("Enter edited JSON arguments", None))
            except (json.JSONDecodeError, TypeError, EOFError, TimeoutError):
                return Decision(False, args, "invalid edited arguments")
            problem = self._validate_args(tool, edited) or self._edited_problem(tool, edited)
            if problem:
                return Decision(False, args, problem)
            decision = Decision(True, edited, "user edited arguments")
        elif answer in {"y", "always", "a (always)"}:
            self.always_allowed.add(tool.name)
            self._save_approval(action, resource)
            decision = Decision(True, args, "approved for this resource", always=True)
        elif answer in {"a", "approve", "yes"}:
            decision = Decision(True, args, "approved once")
        else:
            return Decision(False, args, f"unrecognized approval answer: {answer!r}")
        return decision

    @staticmethod
    def _validate_args(tool: Tool, args: dict) -> str:
        if not isinstance(args, dict):
            return "edited arguments must be a JSON object"
        params = tool.parameters or {}
        if not isinstance(params, dict):
            return "invalid tool schema"
        required = params.get("required") or []
        if not isinstance(required, (list, tuple)):
            required = []
        required = [name for name in required if isinstance(name, str)]
        props = params.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        missing = [name for name in required if name not in args]
        if missing:
            return f"missing required arguments: {', '.join(map(str, missing))}"
        checks = {
            "string": lambda value: isinstance(value, str),
            "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
            "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
            "boolean": lambda value: isinstance(value, bool),
            "object": lambda value: isinstance(value, dict),
            "array": lambda value: isinstance(value, list),
        }
        for name, spec in props.items():
            if name not in args:
                continue
            kind = spec.get("type") if isinstance(spec, dict) else None
            expected = checks.get(kind) if isinstance(kind, str) else None
            if expected and not expected(args[name]):
                return f"argument '{name}' must be {kind}"
        return ""

    def _edited_problem(self, tool: Tool, args: dict) -> str:
        action = str(args.get("action") or "start")
        command = str(args.get("command") or args.get("code") or "")
        shell_command = (
            tool.name == "terminal"
            or (tool.name == "process" and action == "start")
        )
        if tool.name in {"terminal", "process", "execute_code"}:
            if shell_command or tool.name == "execute_code":
                blocked = hardline(command)
                if blocked:
                    return f"edited command is hardline-blocked: {', '.join(blocked)}"
            if shell_command and getattr(self.config, "structural_shell", True):
                problems = analyze_command(command, self.config.workdir)
                if problems:
                    return "edited command violates structural policy: " + \
                        "; ".join(problems)
            if (shell_command or tool.name == "execute_code") and detect_dangerous(command):
                return "edited command matches a dangerous pattern"
        path = str(args.get("path") or "")
        if path and is_control(path):
            return "edited arguments target a protected control/state path"
        action, resource = self._resource(tool, args)
        try:
            targets = self._rule_targets(tool, args, resource)
        except (ValueError, OSError, RuntimeError) as exc:
            return str(exc)
        if self._policy_denies(action, [resource, *targets]):
            return "edited arguments are blocked by policy"
        if any(effect == "deny" for _, effect in self._rule_effects(action, targets)):
            return "edited arguments are blocked by an approval rule"
        if tool.name in self.config.deny_tools:
            return f"{tool.name} is denied by configuration"
        allowed_tools = getattr(self.config, "allowed_tools", None) or ()
        if allowed_tools and tool.name not in allowed_tools:
            return f"{tool.name} is not allowed by this agent's tool policy"
        return ""

    def _shell_allowed(self, command: str) -> bool:
        if re.search(r"[<>]|\$\(|`|\n", command):
            return False
        segments = split_segments(command)
        if not segments:
            return False
        for tokens in segments:
            segment = " ".join(tokens)
            matched = False
            for pattern in self.config.shell_allow:
                pattern = pattern.strip()
                if pattern.endswith(" *"):
                    prefix = pattern[:-2].rstrip()
                    if segment == prefix or segment.startswith(prefix + " "):
                        matched = True
                        break
                elif segment == pattern:
                    matched = True
                    break
            if not matched:
                return False
        return True
