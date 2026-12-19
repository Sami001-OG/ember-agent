"""Layered, structural command and path policy.

Regexes alone cannot tell `rm -rf ./build` from `rm -rf /build`, or a quoted
`r''m` from a word. This module parses shell structure (segments, redirections,
interpreters) and resolves path arguments against the workspace, so the
decision is based on what the command will do rather than how it is spelled.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

# Commands whose positional arguments are written to / deleted.
WRITE_COMMANDS = {
    "rm", "rmdir", "mv", "cp", "install", "ln", "mkdir", "touch", "truncate",
    "tee", "dd", "chmod", "chown", "chgrp", "sed", "perl", "python", "python3",
    "shred", "unlink", "patch", "tar", "unzip", "rsync",
    # Windows cmd.exe / PowerShell mutation verbs.
    "del", "erase", "rd", "copy", "move", "ren", "rename", "xcopy",
    "robocopy", "format", "set-content", "remove-item", "new-item",
    "out-file", "clear-content", "mklink",
}
# Commands that only read; absolute paths outside the workspace are allowed
# unless they hit a sensitive location.
READ_COMMANDS = {
    "cat", "head", "tail", "less", "more", "grep", "rg", "find", "ls", "wc",
    "file", "stat", "du", "df", "diff", "cmp", "sha256sum", "md5sum", "awk",
    "sort", "uniq", "strings", "xxd", "od", "tree",
}
INTERPRETERS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "python", "python3",
                "perl", "ruby", "node", "php", "pwsh", "powershell",
                "powershell.exe", "cmd", "cmd.exe"}
ESCALATORS = {"sudo", "su", "doas", "pkexec"}
WRAPPERS = {"env", "command", "nice", "nohup", "time", "timeout", "stdbuf",
            "xargs", "busybox", "eval", "exec"}
SENSITIVE = (
    "/etc/shadow", "/etc/sudoers", "/etc/ssh/", "/root/",
    ".ssh/id_", ".aws/credentials", ".gnupg/", ".netrc", ".npmrc",
    ".docker/config.json", ".git-credentials", ".kube/config",
)
_REDIRECT = re.compile(r"(?:^|[\s;|&])(\d?>>?\|?)\s*([^\s;|&]+)")
_SUBST = re.compile(r"\$\(|`|\$\{")
_SAFE_WRITE = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}
_SHELL_INTERPRETERS = {
    "sh", "bash", "zsh", "dash", "ksh", "fish", "cmd", "cmd.exe",
    "pwsh", "powershell", "powershell.exe",
}
_CONTROL_KEYWORDS = {
    "if", "then", "elif", "else", "fi",
    "for", "while", "until", "do", "done",
    "case", "esac", "select", "function", "coproc",
}
_REDIRECT_OPS = {"<", ">", ">>", ">|", "<>", ">&", "<&", "&>", "&>>"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")


_NULL = "\x00"
_BRACE_EXPANSION = re.compile(r"\{[^{}\x00]*(?:,|\.\.)[^{}\x00]*\}")


def _skip_quoted(text: str, index: int) -> int:
    quote = text[index]
    index += 1
    while index < len(text):
        char = text[index]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            index += 2
            continue
        index += 1
        if char == quote:
            break
    return index


def _heredoc_delimiter(text: str, start: int) -> tuple[str, int]:
    """Read a heredoc delimiter word, stripping quotes/escapes."""
    index = start
    while index < len(text) and text[index] in " \t":
        index += 1
    chars: list[str] = []
    while index < len(text):
        char = text[index]
        if char in " \t\r\n;|&<>()":
            break
        if char in "'\"":
            end = _skip_quoted(text, index)
            inner = text[index + 1:end]
            if end > index + 1 and text[end - 1] == char:
                inner = inner[:-1]
            if char == '"':
                inner = re.sub(r"\\(.)", r"\1", inner.replace("\\\n", ""))
            chars.append(inner)
            index = end
        elif char == "\\" and index + 1 < len(text):
            if text[index + 1] != "\n":
                chars.append(text[index + 1])
            index += 2
        else:
            chars.append(char)
            index += 1
    return "".join(chars), index


def _unmodeled_shell_grammar(command: str) -> list[str]:
    """Reject unquoted shell grammar the structural analyser does not model."""
    problems: list[str] = []
    tokens: list[tuple[str, str]] = []
    pending_heredocs: list[tuple[str, bool]] = []
    word: list[str] = []
    index = 0
    length = len(command)

    def problem(message: str) -> None:
        problems.append(f"unmodeled shell grammar: {message}")

    def flush() -> None:
        if word:
            tokens.append(("word", "".join(word)))
            word.clear()

    while index < length:
        char = command[index]
        if char == "\\":
            if index + 1 < length:
                if command[index + 1] != "\n":
                    word.append(_NULL)
                index += 2
            else:
                word.append(_NULL)
                index += 1
            continue
        if char in "'\"":
            # Quoted/escaped characters are masked so they cannot be keywords,
            # shell operators or brace expansions.
            word.append(_NULL)
            index = _skip_quoted(command, index)
            continue
        if char == "#" and not word:
            newline = command.find("\n", index)
            index = length if newline < 0 else newline
            continue
        if char in " \t\r":
            flush()
            index += 1
            continue
        if char == "\n":
            flush()
            tokens.append(("op", "\n"))
            index += 1
            for delimiter, strip_tabs in pending_heredocs:
                while index < length:
                    line_end = command.find("\n", index)
                    line = command[index:] if line_end < 0 else command[index:line_end]
                    index = length if line_end < 0 else line_end + 1
                    if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                        break
            pending_heredocs.clear()
            continue
        if char in "<>" and index + 1 < length and command[index + 1] == "(":
            flush()
            problem("process substitution is not allowed")
            tokens.append(("op", "("))
            index += 2
            continue
        if char in "()":
            flush()
            problem("subshell or parenthesized grouping is not allowed")
            tokens.append(("op", char))
            index += 1
            continue
        if char in "<>":
            if command.startswith("<<<", index):
                flush()
                problem("here-string is not allowed")
                index += 3
                continue
            if command.startswith("<<", index):
                flush()
                strip_tabs = index + 2 < length and command[index + 2] == "-"
                delimiter, index = _heredoc_delimiter(
                    command, index + (3 if strip_tabs else 2))
                if delimiter:
                    pending_heredocs.append((delimiter, strip_tabs))
                else:
                    problem("malformed heredoc is not allowed")
                continue
            if word and all(c.isdigit() for c in word):
                word.clear()  # IO descriptor such as `2>`, not a command.
            else:
                flush()
            pair = command[index:index + 2]
            operator = pair if pair in {">>", ">|", "<>", ">&", "<&"} else char
            tokens.append(("op", operator))
            index += len(operator)
            continue
        if char in "&|;":
            flush()
            if char == ";":
                if any(command.startswith(op, index) for op in (";;&", ";;", ";&")):
                    problem("case terminator is not allowed")
                    index += 3 if command.startswith(";;&", index) else 2
                    continue
                operator = ";"
            elif char == "|":
                operator = "||" if command.startswith("||", index) else "|"
            else:
                operator = next(
                    (op for op in ("&&", "&>>", "&>")
                     if command.startswith(op, index)), "&")
            tokens.append(("op", operator))
            index += len(operator)
            continue
        word.append(char)
        index += 1
    flush()

    command_position = True
    expect_redirect_target = False
    for kind, value in tokens:
        if kind == "op":
            if value in _REDIRECT_OPS:
                expect_redirect_target = True
            else:
                command_position = True
                expect_redirect_target = False
            continue
        if _BRACE_EXPANSION.search(value):
            problem("brace group or brace expansion is not allowed")
        if expect_redirect_target:
            expect_redirect_target = False
            continue
        if not command_position:
            continue
        if value == "time":
            # `time` prefixes a simple or compound command.
            continue
        if value in {"{", "}"}:
            problem("brace group or brace expansion is not allowed")
            command_position = True
            continue
        if value in _CONTROL_KEYWORDS:
            problem(f"control structure '{value}' is not allowed")
            command_position = True
            continue
        if value in {"!", "[["}:
            label = "negation" if value == "!" else "conditional expression"
            problem(f"{label} '{value}' is not allowed")
            command_position = True
            continue
        if _ASSIGNMENT.match(value):
            continue
        command_position = False
    return list(dict.fromkeys(problems))


def denial_code(problems: list[str]) -> str:
    if any("outside" in problem and "workspace" in problem for problem in problems):
        return "workspace_boundary"
    return "execution_policy"


def _segments(command: str) -> list[str]:
    """Split on shell separators while respecting single/double quotes."""
    parts: list[str] = []
    current: list[str] = []
    quote = ""
    index = 0
    while index < len(command):
        char = command[index]
        if quote:
            current.append(char)
            if char == quote and (index == 0 or command[index - 1] != "\\"):
                quote = ""
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            index += 1
            continue
        if char == "\\" and index + 1 < len(command):
            current.append(command[index:index + 2])
            index += 2
            continue
        two = command[index:index + 2]
        if two in {"&&", "||"}:
            parts.append("".join(current))
            current = []
            index += 2
            continue
        if char in {";", "|", "&", "\n"}:
            parts.append("".join(current))
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _tokens(segment: str) -> list[str]:
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        tokens = segment.split()
    if "\\" in segment:
        # POSIX shlex treats backslashes as escapes, which turns a Windows
        # path into one token with the separators removed. Keep a non-POSIX
        # reading too so drive/UNC paths can still be checked.
        try:
            alternate = shlex.split(segment, posix=False)
        except ValueError:
            alternate = []
        for token in alternate:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
                token = token[1:-1]
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def _sensitive(path: Path) -> bool:
    from .safety import is_control

    if is_control(path):
        return True
    text = str(path)
    home = str(Path.home())
    for marker in SENSITIVE:
        if marker in text:
            return True
        if marker.startswith(".") and marker in text.replace(home, "~"):
            return True
    return False


def _check_path(token: str, root: Path, write: bool,
                force: bool = False) -> str:
    value = token
    if "=" in value and not value.startswith(("/", ".", "~")):
        head, tail = value.split("=", 1)
        if head.startswith("-") or head in {"of", "if", "output", "file",
                                            "target", "dest", "path"}:
            value = tail
    if not value or value in _SAFE_WRITE or value.startswith("-"):
        return ""
    if value.startswith("~"):
        return f"home-relative path is outside the workspace: {value}"
    is_windows_path = bool(re.match(r"^[A-Za-z]:[\\/]", value)
                           or value.startswith("\\\\"))
    if is_windows_path:
        if os.name != "nt":
            return f"Windows path cannot be resolved safely: {value}"
        path = Path(value)
        resolved = path.resolve()
        if _sensitive(resolved):
            return f"sensitive path: {value}"
        if write and not _inside(resolved, root):
            return f"write target outside workspace: {value}"
        if not write and not _inside(resolved, root):
            return f"read outside workspace: {value}"
        return ""
    # Expand POSIX and Windows-style variables before deciding whether the
    # target is inside the workspace. An unknown variable is not trusted.
    expanded = os.path.expandvars(value)
    expanded = re.sub(
        r"%([A-Za-z_][A-Za-z0-9_]*)%",
        lambda match: os.environ.get(match.group(1), "\x00"),
        expanded,
    )
    if "\x00" in expanded:
        return f"unresolved environment variable in path: {value}"
    value = expanded
    looks_like_path = ("/" in value or "\\" in value or value.startswith(".")
                       or re.match(r"^[A-Za-z]:", value)
                       or Path(value).suffix in {".py", ".sh", ".json", ".md",
                                                 ".txt", ".log", ".out", ".csv",
                                                 ".yaml", ".yml", ".toml"})
    if not looks_like_path and not force:
        return ""
    path = Path(value.replace("\\", "/"))
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    if _sensitive(resolved):
        return f"sensitive path: {value}"
    if write and not _inside(resolved, root):
        return f"write target outside workspace: {value}"
    if not write and not _inside(resolved, root) and resolved.exists() and not (
            str(resolved).startswith(("/usr/", "/bin/", "/lib/", "/proc/",
                                      "/dev/", "/sys/", "/opt/", "/tmp/"))):
        return f"read outside workspace: {value}"
    return ""


def _analyse_segment(segment: str, root: Path, depth: int = 0,
                     scan_grammar: bool = False) -> list[str]:
    if depth > 2:
        return ["nested interpreter depth exceeded"]
    problems: list[str] = []
    if scan_grammar:
        problems.extend(_unmodeled_shell_grammar(segment))
    if _SUBST.search(segment):
        problems.append("command substitution is not allowed")
    if "\x00" in segment:
        problems.append("null byte in command")
    tokens = _tokens(segment)
    while tokens and re.match(r"^[A-Za-z_]\w*=", tokens[0]):
        tokens = tokens[1:]
    if not tokens:
        return problems
    name = Path(tokens[0]).name
    if name in ESCALATORS:
        problems.append(f"privilege escalation via {name} is not allowed")
    args = tokens[1:]
    if name in WRAPPERS:
        start = None
        for index, token in enumerate(args):
            if (not token.startswith("-")
                    and not re.fullmatch(r"\d+(\.\d+)?[smhd]?", token)
                    and not _ASSIGNMENT.match(token)):
                start = index
                break
        if start is not None:
            tail = args[start:]
            if name == "eval":
                nested = " ".join(tail)
            else:
                # Keep word boundaries so `sh -c '(compound)'` still reaches
                # the nested interpreter as one code argument.
                nested = shlex.join(tail)
            problems.extend(_analyse_segment(
                nested, root, depth + 1, scan_grammar=name == "eval"))
    if name == "cd":
        if not args:
            problems.append("cd without a target is not allowed")
        elif not _inside((root / args[0]).resolve() if not Path(args[0]).is_absolute()
                         else Path(args[0]).resolve(), root):
            problems.append(f"cd outside workspace: {args[0]}")
    code = ""
    if name in INTERPRETERS:
        for position, arg in enumerate(args):
            is_code_flag = arg in {"-c", "/c", "-e", "--eval", "-Command"}
            if name in _SHELL_INTERPRETERS:
                is_code_flag = is_code_flag or bool(
                    re.fullmatch(r"-[A-Za-z]+", arg) and "c" in arg[1:]
                    and name not in {"cmd", "cmd.exe", "pwsh", "powershell",
                                     "powershell.exe"})
            if is_code_flag:
                if position + 1 < len(args):
                    code = args[position + 1]
                break
        if code:
            problems.extend(_analyse_segment(
                code, root, depth + 1,
                scan_grammar=name in _SHELL_INTERPRETERS))
            problems.extend(_scan_python_code(code, root))
    write = name in WRITE_COMMANDS
    # `sed` is a write command only with -i.
    if name == "sed" and not any(arg.startswith("-i") for arg in args):
        write = False
    if name in {"tar", "unzip"}:
        write = any(arg in {"-x", "--extract"} or arg.startswith("-x")
                    for arg in args) or name == "unzip"
    if name in {"python", "python3", "patch", "perl"}:
        write = True
    # Destination-oriented commands: sources may live outside the workspace.
    destination_only = {"cp", "mv", "install", "ln", "rsync", "patch", "tar",
                         "copy", "move", "xcopy", "robocopy", "ren", "rename"}
    target_args = args
    if name in {"del", "erase", "rd", "rmdir", "copy", "move", "ren",
                "rename", "xcopy", "robocopy", "format", "dir"}:
        # cmd.exe options look like absolute POSIX paths (/s, /q, /y).
        target_args = [arg for arg in args
                       if not re.fullmatch(r"/[A-Za-z]+", arg)]
    if name == "ln":
        target_args = args
    elif name in destination_only and name not in {"tar"} and len(target_args) >= 2:
        target_args = target_args[-1:]
    if name in {"dd"}:
        target_args = [arg.split("=", 1)[1] for arg in args
                       if arg.startswith("of=")]
        if not target_args:
            problems.append("dd without an of= target is not allowed")
    for token in target_args:
        problem = _check_path(token, root, write)
        if problem:
            problems.append(problem)
    if name == "find" and "-delete" in args and args:
        problem = _check_path(args[0], root, True)
        if problem:
            problems.append(problem)
    if name == "find" and "-exec" in args:
        position = args.index("-exec")
        nested = []
        for token in args[position + 1:]:
            if token in {";", "+"}:
                break
            nested.append(token)
        if nested:
            problems.extend(_analyse_segment(
                shlex.join(nested), root, depth + 1))
    return problems


_DANGEROUS_CODE = re.compile(
    r"\b(os\.system|os\.popen|os\.exec|subprocess\.|pty\.spawn|"
    r"eval\(|exec\(|__import__\(|ctypes\.|socket\.|urllib\.|"
    r"requests\.|httpx\.|aiohttp\.|pickle\.loads|marshal\.loads|"
    r"os\.chdir\(|os\.path\.expanduser|Path\.home|Path\.expanduser)")


def _scan_python_code(code: str, root: Path) -> list[str]:
    problems: list[str] = []
    if _DANGEROUS_CODE.search(code):
        problems.append("interpreter code uses a dangerous API")
    if re.search(
            r"['\"][^'\"]*(?:\.env|id_rsa|\.ssh|credentials|permissions\.json|"
            r"mcp\.json|\.agent_hooks)", code, re.IGNORECASE):
        problems.append("interpreter code references a protected path")
    if re.search(r"['\"]\.\.?[/\\]", code):
        problems.append("interpreter code references a parent-relative path")
    for match in re.finditer(r"(['\"])(/[^'\"]+)\1", code):
        try:
            Path(match.group(2)).resolve().relative_to(root)
        except (ValueError, OSError):
            problems.append(
                f"absolute path outside workspace: {match.group(2)[:60]}")
    return problems[:3]


def _shell_protected_paths(command: str) -> list[str]:
    """Find protected credential/control paths a shell command would touch."""
    from .safety import is_control, is_sensitive

    problems: list[str] = []
    for segment in _segments(command):
        for token in _tokens(segment):
            value = token.strip()
            if not value:
                continue
            if value.startswith("-"):
                if "=" in value:
                    value = value.split("=", 1)[1]
                else:
                    attached = re.match(r"^-[A-Za-z]{1,4}([./\\~].*)$", value)
                    if not attached:
                        continue
                    value = attached.group(1)
            if value.startswith(("$", "%", "~")):
                pass
            elif "/" not in value and "\\" not in value and "." not in value:
                continue
            if is_sensitive(value):
                problems.append(f"protected credential path: {value[:80]}")
            elif is_control(value):
                parts = {part.casefold() for part in
                         str(value).replace("\\", "/").split("/")}
                # `git` legitimately reads `.git`; file tools still protect it.
                if ".git" not in parts:
                    problems.append(f"protected control path: {value[:80]}")
    return problems[:4]


def analyze(command: str, workdir: Path) -> list[str]:
    """Return structural violations; an empty list means the command is sane."""
    text = str(command or "")
    if not text.strip():
        return ["empty command"]
    root = Path(workdir).resolve()
    problems: list[str] = []
    if re.search(r"(curl|wget)[^|]*\|\s*(sh|bash|zsh|python|perl)", text):
        problems.append("piping a download into an interpreter is not allowed")
    problems.extend(_unmodeled_shell_grammar(text))
    problems.extend(_shell_protected_paths(text))
    for segment in _segments(text):
        problems.extend(_analyse_segment(segment, root))
    if "<<" in text and "\n" in text:
        problems.extend(_scan_python_code(text.split("\n", 1)[1], root))
    for match in _REDIRECT.finditer(text):
        target = match.group(2)
        problem = _check_path(target, root, match.group(1).endswith(">"),
                              force=True)
        if problem:
            problems.append(f"redirection: {problem}")
    # Bound the number of findings; the first few are enough to deny.
    return list(dict.fromkeys(problems))[:8]


_HARMLESS_ENV = ("PATH", "Path", "HOME", "LANG", "LC_ALL", "LC_CTYPE",
                 "TERM", "TMPDIR", "PWD", "SHELL", "USER", "LOGNAME",
                 "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "PYTHONUNBUFFERED",
                 "PYTHONIOENCODING", "PYTHONUTF8", "NODE_PATH", "NPM_CONFIG",
                 "GOPATH", "GOROOT", "CARGO_HOME", "RUSTUP_HOME", "TZ",
                 "ANDROID_DATA", "ANDROID_ROOT", "PREFIX",
                 # Native Windows process startup and command resolution.
                 "SystemRoot", "SYSTEMROOT", "windir", "WINDIR", "COMSPEC",
                 "ComSpec", "PATHEXT", "TEMP", "TMP", "USERPROFILE",
                 "APPDATA", "LOCALAPPDATA", "SystemDrive", "HOMEDRIVE",
                 "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
                 "ProgramData", "ProgramFiles", "ProgramFiles(x86)")
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)",
                          re.IGNORECASE)


def sandbox_env(base: dict[str, str] | None = None,
                allow: tuple[str, ...] = ()) -> dict[str, str]:
    """Construct an allowlisted environment for subprocesses."""
    source = dict(os.environ if base is None else base)
    out = {key: value for key, value in source.items()
           if key in _HARMLESS_ENV or key in allow}
    for key in list(out):
        if _SECRET_NAME.search(key):
            out.pop(key, None)
    return out
