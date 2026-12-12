---
name: bug-report
description: Produce a structured, reproducible bug report
version: 1.0
tags: debugging, docs
args: issue, severity
tools: grep, read_file, terminal
---

# Bug report: {{issue}}

Severity: {{severity:medium}}

1. Reproduce the problem with a minimal command or code snippet.
2. Record the exact command, its exit code, and the full output.
3. Use `grep` and `read_file` to locate the relevant source lines.
4. State the expected behavior and the observed behavior separately.
5. List the environment details (Python version, OS, dependency versions).
6. Suggest a likely root cause, but label it as a hypothesis.
