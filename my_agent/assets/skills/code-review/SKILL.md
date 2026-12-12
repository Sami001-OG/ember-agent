---
name: code-review
description: Review code for correctness, security, and maintainability before editing.
---

# Code review workflow

1. Discover: use `glob` and `grep` to map the relevant files. Never guess paths.
2. Read: use `read_file` on the actual files before proposing changes.
3. Check for: bugs, edge cases, injection risks, secret leakage, error handling,
   and unnecessary complexity.
4. Use `todo` to track findings by severity (critical / major / minor).
5. Make minimal fixes with `patch` rather than rewriting whole files.
6. Verify with `terminal` (tests, linters, or a targeted command) and report the
   exact command and its result.
7. Summarize what changed and what remains unresolved.
