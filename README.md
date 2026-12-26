# Ember

![Version](https://img.shields.io/badge/version-0.3.0-blue)
[![CI](https://github.com/Sami001-OG/ember-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Sami001-OG/ember-agent/actions/workflows/ci.yml)

**A coding agent for your terminal.** Explore a repository, review a plan, approve changes and inspect the checks that ran. Keep working in the same session tomorrow, or run a task from a script.

[Install](#install) · [First task](#your-first-task) · [Models](#models-and-credentials) · [Keyboard](#keyboard-and-navigation) · [CLI](#command-line-and-automation) · [Recovery](#sessions-and-recovery) · [Caching](#context-caching-and-cost) · [Extensions](#extensions) · [Troubleshooting](#troubleshooting)

## Install

**One command** — macOS, Linux or Termux:

```sh
curl -fsSL https://raw.githubusercontent.com/Sami001-OG/ember-agent/v0.3.0/install.sh | bash
```

Windows PowerShell:

```powershell
irm https://raw.githubusercontent.com/Sami001-OG/ember-agent/v0.3.0/install.ps1 | iex
```

The installer needs Python 3.11+ (on Termux: `pkg install python`). It fetches the tagged release, falling back to the same tag's archive if Git is unavailable or cloning fails. It creates a per-user virtual environment, adds `ember` to `PATH`, and checks `ember --version`. Open a **new terminal** and continue with [Your first task](#your-first-task).

The launcher loads defaults from `~/.local/share/ember-agent/.env` (`$XDG_DATA_HOME/ember-agent/.env` if set) or `%LOCALAPPDATA%\Programs\EmberAgent\.env` on Windows. Shell variables take precedence over project `.env`, then installation defaults. Reinstalling preserves this file. Use the new release's command to upgrade.

<details>
<summary>Manual installation alternatives</summary>

Create a virtual environment once, outside the project you want Ember to edit.

**macOS, Linux or Termux** (on Termux, install Python with `pkg install python` first):

```sh
python3 -m venv "$HOME/.venvs/ember"
source "$HOME/.venvs/ember/bin/activate"
```

**Windows PowerShell:**

```powershell
py -3 -m venv "$HOME\.venvs\ember"
& "$HOME\.venvs\ember\Scripts\Activate.ps1"
```

**Choose one installation source:**

- **Released build:** Download the `.whl` and `SHA256SUMS` from [Releases](https://github.com/Sami001-OG/ember-agent/releases). In the download folder, compare `sha256sum -c SHA256SUMS` (Linux/Termux), `shasum -a 256 -c SHA256SUMS` (macOS) or `Get-FileHash *.whl` (PowerShell) with the published hash. Install with `python -m pip install ./ember_agent-0.3.0-py3-none-any.whl`, substituting the downloaded filename.
- **Current source:** For everything documented on `main`, including the newest UI and caching controls, use:

```sh
git clone https://github.com/Sami001-OG/ember-agent.git
cd ember-agent
python -m pip install .
```

Check `ember --version`, then change into **your project directory**. The installed `ember` command uses the launch directory as its workspace. The source launchers `./ember`, `ember.cmd` and `.\ember.ps1` change into their own checkout.

In a new terminal, repeat the activation line. If activation is unavailable, use the virtual environment's `bin/ember` or `Scripts\ember.exe` directly.

</details>

## Your first task

Start in a trusted project with a clean Git working tree. `doctor --offline` checks the local setup without testing credentials. You can explore the UI before connecting.

```sh
ember doctor --offline
ember connect nim
ember
```

Enter your own NVIDIA API key at the hidden prompt. Prefer a different provider? Run `ember connect` to list providers, or type `/connect` inside Ember.

Try these **one line at a time** in the interactive terminal:

```text
/plan
Find the entry point and test command. Show where invalid input is handled.
```

Review the answer, then adapt the next request to your project:

```text
/build
Add a regression test for empty input. Fix only that case, run the test, and show the result.
/diff
```

Read each proposed action before approving it. Press **F7** for the last turn's checks and **F8** for verification evidence. A finished response does not imply a passing test. If verification is blocked or missing, ask which command was attempted and what prevented it from running.

## Models and credentials

Only two **model identifiers** are bundled. Model weights, API keys and inference credits are not included. Both use your [NVIDIA API access](https://build.nvidia.com/).

| Model | Select in Ember |
|---|---|
| Nemotron 3.5 Lightning 30B A3B (default) | `/model nim/nvidia/nemotron-3.5-lightning-30b-a3b` |
| Nemotron 3 Ultra 550B A55B | `/model nim/nvidia/nemotron-3-ultra-550b-a55b` |

**Add other models:** Connect the provider first, even if a model appears in a previous session. This also applies to fallbacks. Connecting NVIDIA can discover more NVIDIA models.

```sh
ember connect openai
ember models --refresh
```

Use `ember chat -m PROVIDER/MODEL` with an ID from the results. Inside Ember:

| Command | Purpose |
|---|---|
| `/connect`, `/connect nim` | Pick a provider or open its credential prompt. Paste keys only into the hidden field. |
| `/models`, `/models refresh` | See available models and refresh connected catalogs. |
| `/model`, `/model ultra` | Open the picker or select a unique match. Use the full route to resolve ambiguity. |
| `/model favorite` | Toggle the current favorite. |
| `/effort`, `/effort high` | Choose an effort supported by the selected model. |
| `/disconnect PROVIDER` | Forget the saved connection. Separately remove any key from your shell or `.env` to stop using it. |

**Local inference:** Start an OpenAI-compatible server with a model installed. For example, run `ember connect ollama`, then `ember models` and select the discovered route. Other local integrations include vLLM, LM Studio, llama.cpp and SGLang. Choose a model that supports tool calls for coding tasks.

**Custom APIs:** Use `/connect` → **Custom provider**, or register an endpoint, then fetch its model list. Substitute the server's real URL. The optional key argument below is an environment variable **name**, not a secret.

```sh
ember custom-model add team https://example.org/v1 TEAM_API_KEY --api openai
ember custom-model fetch team
ember models --refresh
ember custom-model list
```

Use `--api anthropic` for a Messages-compatible endpoint. To remove the registration, use `ember custom-model remove team`. A custom name cannot replace a built-in provider. Cloud-only and OAuth login entries may provide setup guidance rather than a native login.

## Keyboard and navigation

Type `/` to browse commands. Search names and descriptions with **Ctrl+P**. Use arrows to select, Enter to confirm and Esc to close. `/help memory` filters help, `/help keys` lists shortcuts, and `/commands` includes project commands.

| Keys | Action |
|---|---|
| Enter · Ctrl+J | Send · insert a line break |
| Alt+↑ / Alt+↓ · Ctrl+S | Browse prompt history · stash or restore a draft |
| Ctrl+P · Ctrl+L · Ctrl+G | Commands · models · agents |
| Ctrl+R · Ctrl+Tab | Choose a session · next session tab |
| Ctrl+O · Ctrl+T | Toggle tool details · thinking display |
| Ctrl+B · F6 | Toggle the sidebar on wide screens · mini mode |
| Page Up / Page Down · Ctrl+F | Scroll · search or advance to the next match |
| F7 · F8 | Last checks · verification evidence |
| Esc · Ctrl+C | Interrupt active work or dismiss a dialog · quit |

Some terminals intercept shortcuts. Use `/sessions`, `/stash`, `/mini`, `/search text` or `/think hide` instead. Set `/theme dark`, `/theme light` or `/theme auto`. `/focus`, `/verbose`, `/footer`, `/statusbar` and `/timestamps` adjust the transcript and status area.

Set `TEXTUAL_ANIMATIONS=none` before starting Ember to keep the welcome flame and running indicator still. Turn timestamps and speed measurements stay in local session records; Ember does not append them to your prompts.

### Who controls reasoning?

`/effort auto` is the default. Ember sends your request without classifying its difficulty or setting a reasoning level. The provider decides how to handle it. Some models still reason on every request, including a greeting.

- `/effort adaptive` opts into Ember's local estimate based on the prompt and, when available, verified outcomes.
- `/effort usage` compares reported reasoning tokens by model and mode across the last 24 turns in this session. Compare similar tasks. A missing or incomplete count is unknown, not zero. If `auto` is using more than you want, try `adaptive` or a lower supported level.
- `/effort` lists available controls for the selected model. Choose a fixed level with, for example, `/effort high`. `/effort none` requests disabled reasoning where supported.
- `/think hide` and `/think show` change what you see. Hiding reasoning does not reduce token use or change the effort setting.

To set a startup preference, use `REASONING_EFFORT=auto`, `adaptive`, or a supported level in `.env`. Leave it blank for the default.

`/effort stats` distinguishes verified runs from total runs. Unknown costs
are shown as a dash. Adaptive mode can lower a medium choice to low only
when comparable history for the task class, size bucket, workspace and model
route shows at least a 10% reduction in cost per success. Low must have
passed every recorded check in that group. Both levels need at least five
verified outcomes and comparable positive costs. Ember makes no extra requests to
collect samples. Set `CALIBRATE_EFFORT=0` to disable learning from history.

On NVIDIA Lightning, Ember maps `low` and `medium` to thinking budgets of 512 and 2,048 tokens, respectively, up to half the request's output allowance. `high` enables thinking without a separate thinking budget. Ultra offers `none`, `medium` and `high`. `auto` sets neither a thinking toggle nor a budget.

When you resume a session, Ember can restore the provider data needed to continue tool use. It saves this data separately under `.sessions/` and matches it to the original model, endpoint, turn and assistant message. Changing API keys invalidates earlier records. Ember never builds continuation data from the visible transcript. Set `PERSIST_CONTINUATIONS=0` for memory-only operation.

### Giving Ember context

- Be specific about the behavior to change, what must stay intact, and the check that proves success. In chat try `Read lines 20–75 of src/parser.py and inspect tests/. Preserve the public API. Run the parser tests.`
- Guided project tasks support `@src/parser.py:20-75`, `@folder:tests` (a listing) and `@diff`. Separate references from punctuation with whitespace. Inspect content before including private files. In chat, `!git status` runs a local command through the terminal policy.
- Repeated guided references attach once per prompt. `@app.py:2` and `@app.py:2-2` refer to the same line. Distinct ranges stay separate and later turns read the files again.
- In guided `ember run` tasks, put project instructions in `AGENTS.md` and acceptance criteria in `SPEC.md`. Include concrete input/output examples. Interactive chat is model-led: reference the files and request checks explicitly.
- While Ember works, `/steer TEXT` supplies guidance, `/followup TEXT` queues another turn and `/queue` shows pending work. `/busy queue`, `/busy steer` and `/busy interrupt` change what happens when you submit a new prompt. `/btw QUESTION` asks a side question and can use additional inference.

## Permissions and verification

**Release note:** Security and admin-platform hardening is still in progress; this release does not claim a completed security audit or universal sandbox isolation.

| Mode | Use it for |
|---|---|
| `/plan` | Explore using read-only agent tools. `/build` restores normal tool policy. |
| `/mode hybrid` | Default interactive balance: allow routine reads and ask for riskier actions. |
| `/mode approval` | Ask for actions by default, subject to configured rules and saved grants. |
| `/mode auto` | Authorize autonomous work. Explicit denials and dangerous-command checks still apply. |

At an approval prompt inspect the target, arguments and diff. Follow the displayed choices: **a** allow once, **d** deny, **e** edit, **y** always allow where offered. `/approvals list` shows rules and grants; `/approvals revoke SELECTOR` removes matching saved grants. `/tools`, `/toolsets` and `/timeout` show execution capabilities. `/yolo` and `/elevated` toggle autonomous mode; use `/mode hybrid` to return to the default.

For repeatable checks, set a project-specific command in `.env`. For example, for a Python unittest project:

```dotenv
VERIFY_COMMAND=python -m unittest discover -s tests
AUTO_VERIFY=1
CHECKPOINTS=1
```

Guided runs can detect project checks, verify edits, probe supported examples and attempt repairs. In chat, ask for the exact command, exit status and any skipped checks. Use `/format PATH` only if you want to run the project formatter.

**Trust boundary:** Ember is designed for supervised single-user use. Approval prompts and process limits are not kernel isolation. On a capable Linux host, `SANDBOX=required` blocks covered operations when isolation cannot be verified. Check `ember doctor --offline` on the actual host. Inspect project configuration, hooks and integrations before opening unfamiliar code.

## Command line and automation

```sh
ember --help
ember run --help
ember run "Map the main modules and propose a test plan" --plan
ember run "Review the attached file for regressions" --file README.md --plan
ember run "Fix the failing parser test and verify the fix" -a auto
ember run "Summarize the changes" --continue --plan --format json
```

`ember chat` launches the TUI. `ember run` takes one goal. Use `-m` for a model, `-r` for a session ID, `--continue` for the latest session, repeated `--file` for attachments, `--toolsets` for tool groups and `-s` for an optional step budget. Non-interactive edits need `-a auto`; use `--plan` for analysis.

`--format json` emits newline-delimited events. Check the final `summary` event's `outcome` and the process status. Blocked, incomplete and verification-failed turns return 2; error, timeout and cancellation outcomes return 3. Treat missing summaries as unsuccessful runs.

## Sessions and recovery

| Goal | Commands |
|---|---|
| Start, name, fork | `/new`, `/name Parser repair`, `/fork Alternative fix` |
| Find and resume | `/sessions`, `/resume ID`, `ember sessions`, `ember chat -r ID` |
| Work in tabs | `/tab new`, `/tab list`, `/tab next`, `/tab close` |
| Inspect or retry | `/history`, `/search TEXT`, `/retry` (resends the last prompt) |
| Review and restore | `/diff`, `/undo list`, `/undo ID`, `/redo`, `/rewind STEP` |
| Save an export | `/save md review.md`, `/save jsonl review.jsonl`, `ember export-session -f html -o review.html` |
| Keep a project fact | `/memory add Use unittest here`, `/memory search unittest`, `/memory remove ID` |
| Track work | `/goal TEXT`, `/subgoal TEXT`, `ember goal --status pause` |

After an interruption, resume the session and inspect `git status` and `git diff` before retrying. Checkpoints cover recorded files; rewinding cannot reverse network calls or arbitrary shell side effects. Commit important work in Git. `/clear` clears the active conversation and task state; use `/new` to keep the previous conversation.

Sessions normally live in `.sessions/`. Automatic age and count pruning are off by default. `ember sessions --prune --keep 20` **deletes** older sessions. Export what you need first.

## Context, caching and cost

Ember places reusable tool instructions and policy before changing project details in guided runs. Chat keeps its system prompt stable and appends conversation turns. Supported endpoints can reuse identical prefixes; no shared account or local answer cache is involved.

1. Keep the model, tool set and instructions consistent across related turns. Append new information instead of restating the entire task.
2. Check `/context` for window usage, `/usage` for model-level token and cost data, and `/stats 7` or `ember stats --days 7 --json` for totals. `/compact` summarizes history when needed; rewriting history can reduce reuse.
3. Use `ember trajectory --stats` for the latest trace. `TRACE_REQUEST_CACHE=1` adds request-layout diagnostics. Matching prefixes show reuse opportunities, not proof of a provider hit.

Trace statistics include uncached input by phase and the largest tool results
by character count. `repeated_call_candidates` counts calls with identical
arguments to the same tool within a turn. A repeat may be necessary after an
edit. Older traces without full-argument fingerprints report this as unknown.
Tool characters measure output volume before model formatting, not billed tokens.

| Setting | Behavior |
|---|---|
| `PROMPT_CACHE=1` | Enables Ember's portable prompt layout and supported cache hints. Setting `0` cannot turn off automatic caching on a provider's servers. |
| `STABLE_SYSTEM_PREFIX=1`, `STABLE_POLICY_PREFIX=1` | Put repeated tool instructions and policy first. Project rules remain system instructions. |
| `STABLE_WORKSPACE_CONTEXT=1` | Move the guided workspace path onto the user turn. Set `0` to keep it in the system prompt. |
| `FINAL_TOOL_CACHE=auto` | Keep schemas with tool use disabled on known compatible routes using deferred tools and no fallbacks. `never` omits them; `always` requires compatible tool disabling. |
| `PROMPT_CACHE_KEY` | Optional routing hint. Leave blank unless all configured chat-completions endpoints support it. Never put credentials here. |
| `ANTHROPIC_CACHE_TTL=5m` | Default Messages cache lifetime. Optional `1h` on the official API costs more on writes. |
| `ANTHROPIC_CACHE_HISTORY=0` | Opt in with `1` for automatic growing-history caching on the official Messages API. Additional writes may cost more. |

Cache availability, minimum length, retention and reporting vary by model and endpoint. In `/usage`, a dash means the cache breakdown is unavailable or incomplete; `0` cached means the provider reported zero. Costs may be provider-reported, estimated or unknown. Use your provider's billing dashboard for actual charges.

## Extensions

**Skills.** `/skills` lists playbooks. Try `/skill code-review` or `/skill bug-report issue=login severity=high`. Create `skills/review-api/SKILL.md` in the workspace:

```markdown
---
name: review-api
description: Review a public API for compatibility
args: module
---
Review {{module}} for changes to public signatures. Cite file paths and tests.
```

Run `/reload-skills`, then `/skill review-api module=src/api.py`. Additional roots go in `AGENT_SKILLS_DIR`. For a reusable prompt, put `Review $ARGUMENTS for missing tests.` in `.agent/commands/test-review.md`, restart Ember, then type `/test-review src/api.py`.

**MCP.** Create `mcp.json` in the workspace. This example stays disabled until you replace the URL and enable it:

```json
{
  "mcpServers": {
    "docs": {"url": "https://example.org/mcp", "enabled": false}
  }
}
```

Use `/reload-mcp` and `/mcp` to inspect connections. Local stdio servers use `command` and `args` instead of `url`. They run programs on your host. `/plugins` lists integrations. Review code in `.agent_hooks/` before use; Python hooks run as code, not as model suggestions.

**Background work.** `/bg PROMPT` starts a background task; `/task list`, `/task cancel ID` and `/jobs` manage or inspect work. `/review` starts a review. Use `/worktree list` or `/worktree create NAME` for Git worktree lanes.

**Recurring work.** `/loop 10m Summarize outstanding tests` or `/heartbeat every 10m Summarize outstanding tests` schedules repeated prompts; `/loop status` lists them and `/loop stop` stops all loops. `/cron add "0 9 * * 1-5" Review open tasks` saves a schedule. Manage it with `/cron list`, `/cron pause ID`, `/cron resume ID` or `/cron remove ID`. Keep Ember running for jobs to execute. Each run may call the model.

### More interactive commands

| Area | Commands |
|---|---|
| Workspace | `/whoami` shows the workspace and session. `/images` lists image files. `/init` asks a background agent to draft `AGENTS.md`. |
| Providers | `/custom-model add` opens the endpoint wizard. `/fast on` reduces the output budget; `/fast off` restores it. |
| Tasks | `/agents` or `/subagents` opens the agent picker. `/learn` requests a reusable skill. `/refine` reviews the conversation. `/moa TEXT` requests work across configured models. |
| Diagnostics | `/version`, `/config`, `/harness`, `/debug`, `/trace on`, `/insights` and `/trajectory stats` show settings or execution details. `/reload` reloads skills and MCP. |
| Conversation | `/session` opens sessions, `/title NAME` renames one, `/export` writes Markdown and `/trajectory PATH` exports a training-format conversation. `/quit` or `/exit` closes Ember. |

## Configuration and privacy

Ember reads `.env` in the launch directory. Start with just the settings you need from [.env.example](.env.example). Restart after editing. Use `ember config` to inspect the active setup.

| Need | Settings |
|---|---|
| Startup model and explicit fallback chain | `LLM_MODEL`, `LLM_FALLBACK_MODELS` (comma-separated connected routes) |
| Interaction | `EMBER_THEME`, `STREAM`, `REASONING_EFFORT`, `PERSONALITY` |
| Permissions and execution | `AUTONOMY_MODE`, `DENY_TOOLS`, `AGENT_PERMISSIONS_FILE`, `SHELL_TIMEOUT`, `SANDBOX` |
| Optional budgets | `MAX_STEPS`, `MAX_TURN_TOKENS`, `MAX_TURN_COST`, `MAX_SESSION_COST`, `MAX_TOOL_CALLS` (zero disables these caps) |
| Connectivity | `LLM_MAX_RETRIES`, `LLM_CONNECT_TIMEOUT`, `LLM_READ_TIMEOUT`, `LLM_REQUEST_TIMEOUT` |
| Storage | `AGENT_SESSION_DIR`, `AGENT_MEMORY_FILE`, `AGENT_STATE_DIR`, `SESSION_RETENTION_DAYS`, `SESSION_MAX_COUNT` |

When a provider explicitly cuts off plain text at its output limit, Ember
continues in a tool-free request and joins the segments into one answer.
`MAX_ANSWER_SEGMENTS=3` counts the first request (1 disables continuation,
32 maximum). Each continuation uses a step and can incur input and output
charges. Turn budgets and context limits still apply; Ember stops requesting
more after 262,144 characters and labels unfinished answers as partial.
Normal stops do not trigger another request. Exact counts still depend on
the model. Set `SMOOTH_STREAM=0` for immediate terminal preview updates.

`LLM_MAX_RETRIES` counts **total attempts per request**, including the first.
The default is three attempts. When unset, TokenRouter's
`deepseek/deepseek-v4.1-flash-1214-free` route can use up to six attempts
with increasing delays for rate limits and temporary outages. Set `3` to
keep the three-attempt cap or `1` to disable same-route retries. Explicit
fallback routes are configured separately.

Saved keys are local to your account, normally in `~/.config/ember/auth.json` (`EMBER_AUTH_FILE` overrides it). Keep keys out of prompts, screenshots and commits. `NIM_API_KEY` can supply credentials for the bundled routes. Use `/connect` to enroll providers for additional models.

Prompts, selected context and tool results can reach the selected provider and configured fallbacks. By default, Ember sends the first prompt in a separate request to name the session. Set `EMBER_LOCAL_SESSION_TITLES=1` to use a local first-prompt title and skip that request. Catalog refresh can contact providers and models.dev; `MODEL_AUTO_FETCH=0` disables automatic model fetching. Web tools, MCP and extensions can contact their own services.

Keep `.env`, `.sessions/`, `.context_dumps/`, checkpoints, memory, traces and exports private. Session files can include reasoning and tool output. Review even redacted exports before sharing.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `ember` not found | Activate the environment used for installation. Check `python -m pip show ember-agent` and `python -m my_agent.main --version`. |
| Model unavailable | Run `ember connect PROVIDER`, then `ember models --refresh`. Use the displayed full route. Check each fallback too. |
| Unauthorized or quota error | Check the selected provider, key, account access and quota. `doctor --offline` does not test credentials. |
| Custom server rejects a field | Clear optional cache keys, try `FINAL_TOOL_CACHE=never` and check the API type and base URL. |
| Read-only or blocked action | Check `/status`, `/approvals list`, project rules, sandbox support and whether `/plan` is active. |
| No test result | Open F8. Confirm the project dependencies and test command work from the workspace, then set `VERIFY_COMMAND` and retry. |
| Long wait or interrupted turn | Check provider status and `/timeout`. Press Esc, inspect changes, then resume or retry. |
| Terminal feels crowded | Use `/mini`, `/focus` or `/think hide`. Use `/help keys` if a terminal captures a shortcut. |

To upgrade, install the new wheel with `python -m pip install --upgrade ./FILENAME.whl` or update the source checkout and reinstall. To uninstall, use `python -m pip uninstall ember-agent`. Local sessions, configuration and credentials are separate from the package.

## Contributing

Use a focused pull request with regression tests. Run `python -m tests.offline_validation` from the checkout. Include Python and terminal versions for UI issues. Report vulnerabilities [privately](https://github.com/Sami001-OG/ember-agent/security/advisories/new).
