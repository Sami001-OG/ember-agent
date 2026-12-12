# Ember

![Version](https://img.shields.io/badge/version-0.2.0-blue)
[![CI](https://github.com/Sami001-OG/ember-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Sami001-OG/ember-agent/actions/workflows/ci.yml)

A terminal coding agent for supervised, single-user work. Inspect proposed actions, resume sessions and review verification evidence without leaving the terminal.

## Start

With Python 3.11+ in a virtual environment, install the wheel from [Releases](https://github.com/Sami001-OG/ember-agent/releases) or run `python -m pip install .` from this checkout. Then, in a trusted project:

```sh
ember doctor --offline
ember connect nim
ember
```

Use `/connect` for another provider, `/model` to choose a model, and `/help` for commands. Start with “Explain this project without editing files.” Press F8 to inspect verification evidence. Interactive checks are model-led; ask explicitly for tests. For a headless read-only plan, try `ember run "Review this project" --plan`. Headless edits require explicit `-a auto`, which authorizes autonomous actions.

## Configuration and privacy

See [.env.example](.env.example) for settings. Ember reads `.env` in the launch directory. Keep credentials, local sessions (including reasoning), tool output and exports private. Prompts and relevant project content go to the selected provider; automatic session naming uses the first prompt. Catalog refresh can contact models.dev and providers (`MODEL_AUTO_FETCH=0` disables automatic model fetching). Web tools and configured integrations can also use the network.

Approvals are not kernel isolation. Use `SANDBOX=required` for supported sandboxed commands on capable Linux hosts; unavailable isolation blocks those commands. Review project hooks, skills and MCP servers before trusting them.

On the optimized TokenRouter route, stable system and policy prefixes, workspace context ordering and final tool schema retention default on. Set `TOKENROUTER_STABLE_SYSTEM_PREFIX`, `TOKENROUTER_STABLE_POLICY_PREFIX`, `STABLE_WORKSPACE_CONTEXT` or `TOKENROUTER_FINAL_TOOL_CACHE` to `0` to disable individually. Cache hits and costs depend on the provider and workload.

## Contributing

Use a focused pull request with regression tests. Run `python -m tests.offline_validation` from the checkout. Include Python and terminal versions for UI issues. Report vulnerabilities [privately](https://github.com/Sami001-OG/ember-agent/security/advisories/new).
