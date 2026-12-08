# LLM coding-agent harnesses

simACE supports exactly three coding-agent harnesses: **Claude Code**, **Codex**, and
**Pi**. Configuration for any other harness (Gemini, Kiro, Qoder, OpenCode, Copilot,
VS Code MCP) is unsupported and should not be added.

All harness configuration is machine-local and gitignored except the two files every
harness reads: `CLAUDE.md` and its tracked symlink `AGENTS.md`. The gitignored parts
(skills, settings entries, the Pi extension) are versioned in the maintainer's private
home repo, `~/agent-home`, and its `install.py` links them into this checkout.

## What each harness reads

| Location | Claude Code | Codex | Pi | Notes |
|---|---|---|---|---|
| `CLAUDE.md` / `AGENTS.md` | yes | yes (`AGENTS.md`) | yes (`AGENTS.md`) | Single source of truth; `AGENTS.md -> CLAUDE.md` symlink is tracked. |
| `.agents/skills/<name>/SKILL.md` | via symlinks | yes | yes | Project skills: symlinks into `~/agent-home/projects/simACE/skills/`. Author skills there. |
| `.claude/skills/<name>` | yes | – | – | Symlinks to the same skills, and to the skills tracked in `external/formal-validate/.agents/skills/`. `install.py` makes them. |
| `.claude/settings.json`, `settings.local.json` | yes | – | – | Permissions, and the `PreToolUse` Bash guard `tools/claude_hooks/bash_guard.py` (refuses a self-matching `pkill -f`/`pgrep -f`). |
| `.pi/extensions/plan-mode/` | – | – | yes | Project-local read-only plan mode (`/plan`, `--plan`). |

Codex needs no project-local directory: its settings live in `~/.codex/config.toml`
and it discovers `AGENTS.md` and `.agents/skills/` on its own.

## Conventions

- Git hooks are tracked in `tools/githooks/` (pre-commit lint, format, ty and lock
  gates; commit-msg trailer ban; pre-push docs build). Every family checkout's
  `core.hooksPath` points at the main checkout's copy:
  `git -C <checkout> config core.hooksPath /data/Documents/simACE/tools/githooks`.
  Lint runs at commit, not after each edit.
- Skills are authored once in the home repo and never duplicated per harness. Skills
  specific to this repo (`commit`, `push`, `repo-status`, `coordinated-release`,
  `claude-handoff`) live in its `projects/simACE/skills/`; skills shared across
  projects live in its `skills/` and load from the user level (`~/.agents/skills/`,
  `~/.claude/skills/`).
- No skill name exists at both levels. On a name clash Claude Code runs the personal
  skill and Codex the project one, so the two would silently diverge; the home repo's
  `checks/check.py` refuses a clash.
- `grill-me`, `grill-with-docs`, `handoff`, and `improve-codebase-architecture` began
  as `mattpocock/skills` and are now maintained in the home repo as forks. Don't update them
  with the `skills` CLI; upstream has been restructured and would overwrite them.
  `codebase-design` and `domain-modeling` were split out of those forks, `smelly`
  was reworked from upstream `code-review`, and `research`,
  `to-questionnaire`, `wait-what`, and `claude-handoff` (Claude Code only) adapt their
  upstream namesakes; `writing-for-agents` is an unmodified copy.
  Last compared against upstream `dd400c3` on 2026-10-07; diff a fork against that
  commit to separate local edits from upstream drift. `retro` was added later from
  upstream `5beb35b` (2026-10-20), adapted to this repo's steering files, session
  logs, guardrails, and reviewers; its Codex `agents/openai.yaml` was dropped.
- No MCP servers are configured at the project level. The former `code-review-graph`
  server and its hooks were removed in September 2026; do not reintroduce `.mcp.json`.
- Repo-wide rules for agents (issue tracker, triage labels, domain docs) live alongside
  this file in `docs/agents/`.
