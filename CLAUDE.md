# CLAUDE.md

@AGENTS.md

AGENTS.md is the source of truth (repo map, commands per subproject, ports, traps). This file only adds
Claude-specific pointers; do not duplicate AGENTS.md here.

## Quick orientation

- OHI decomposes LLM output into atomic claims, retrieves evidence and returns a calibrated `p_true`.
  Self-hosted only, there is no studio instance (deployed path: one Cloudflare Worker in `cloudflare/ohi-worker/`
  serving a Next.js static export, `/api/v2/*`, health probes and `/mcp`).
- Legacy/local stack: FastAPI in `src/api`, Docker compose in `docker/compose`, standalone GUIs in
  `gui_ingestion_app/` and `gui_benchmark_app/`. MCP aggregator in `src/ohi-mcp-server` (npm).
- Node 26 for all JS packages (`.node-version`); pnpm for `src/frontend` and `cloudflare/ohi-worker`,
  npm for `src/ohi-mcp-server`. Python: ruff format/check, strict mypy, pytest (CI uses Python 3.15).

## Conventions

- English only. Conventional Commits, squash merge PRs, release notes in `CHANGELOG.md`.
- Never commit secrets, account/resource IDs or personal data; config lives in `.example` files.
- Do not run production-touching commands (`wrangler deploy`, `d1 migrations apply --remote`,
  `wrangler secret put`) unless the maintainer asked. Production deploys come from the
  `cloudflare-production.yml` workflow.

## Claude-specific notes

- Before finishing a change, run the checks for the subproject you touched (AGENTS.md "Build/lint/test");
  skip Docker, GPU (`vllm`) and `test:e2e` unless the change needs them.
- Avoid printing expanded env or `docker compose config` output; it contains secrets.
- Keep queue consumers idempotent and do not delete `docker/data/`.
- If AGENTS.md and the code disagree, fix AGENTS.md in the same change.
