# OHI Cloudflare Worker

The Worker that runs Open Hallucination Index on your own Cloudflare account.
The full walkthrough is in [docs/SELF_HOSTING.md](../../docs/SELF_HOSTING.md).

The Worker serves the static Next.js export and handles `/api/v2/*`,
`/health/*`, and `/mcp` without AWS, local tunnels, or local
compute.

## Products

- Workers Static Assets: frontend hosting
- Workers AI: claim decomposition, NLI, embeddings, reranking
- AI Gateway: enabled through Workers AI `gateway: { id: "default" }`
- D1: job history, feedback, evidence cache
- Durable Objects: per-job strongly consistent status and MCP agent state
- Queues: async verification handoff
- Vectorize: hosted semantic evidence cache
- Workers custom domain: yours, set in `routes` and `SITE_ORIGIN`

## Commands

```sh
pnpm install
pnpm run types
pnpm run check
pnpm run build
pnpm run deploy
```

Before the first deploy, create and bind:

```sh
wrangler d1 create ohi-prod
wrangler vectorize create ohi-evidence-bge-m3 --dimensions=1024 --metric=cosine
wrangler queues create ohi-verify
wrangler queues create ohi-verify-dlq
wrangler queues create ohi-corpus-ingest
wrangler queues create ohi-corpus-ingest-dlq
wrangler r2 bucket create ohi-corpus-prod
wrangler d1 migrations apply ohi-prod --remote
```

`/mcp` has no rate limit of its own, and `verify_text` runs on your Workers AI
account. Put it behind Cloudflare Access or a rate limiting rule before you
deploy.
