# Self-hosting OHI

OHI runs as one Cloudflare Worker on your own account. It serves the web
interface, the API under `/api/v2` and an MCP server at `/mcp`, all on one
domain. The examples use `https://ohi.example.com`; put your own domain there.

## What you need

- A Cloudflare account with a domain on it. The Worker uses Workers AI, D1,
  Vectorize, Queues, R2, Durable Objects and a Workflow, and Workers AI usage
  is billed to your account.
- Node.js 26 and pnpm.

## 1. Point the config at your domain

In `cloudflare/ohi-worker/wrangler.jsonc`, change the `pattern` under `routes`
and `SITE_ORIGIN` under `vars`. Both ship with the studio's domain as an
example.

## 2. Build the web interface

```bash
cd src/frontend
pnpm install
NEXT_PUBLIC_API_BASE=https://ohi.example.com/api/v2 \
NEXT_PUBLIC_SITE_URL=https://ohi.example.com \
pnpm run build
```

Set both variables. Without them the build falls back to the studio's domain.

The legal pages name the operator, which is you. Set
`NEXT_PUBLIC_OPERATOR_STUDIO`, `NEXT_PUBLIC_OPERATOR_NAME`,
`NEXT_PUBLIC_OPERATOR_STREET`, `NEXT_PUBLIC_OPERATOR_CITY`,
`NEXT_PUBLIC_OPERATOR_COUNTRY` and `NEXT_PUBLIC_OPERATOR_EMAIL` for the same
build. The studio name, country and email otherwise keep shiftbloom studio's
values.

## 3. Create the resources

```bash
cd ../../cloudflare/ohi-worker
pnpm install
pnpm exec wrangler d1 create ohi-prod          # put the id into wrangler.jsonc
pnpm exec wrangler vectorize create ohi-evidence-bge-m3 --dimensions=1024 --metric=cosine
pnpm exec wrangler queues create ohi-verify
pnpm exec wrangler queues create ohi-verify-dlq
pnpm exec wrangler queues create ohi-corpus-ingest
pnpm exec wrangler queues create ohi-corpus-ingest-dlq
pnpm exec wrangler r2 bucket create ohi-corpus-prod
pnpm exec wrangler d1 migrations apply ohi-prod --remote
```

## 4. Protect it before you deploy

Every check runs models on your Workers AI account, so decide who may start one.

**`/mcp` has no limit of its own.** The Worker hands these requests straight to
the MCP server. The per-IP limit, the cooldown for `maximum` and the Turnstile
check only cover `POST /api/v2/verify`. Anyone who knows the address can call
`verify_text`, which runs the whole pipeline, and the bill is yours. Before the
first deploy, set up one of these for the path `/mcp` on your domain:

- [Cloudflare Access](https://developers.cloudflare.com/cloudflare-one/), if
  only you and your agents use it. Agents can sign in with a service token.
- A [rate limiting rule](https://developers.cloudflare.com/waf/rate-limiting-rules/),
  if it should stay open. It slows a caller down and doesn't cap the total.

Match `/mcp` and everything below it. Both work on your own domain, so keep the
`workers.dev` address off. Wrangler does that by itself as long as `routes` is
set.

**`POST /api/v2/verify`** allows 12 requests per minute and IP address
(`VERIFY_RATE_LIMIT_PER_MINUTE`) and one `maximum` request every 90 seconds
(`MAXIMUM_RIGOR_COOLDOWN_SECONDS`). On a public instance, add Turnstile: set the
`TURNSTILE_SECRET_KEY` secret and build the web interface with
`NEXT_PUBLIC_TURNSTILE_SITE_KEY`.

**Admin routes** under `/api/v2/admin/*` need the `ADMIN_TOKEN` secret and answer
`503` until it is set.

```bash
pnpm exec wrangler secret put ADMIN_TOKEN
pnpm exec wrangler secret put TURNSTILE_SECRET_KEY   # public instances
```

## 5. Deploy and check

```bash
pnpm run types
pnpm run check
pnpm run deploy
curl -fsS https://ohi.example.com/health/ready
curl -fsS https://ohi.example.com/health/deep
```

`/health/deep` sends a real claim through Workers AI, Wikipedia and Vectorize.

## 6. Seed the evidence index

```bash
curl -X POST https://ohi.example.com/api/v2/admin/corpus/runs \
  -H "authorization: Bearer $ADMIN_TOKEN" \
  -H "content-type: application/json" \
  --data '{"source":"wikipedia","mode":"seed","limit":1000}'
```

The run embeds the articles into Vectorize and keeps the documents in D1 and R2.
Checks also work before the index is seeded, with live lookups only.

## Deploying from GitHub Actions

`.github/workflows/cloudflare-production.yml` can deploy your fork. Replace the
studio's domain in its build and health check steps, add `NEXT_PUBLIC_SITE_URL`,
`NEXT_PUBLIC_OPERATOR_STUDIO` and `NEXT_PUBLIC_OPERATOR_EMAIL` to the build step,
which doesn't set them, add the secrets listed in
[the token runbook](runbooks/cloudflare-api-token-rotate.md) to an environment
named `production`, and start the workflow by hand on `main` from the Actions
tab.
