# Rogue release checks

The comparison reads the December 13–14 study. The web app replays aggregate results and has three illustrative classification questions. It never submits prompts or runs a model. The static files also work offline with signups disabled.

## Verify the release locally

From the repository root with uv, librsvg and Node.js 22.22+ installed:

```bash
uv lock --check
uv run --extra dev python -m pytest -q
uv run --no-project python launch/chart.py
uv build
uv run --no-project python launch/check.py
uvx twine check --strict dist/roguelm-*.whl dist/roguelm-*.tar.gz
(cd dist && shasum -a 256 -c SHA256SUMS)
```

Use a clean output directory for each release. The archive check verifies the metadata, Python sources,
version and subcommand help in a temporary environment with no ML dependencies. Run the tests separately.
These checks do not claim GPU compatibility. The Qwen4 study used a different runtime from the default
vLLM resolver. Check the README and test on the intended GPU server before promising a specific deployment.

## Pilot preview

Run `node launch/server.mjs` and open http://127.0.0.1:4187/?utm_source=hf.
For a smoke test with Playwright and Google Chrome installed, use `node launch/smoke.mjs`.
The test uses temporary storage. The regular server uses a private `launch/.data` folder by default.
Run `node launch/server.mjs stats` with the same environment to see aggregate results. No public admin URL exists.

## Hosting

Deploy only `launch/server.mjs` and `launch/site/` together. Use a single Node process and set:

- `PUBLIC_ORIGIN` to the canonical HTTPS origin without a trailing slash.
- `ROGUE_DATA` to a persistent, private directory outside the web root.
- `HOST` and `PORT` to the internal bind address and port behind a TLS reverse proxy.

Allow requests only from the public origin at the proxy, cap request bodies at 2 KiB for /join and rate-limit
the endpoint. Keep request bodies out of logs. Verify the privacy contact, retention and hosting disclosures
before collecting real addresses. Do not expose the database or copy it to a release. Pending requests expire
after 90 days on startup and during service. A stopped service cannot expire data until restarted.
Use private, authorized database access to remove addresses on request. The service sends no email.

The public URL accepts `utm_source` values `hf`, `github`, `reddit`, `local`, `hn`, `x`, `ollama`, `sillytavern`
and `producthunt`. The app stores the first choice per email. The counters are page loads, including reloads
and bots. The request counts are active unverified addresses, not sales or verified subscribers.
Use a fresh production database and compare within the same 30-day pilot window.

No GPU tasks, uploads, payments, credentials or automatic publishing are part of the site.
