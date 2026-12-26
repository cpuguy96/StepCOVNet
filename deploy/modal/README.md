# StepCOVNet Modal GPU Backend (`deploy/modal/`)

Serverless two-tier inference backend for `stepcov.net`:
- **CPU FastAPI Ingress:** Authenticates `Authorization: Bearer <MODAL_API_SECRET>`, validates magic bytes & size (`<= 25 MB`), writes ephemeral audio to the Modal Volume (`/weights/tmp_uploads/<job_id>`), and spawns the L4 GPU worker asynchronously (`< 2s` HTTP response).
- **L4 GPU Worker (`ChartGenerator`):** Preloads the `fast` preset checkpoints (`~134 MB`) + SSL backbones once per container via `@modal.enter()`, runs in-process `stepcovnet.generator.generate_output_data(..., all_difficulties=True)`, unlinks ephemeral audio in `finally:`, and returns `.sm` text + metadata JSON.

## Setup & Deployment

1. Install and authenticate Modal CLI:
   ```bash
   pip install modal
   modal token new
   ```
2. Create the Modal Volume and sync the verified `fast` preset checkpoints:
   ```bash
   modal volume create stepcovnet-fast-weights
   python deploy/modal/sync_weights.py
   ```
3. Create the Modal secret holding your shared API secret (must match the Cloudflare Worker secret `MODAL_API_SECRET` consumed by [`web/worker/routes/jobs.ts`](../../web/worker/routes/jobs.ts)):
   ```bash
   modal secret create stepcovnet-api-secret MODAL_API_SECRET="$(openssl rand -hex 32)"
   ```
4. Deploy the app and copy the printed CPU ingress URL into Cloudflare Workers env var `MODAL_INGRESS_URL` (see [`web/README.md`](../../web/README.md) and [`web/worker/routes/jobs.ts`](../../web/worker/routes/jobs.ts)):
   ```bash
   modal deploy deploy/modal/app.py
   ```
5. Set a hard monthly spend limit in the Modal dashboard aligned with your \$30/mo Starter credit.
