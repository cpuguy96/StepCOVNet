# StepCOVNet Modal GPU Backend (`deploy/modal/`)

Serverless two-tier inference backend for `stepcov.net`:
- **CPU FastAPI Ingress:** Authenticates `Authorization: Bearer <MODAL_API_SECRET>`, validates magic bytes & size (`<= 25 MB`), writes ephemeral audio to the Modal Volume (`/weights/tmp_uploads/<job_id>`), and spawns the L4 GPU worker asynchronously (`< 2s` HTTP response).
- **L4 GPU Worker (`ChartGenerator`):** On container startup (`@modal.enter()`), automatically checks the public GitHub `weights` release for compatible newer `fast` preset manifests + SHA-256-verified checkpoints (`~132 MB`, falling back safely to bundled `configs/generation/fast.json`), preloads Stage-1, Stage-2, Stage-2A, built-in pure-PyTorch Beat This!, HDemucs, and required SSL backbones (`MuQ`, `OMAR-RQ`), commits caches to the Modal Volume, runs in-process `stepcovnet.generator.generate_output_data(..., all_difficulties=True)`, unlinks ephemeral audio in `finally:`, and returns `.sm` text + pack art + metadata JSON.

## Setup & Deployment

1. Install and authenticate Modal CLI:
   ```bash
   pip install modal
   modal token new
   ```
2. Create the Modal Volume (optional manual pre-seed from local checkpoints; otherwise containers auto-pull SHA-256-verified `fast` checkpoints from GitHub Releases `weights` on first boot):
   ```bash
   modal volume create stepcovnet-fast-weights
   python deploy/modal/sync_weights.py  # optional local pre-seed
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
