# StepCOVNet Modal GPU Backend (`deploy/modal/`)

Serverless two-tier inference backend for `stepcov.net`:
- **CPU FastAPI Ingress:** Authenticates `Authorization: Bearer <MODAL_API_SECRET>`, validates magic bytes & size (`<= 25 MB`), writes ephemeral audio to the dedicated ephemeral Modal Volume (`stepcovnet-ephemeral-uploads`, mounted at `/uploads/tmp_uploads/<job_id>`), and spawns the GPU worker (`L4 → A10 → T4` fallback) asynchronously (`< 2s` HTTP response).
- **GPU Worker (`ChartGenerator`, `L4 → A10 → T4`):** On container startup (`@modal.enter()`), automatically checks the public GitHub `weights` release for compatible newer `fast` preset manifests + SHA-256-verified checkpoints (`~132 MB`, falling back safely to bundled `configs/generation/fast.json`) cached on `stepcovnet-fast-weights` (`/weights`), preloads Stage-1, Stage-2, Stage-2A, built-in pure-PyTorch Beat This!, HDemucs, and required SSL backbones (`MuQ`, `OMAR-RQ`), commits caches to `/weights`, runs in-process `stepcovnet.generator.generate_output_data(..., all_difficulties=True)`, unlinks ephemeral audio from `/uploads` in `finally:`, and returns `.sm` text + pack art + metadata JSON.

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
4. Deploy the app (automatically creates `stepcovnet-ephemeral-uploads` on first deploy) and store the printed CPU ingress URL as a Cloudflare Worker secret `MODAL_INGRESS_URL` (never committed to `web/wrangler.jsonc`; see [`web/README.md`](../../web/README.md) and [`web/worker/routes/jobs.ts`](../../web/worker/routes/jobs.ts)):
   ```bash
   modal deploy deploy/modal/app.py
   ```
5. Set a hard monthly spend limit in the Modal dashboard aligned with your \$30/mo Starter credit.
