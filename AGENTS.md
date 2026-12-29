# StepCOVNet — agent entry

Open **one** relevant doc or skill below per task. Do not load multiple index files together.

| If the task is… | Start at |
| --------------- | -------- |
| **What's next / status / orientation** | [whats-next](.agents/skills/whats-next/SKILL.md) → [EXPERIMENT_LOG.md](docs/research/EXPERIMENT_LOG.md) § Current phase |
| **Research & ad-hoc training waves** (experiments, retraining, logging) | [docs/research/README.md](docs/research/README.md) · [research-session-workflow](.agents/skills/research-session-workflow/SKILL.md) |
| **Autoresearch** (goal + budget loop) | [autoresearch](.agents/skills/autoresearch/SKILL.md) |
| **Paper draft / citations / figures** | [paper-writing.md](.agents/rules/paper-writing.md) · [PAPER_LEDGER.md](docs/research/PAPER_LEDGER.md) · [paper.bib](docs/research/paper.bib) · [PAPER_OUTLINE.md](docs/research/PAPER_OUTLINE.md) |
| **DDC / DDCL / ITGPT placement** | [placement_fraxtil.json](configs/baselines/placement_fraxtil.json) · [ddcl_placement_fraxtil.json](configs/baselines/ddcl_placement_fraxtil.json) · [itgpt_placement_fraxtil_orig_128ep.json](configs/baselines/itgpt_placement_fraxtil_orig_128ep.json) |
| **Onset evaluation & metrics** | [onset-evaluation](.agents/skills/onset-evaluation/SKILL.md) · [ONSET_METRICS.md](docs/research/ONSET_METRICS.md) |
| **Dataset prep / recreating training data** | [DATASET_PREP_PIPELINE.md](docs/research/DATASET_PREP_PIPELINE.md) · [TRAINING_DATA_SETUP.md](docs/research/TRAINING_DATA_SETUP.md) |
| **GPU / TPU training — Colab (preferred) or WSL** | [colab-gpu-stepcovnet](.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [wsl-gpu-stepcovnet](.agents/skills/wsl-gpu-stepcovnet/SKILL.md) |
| **New machine / travel laptop setup & Drive workspace sync** | [colab-gpu-stepcovnet](.agents/skills/colab-gpu-stepcovnet/SKILL.md) → [bootstrap-and-sync.md](.agents/skills/colab-gpu-stepcovnet/references/bootstrap-and-sync.md) |
| **Repo layout** (`src/`, `scripts/`, `configs/`, data) | [project-layout.md](docs/agents/project-layout.md) |
| **Git, commits, CI & PR hygiene** | [git-and-ci.md](.agents/rules/git-and-ci.md) |
| **Python env, style & tests** | [python-env.md](.agents/rules/python-env.md) · [python-style.md](.agents/rules/python-style.md) · [python-tests.md](.agents/rules/python-tests.md) |
| **Command / log warnings & anomaly triage** | [command-log-hygiene.md](.agents/rules/command-log-hygiene.md) |
| **Continuous RSI & self-improvement (all tasks)** | [continuous-rsi.md](.agents/rules/continuous-rsi.md) · [agent-maintenance](.agents/skills/agent-maintenance/SKILL.md) |
| **Research doc schemas** | [docs-and-research.md](.agents/rules/docs-and-research.md) |
| **Steering correction / brain audit / evals** | [steering-capture.md](.agents/rules/steering-capture.md) · [agent-maintenance](.agents/skills/agent-maintenance/SKILL.md) · `scripts/audit_agent_brain.py` · `scripts/eval_agent_setup.py` |
| **Website, Mobile, Desktop Studio & UI design (`web/`, `mobile/`, `resources/architecture.svg`)** | [DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) · [web-ui-design](.agents/skills/web-ui-design/SKILL.md) |
| **Brand identity, logos, favicons & app icons** | [brand-identity-iconography](.agents/skills/brand-identity-iconography/SKILL.md) |
| **Swarm model tiering (Orchestrator)** | [swarm-models.md](.agents/rules/swarm-models.md) |

- **North star:** [PIPELINE_ARCHITECTURE.md](docs/research/PIPELINE_ARCHITECTURE.md)
- **Pre-submit gate (CI mirror):** `python pre_submit.py --fast` (quick static checks) · `python pre_submit.py --skip-install` (full suite; see [pre-submit.yml](.github/workflows/pre-submit.yml))
- **Rules & skills:** Declarative rules live in `.agents/rules/` (auto-loaded by supporting harnesses or opened via the table links above); multi-step playbooks follow the Agent Skills layout in `.agents/skills/`.
