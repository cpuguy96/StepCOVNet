# Experiment configs

JSON configs for training, eval, and smoke runs. Paths are repo-relative; pass to `--config` on scripts.

## Layout

| Directory                                    | Track                                | Contents                                            |
| -------------------------------------------- | ------------------------------------ | --------------------------------------------------- |
| [`ddc/`](ddc/)                                 | DDC, DDCL, and ITGPT placement       | Fraxtil Dataset A, `300t/50v` ladder, All-PAD & full `final_data` |
| [`generation/`](generation/)                   | Versioned generation model presets   | `default.json` pointer, `champion.json` (`8m`+`8m`+MetaStacker+Roll), `fast.json` (`1m`+`1m`+Roll) |
| [`selection/`](selection/)                     | Stage-2 step selection               | DDC LSTM, DDCL ConvLSTM, and ITGPT Transformer + motif configs |

## Common entry points

| Goal                          | Config                                      |
| ----------------------------- | ------------------------------------------- |
| ITGPT placement on original Fraxtil | `configs/ddc/itgpt_mert_placement_fraxtil_orig_128ep.json` |
| DDCL placement on original Fraxtil | `configs/ddc/ddcl_placement_fraxtil.json` |
| DDC placement on original Fraxtil | `configs/ddc/placement_fraxtil.json` |
| Stage-2 DDC selection (`All-PAD`) | `configs/selection/ddc_selection_256u_allpad_plateau80.json` |
| Stage-2 ITGPT selection (`Fraxtil`) | `configs/selection/itgpt_mert_pad_ft_fraxtil_orig.json` |
| Generation champion preset (`CLI` / `UI`) | `configs/generation/champion.json` (`--preset default` / `--preset champion`) |
| Generation fast solo preset (`CLI` / `UI`) | `configs/generation/fast.json` (`--preset fast`) |

## Onset timing metrics

See **[docs/research/ONSET_METRICS.md](../docs/research/ONSET_METRICS.md)** for `M-slot48`, `M-ddc-20ms`, `M-event-20ms`, `M-grounding`, and `timing_match`.

## Migration notes

Flat legacy `configs/onset_*.json` paths moved into the directories above; the earlier AR onset presets were retired and removed (see archived notes under `docs/research/archive/`). Historical `EXPERIMENT_LOG.md` entries keep old paths as written at run time.
