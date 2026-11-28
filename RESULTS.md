# Results — mapping to the manuscript tables

This file maps each committed artefact under `results/` to the table of the
GAP-MOH manuscripts it reproduces. Table numbers follow the **English
manuscript** (Computer Networks numbering), in which the handover-performance
comparison table is **Table 8** (表 7 切换性能 in the Chinese manuscript; see the
"Table numbering" note in README.md).

All `±` values are the **half-width of the 95% confidence interval** across the
10 independent seeds (`t_{0.975,9} = 2.262`), matching the manuscript's
convention. Each `[mean, half-width]` pair is stored as a two-element JSON list.

## Core comparison table — manuscript Table 8

`results/multiseed/multiseed_summary.json` and
`results/target_elev/target_elev_summary.json` jointly reproduce Table 8.

| Table 8 row | Result file | Key field(s) |
|---|---|---|
| Avg. target-link elevation (deg, at handover instant) | `multiseed/multiseed_summary.json` | `target_elev_mean` |
| Avg. target-link elevation, 5th pct | `target_elev/target_elev_summary.json` | `target_elev_p05` |
| Serving-link received SNR, 5th pct (dB) | `multiseed/multiseed_summary.json` | `serving_snr_p05` |
| Rain-fade availability (%) | `multiseed/multiseed_summary.json` | `a_rain_pct` |
| Handover frequency (events/h) | `multiseed/multiseed_summary.json` | `freq_per_h` |
| Avg. serving-link SNR (dB, clear sky) | `multiseed/multiseed_summary.json` | `serving_snr_mean` |
| Handover execution duration (ms, **specification**) | `scripts/05_new_metrics.py` → `DT_EXEC_MS` | — (design constant, not simulator output) |

The two files agree on the shared rows (the `target_elev_mean` column is
digit-for-digit identical in both), which is a same-source consistency check.

## Two readings of the target-link elevation (Table 8 note)

`results/target_elev/target_elev_summary.json` carries both conventions
described in the Table 8 note:

| Reading | Field(s) |
|---|---|
| At the handover instant | `target_elev_mean`, `target_elev_p05`, `target_elev_min` |
| At the target satellite's pass peak | `target_peak_elev_mean`, `target_peak_elev_p05`, `target_peak_elev_min` |

Per-seed handover counts are in `n_handover_per_seed` (10 values, seeds 0–9).

## Other probes and their purpose

| Directory | Reproduces |
|---|---|
| `results/madrl_standard/` | MADRL-Std re-implementation training curves (Table 7 fidelity) |
| `results/rb_probe/` | candidate replacements for the withdrawn "unnecessary handover" row (R-B probe) |
| `results/headroom/` | timing-headroom probe (how far above `Δt_exec` each budget sits) |
| `results/load_regime/` | per-satellite load-regime probe (peak concurrency vs `C = 50`) |
| `results/load_sigma/` | load-σ sensitivity sweep |
| `results/smoke_geo/` | geometry smoke test |
| `results/success_probe/` | success-criterion (timing-feasibility) probe |
| `results/verify_lane/` | shipping-lane track verification |

Each directory contains a `*.json` result plus a `*_log.txt` run log. The logs
retain the original machine's absolute paths and console-encoding artefacts
verbatim — they are evidence of a specific executed run, not edited output.
