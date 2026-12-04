# Research code behind the final model (Rama llama, OPIM 5509)

These are the scripts I used to test every idea before shipping, run on a CPU outside Colab. The final project notebook
(`notebooks/FP2_Probabilistic_LSTM_Rama_Llama.ipynb`) reproduces the shipped model; this folder documents the experiments.

| File | What it does |
| :-- | :-- |
| `lab.py` | Builds production-faithful samples: past week of load, the newest HRRR run that existed ~7 h after it started (as issued), calendar, the next 24 hours of load. CRPS and skill exactly like the leaderboard. |
| `exp.py` | One experiment = one network trained on 2023-2024, early-stopped on 2025, scored on 2025 / 2026 / Aug-Oct 2026 / the week after Thanksgiving. Options: `cell`, `units`, `solar`, `lags`, `skip`, `fs` (holiday flags), `air` (airports), `wx=obs` (oracle weather), `seed`. |
| `results.jsonl` | Every experiment run (one JSON line each: settings + scores). |
| `final.py` | Trains the 5-network ensemble (`train_end` sets the training cutoff) and evaluates it; `eval_ens_tr24.json` / `eval_ens_tr25.json` are its 2025 and 2026 results at every `range_widen`. |
| `pool2.py` | Single HRRR run vs pooled over the 3 newest runs, on 2025, including overcast hours HRRR forecast as sunny. |

Paths inside the scripts point to the machine they ran on; the data are the course files
(`bdl_ct_load_hourly_2023_2026.csv`, `bdl_hrrr_asissued_2023_2026.csv.gz`) from the OPIM 5512 notebooks repo.
