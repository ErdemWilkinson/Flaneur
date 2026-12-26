# Flâneur *(formerly Posibrain)*

Compact full-int8 autonomous search-and-navigation RL policies (`21.2–60.5 KB`) for ESP32-P4, ESP32-S3, and ESP32-C6 microcontrollers.

GitHub: [ErdemWilkinson/Flaneur](https://github.com/ErdemWilkinson/Flaneur) · Hugging Face: [inviolus/Flaneur](https://huggingface.co/inviolus/Flaneur)

## Overview

Flâneur is a PPO-trained navigation policy with asymmetric actor-critic training and optional FiLM (Feature-wise Linear Modulation) conditioning on scalar telemetry (`battery, altitude, heading, wind/drift, detection`). It outputs 12 discrete actions (`8-way move, scan, alt up/down, report`) using only `esp-tflite-micro` native INT8 ops (`static batch=1`).

> **Honest status:** Training and policy scores are **simulation-only** (Numba environments). On-device latency and SRAM are **measured on physical ESP32-P4, ESP32-S3, and ESP32-C6 boards**. Not yet flown on a real drone.

## Verified Policy Results (Full-INT8, Unseen Held-Out Seeds)

| Environment & Policy | Size | Best Tuned Rule | **Full-INT8 (95% Wilson CI)** | Delta vs Rule | File |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Offshore 1x1 km — Nano FiLM** | **24.9 KB** | 89.6% | **98.4%** (97.4–99.0) | **+8.8 pts** | `flaneur_offshore_nano_film_int8.tflite` |
| Offshore 1x1 km — Nano (no FiLM) | 21.5 KB | 89.6% | 97.8% (96.7–98.5) | +8.2 pts | `flaneur_offshore_nano_int8.tflite` |
| Subsea 500x500 m (0.25 km²) — Full Asym | 60.5 KB | — | **97.3%** (96.1–98.1) | — | `weights/subsea_asym_s0_int8.tflite` |
| Subsea 500x500 m (0.25 km²) — Nano | 21.5 KB | — | 97.1% (95.9–98.0) | — | `weights/subsea_nano_asym_int8.tflite` |
| **Terra 2x2 km — Nano** (`2,400 s` bat.) | **21.5 KB** | 34.0% | **60.7%** (57.6–63.7) | **+26.7 pts** | `flaneur_terra_2km_nano_int8.tflite` |
| Terra 2x2 km — Full | 60.5 KB | 34.0% | 53.2% (50.1–56.3) | +19.2 pts | `flaneur_terra_2km_full_int8.tflite` |
| Terra 1x1 km — Full Symmetric (`t1b_1km`, `n=2,000`) | 60.2 KB | 80.6% | **83.2%** (81.5–84.8) | +2.6 pts | `weights/posibrain_1km_int8.tflite` |
| Terra 1x1 km — Nano (`n=2,000`) | 21.2 KB | 80.6% | 80.7% (78.9–82.4) | +0.1 pts | `weights/posibrain_nano_w05_int8.tflite` |

*Controlled 2x2 km multi-seed FiLM ablation (`500 iters`): FiLM raised mean best `43.4% -> 51.7%` (`+8.3 pts`) and mean last `28.4% -> 48.4%` (`+20.0 pts`), preventing late-training collapse.*

## Real Silicon Benchmarks (`ESP-IDF v5.3.5`, `esp-tflite-micro`, `-O3`)

| MCU Target | Model | Flash Size | Arena | Mean Latency | Control Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ESP32-P4** (360 MHz, ESP-NN) | `Flâneur Nano` | 21.2 KB | 10.9 KB SRAM | **0.889 ms** | **1,125 Hz** |
| **ESP32-P4** (360 MHz, ESP-NN) | **`Offshore Nano FiLM`** | **24.9 KB** | **12.5 KB SRAM** | **1.069 ms** | **935 Hz** |
| **ESP32-S3 N16R8** (240 MHz, `esp-nn 1.6.0`) | `Flâneur Nano` | 21.2 KB | 26.7 KB PSRAM | **0.95 ms** | **1,053 Hz** |
| **ESP32-S3 N16R8** (240 MHz, `esp-nn 1.6.0`) | **`Offshore Nano FiLM`** | **24.9 KB** | **28.4 KB PSRAM** | **1.72 ms** | **581 Hz** |
| **ESP32-S3** (240 MHz, SRAM) | `Offshore Nano FiLM` | 24.9 KB | 6.3 KB SRAM | 1.648 ms | 607 Hz |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | `Flâneur Nano` | 21.2 KB | 4.0 KB SRAM | 4.529 ms | 221 Hz |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | **`Offshore Nano FiLM`** | **24.9 KB** | **5.6 KB SRAM** | **5.382 ms** | **186 Hz** |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | `Flâneur Full 1 km` | 60.2 KB | 4.8 KB SRAM | 12.925 ms | 77 Hz |

## Honest Negative Results & Known Limits

- **Realistic Terra GPS + VoxHOD stress test (2026-12-23):** Under realistic detector false alarms and GPS drift, Terra 1 km drops from `84.4%` to `75.2%` (`McNemar p=0.074`, not statistically significant vs baseline). Root cause: `sim/env.py` lacks low-altitude false-alarm clearing (`clear_region`) and static decoy rocks. For multi-drone and land swarm missions, deterministic [OrdoCairn](https://huggingface.co/inviolus/OrdoCairn) is used instead; RL is currently recommended for **Offshore** (`98.4%`).
- **Multi-drone shared PPO (2 and 4 drones): failed** (`58.1%` vs `80.1%` rule for 2 drones; `0%` for 4 drones).
- **Auxiliary `P(success)` head: failed** (Brier `0.285` vs `0.179` constant predictor; degraded policy to `77.2%`).
- **Structured pruning:** Underperformed training from scratch at width `0.5` (`74.1%` vs `82.0%`).

## Quick Start & 3D Flight Arena

```powershell
# Interactive Three.js WebGL + real INT8 TFLite sandbox (http://127.0.0.1:8765)
.\arena3d\run_arena.ps1
```

```python
from huggingface_hub import hf_hub_download
model = hf_hub_download("inviolus/Flaneur", "flaneur_offshore_nano_film_int8.tflite")
```

## License

Apache License 2.0 (code and weights). Keep `NOTICE` and credit "Flâneur (formerly Posibrain) by Erdem Aslan".
