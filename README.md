# Flâneur *(formerly Posibrain)*

A small search-and-navigation policy for an ESP32-class microcontroller, learned from scratch in simulation and quantized to full-int8 (60.2 KB, and 21.2 KB for the nano).

Flâneur by Erdem Aslan. Code and weights: Apache 2.0 (see `LICENSE`, `NOTICE`).
GitHub: [ErdemWilkinson/Flaneur](https://github.com/ErdemWilkinson/Flaneur) · Hugging Face: [inviolus/Flaneur](https://huggingface.co/inviolus/Flaneur)

> **Read this first.** Training and policy evaluation are in **simulation** (battery, speed, detection probabilities, swamp and birds are simulator assumptions). On-device speed and RAM are **measured on a real ESP32-P4 (rev v1.3)** board (`1.655 ms` / `12.0 KB` arena for 60.2 KB full-int8; `0.888 ms` / `10.9 KB` arena for 21.2 KB nano). Not yet flown on a real drone.

## Özet (Türkçe)

**Flâneur** (eski adıyla *Posibrain*), rüzgâr, ağaç gölgeliği, bataklık, kuş tehdidi ve pil kısıtı altında otonom gezinme ve keşif yapan küçük bir gömülü RL beynidir; görev başlığı (arama-kurtarma, keşif, devriye) değiştirilebilir. Ağ 52 bin parametre, tam `int8` I/O ile **60,2 KB** (`ESP32-P4` dahili SRAM'inde **`1,655 ms`**, **`12,0 KB` arena**). 1 km tek dronda 2.000 test bölümünde ayarlanmış en iyi kuralı (**%80,6**) **`+3,5 puan`** farkla geçer (**%84,2** float / **%83,2** int8, **McNemar `p = 0,003`**). Yarı genişlikli nano ağ (**21,2 KB**, P4'te **`0,888 ms`**) kuralla başa baştır (**%80,7** int8). Çoklu dron, başarı olasılığı head'i ve budama denemeleri **başarısız** çıktı ve aşağıda dürüstçe bırakıldı.

## What the agent does

- Map: a procedurally generated forest / swamp world, 1 km x 1 km for one drone (10 m cells). Every episode has a new terrain and a new random person location.
- No hint: the drone does not know where the person is. It starts at the home corner with a full battery.
- Actions (12): move in 8 directions, scan (hover), altitude up, altitude down, **report**.
- The reward comes mainly from a correct **report** (position within 50 m of the person). False alarms (birds produce fake detections) are penalized. A small energy cost applies per second.
- Altitude is a real trade-off: high altitude gives a wide swath but forest canopy hides people much more; low altitude is accurate but narrow.
- Policy: small CNN (local map patch + global explored mask + scalar vector), PPO, trained on GPU (TensorFlow, WSL Ubuntu). The simulator runs on CPU with numba.

## Results (1 km, 1 drone)

Held-out test: seeds 2,000,000+, 2,000 episodes, 95% Wilson confidence intervals. Checkpoints were chosen on different seeds (1,000,000+). One training run per configuration, so run-to-run variance is **not** measured (evaluation during training swings by tens of points between checkpoints).

| Policy | Success rate (95% CI) | int8 size |
|---|---|---|
| Random flight | 27.4% (25.5 - 29.4) | - |
| Lawn-mower sweep, mid altitude (rule) | 74.9% (72.9 - 76.7) | - |
| Lawn-mower sweep, high altitude (best rule I could write) | 80.6% (78.8 - 82.3) | - |
| **Flâneur, float** (52,420 params) | **84.2% (82.5 - 85.7)** | - |
| **Flâneur, full-int8 I/O** (`1.655 ms`, `12.0 KB` arena on ESP32-P4) | **83.2% (81.5 - 84.8)** | **60.2 KB** |
| Flâneur nano width 0.5, trained from scratch, float (13,656 params) | 82.0% (80.2 - 83.6) | - |
| Flâneur nano width 0.5, full-int8 I/O (`0.888 ms`, `10.9 KB` arena on ESP32-P4) | 80.7% (78.9 - 82.4) | **21.2 KB** |

What this says, and what it does not:

- The float policy beats the best rule by about 3.6 points, and the confidence intervals only just separate (82.5 vs 82.3). A fair summary is "slightly better than a tuned rule in this simulator".
- int8 loses about 1 point, which is within the noise.
- The half-width network is on par with the rule at under 22 KB.
- An earlier version of this benchmark compared against a weak rule (mid-altitude sweep, 74.4%). A simple "fly high" rule scored 93.5% in the first simulator calibration, which showed the simulator had no real altitude trade-off. I re-calibrated (altitude-dependent canopy penalty) and the numbers above are from the corrected simulator. The first calibration's run is kept in `results/runs/t1_1km` and is **superseded**.

## What did not work (kept on purpose)

1. **Multi-drone (2 and 4 drones): failed.** All drones share one policy; they share the explored map and the candidate detection; a hard rule (not learned) keeps drones 40 m apart. First attempt: the policy collapsed, and the 4-drone policy learned to hover and toggle altitude. Cause: individual costs were multiplied by the number of drones while the team success reward was not. After scaling individual costs by 1/D: 2 drones reach 58.1% (55.0 - 61.1) on the test set against 80.1% for the rule baseline, and 4 drones still score 0%. Not solved. (`results/runs/t2_2dron`, `t3_4dron` are the first attempt, `t2b_2dron`, `t3b_4dron` the second.)
2. **Success-probability head ("hand-added head"): failed.** An extra head predicting P(success) was trained alongside the policy. v1 used labels that were biased toward short episodes. v2 uses a TD(lambda) target, but it is still badly calibrated (Brier 0.285 against 0.179 for a constant predictor) and the policy got worse (77.2% float). So this repo does **not** give calibrated probabilities yet.
3. **Pruning did not beat training from scratch.** Structured pruning to width 0.5 drops the policy to about 24% before fine-tuning. After 300 fine-tuning iterations it reaches 74.1% (int8 73.0%), while the same architecture trained from scratch for 800 iterations reaches 82.0%. The budgets are not equal (300 vs 800 iterations), so this is a weak negative, not proof that pruning is worse.

## Not done

- No "return home" action on the Terra map (`env_offshore.py` enforces an RTH reserve; Terra does not).
- No radar, sound or thermal sensors. The "sensor" is an abstract detection probability model.
- No real drone flight and no real mud/fluid physics yet (on-device ESP32-P4 latency and RAM are verified; flight evaluation is simulation-only).

## Asymmetric actor-critic, offshore and subsea (2026-12-02 / 03)

`--asym 1` turns on an asymmetric actor-critic: during training the critic also sees 8
privileged values from the simulator, while the actor that gets deployed is unchanged (52,420
parameters, 60.5 KB int8, 1.652 ms on the ESP32-P4; half-width nano 21.2–21.5 KB, 0.888 ms).
So it costs nothing on the device. Two new environments, offshore and underwater, use the same
observation and action layout as the land one.

Test scores are on 1,000 held-out episodes (seeds 2,000,000+) with the full-int8 `.tflite`
files. Validation means are over 3 training seeds (s0, s1, s2). Within each environment the
60.5 KB and 21.5 KB policies are equal within their confidence intervals.

| Environment and policy | Size | ESP32-P4 latency | Validation, 3 seeds | Test, float | Test, full-int8 (95% Wilson CI) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Terra 1 km (`env.py`, asym, s0) | 60.5 KB | 1.652 ms | 81.8 ± 2.3% (82.5 / 83.7 / 79.3) | 81.5% | 82.8% (80.3 - 85.0) | s1 80.7%, s2 80.5%; all 3 seeds above the rule in a 2,000-seed McNemar test (+1.2 / +1.5 / +0.9 points) |
| Terra nano (width 0.5, asym) | 21.2 KB | 0.888 ms | — | 81.5% | 82.1% (79.6 - 84.4) | above the tuned rule (80.6%) |
| Offshore (`env_offshore.py`, s0) | 60.5 KB | 1.652 ms | 97.2 ± 0.4% (97.3 / 96.7 / 97.5) | 97.6% | 97.5% (96.3 - 98.3) | drifting swimmer (leeway), 3.5 m/s wind, sun glint, return-home battery reserve |
| Offshore nano (width 0.5, 1,200 iterations, cosine learning rate) | 21.5 KB | 0.888 ms | 96.5% | 97.0% | 97.8% (96.7 - 98.5) | highest offshore test score so far |
| Subsea (`env_uw.py`, s0) | 60.5 KB | 1.652 ms | 96.9 ± 0.4% (97.4 / 96.6 / 96.7) | — | 97.3% (96.1 - 98.1) | depth layers, currents the vehicle can ride, passive hydrophone ("silent glide"); 0.03–0.04 wrong reports |
| Subsea nano (width 0.5) | 21.5 KB | 0.888 ms | 96.4% | 96.2% | 97.1% (95.9 - 98.0) | |

### 2×2 km map (`--cells 200`, `SIM_BATTERY_S=2400`, 2026-12-07)

On a 2×2 km map (4 times the area, 2,400 s of battery) the lawn-mower sweeps run out of battery
before they cover it, and the best one finds the person in 34.0% of episodes. PPO with the
asymmetric critic (`--T 256 --gamma 0.997 --cosine_lr 1`), 1,000 held-out test episodes:

| Policy | Size | Float (95% Wilson CI) | Full-int8 (95% Wilson CI) | Against the best rule |
|---|---:|---:|---:|---:|
| Random flight | — | 11.6% (9.8 - 13.7) | — | — |
| Lawn-mower sweep, mid altitude (rule) | — | 31.9% (29.1 - 34.9) | — | — |
| Lawn-mower sweep, high altitude (best rule) | — | 34.0% (31.1 - 37.0) | — | baseline |
| Flâneur 2×2 km (1,000 iterations, `flaneur_terra_2km_full_int8.tflite`) | 60.5 KB | 54.1% (51.0 - 57.2) | 53.2% (50.1 - 56.3) | +19.2 points |
| Flâneur 2×2 km nano (800 iterations, `flaneur_terra_2km_nano_int8.tflite`) | 21.5 KB | 58.3% (55.2 - 61.3) | 60.7% (57.6 - 63.7) | +26.7 points |

The 21.5 KB nano finds the person in 1.79 times as many episodes as the best rule, and scores
higher than the 60.5 KB policy. Each is one training run.

### Flâneur v2: FiLM Conditioning, Offshore Rule Baselines & Dual-Silicon Benchmarks (2026-12-14)

Adding **FiLM (Feature-wise Linear Modulation, `--film 1`)** lets the scalar state vector (`battery, altitude, heading, wind/drift, detection`) scale and shift every local/global CNN channel using only TFLite-Micro-safe ops (`Conv2D, FullyConnected, Logistic, Mul, Add, Concatenation, Reshape`, static batch=1).

#### 1. Offshore 1 km: Rule Baselines vs `Flâneur-Offshore Nano FiLM` (`24.9 KB`)
Evaluated on `1,000` unseen held-out seeds (`sim/eval_offshore_baseline.py` & `sim/quant.py`):

| Policy (`env_offshore.py`, `1×1 km`, `n=1,000` unseen seeds) | Size | Mean Steps | Wrong | **Full-Int8 (95% Wilson CI)** |
|---|---:|---:|---:|---:|
| Random flight (`offshore_rastgele`) | — | 82 | 0.96 | 30.5% (27.7 - 33.4) |
| Lawn-mower sweep, mid alt (`offshore_tarama`) | — | 65 | 0.75 | 76.4% (73.7 - 78.9) |
| Lawn-mower sweep, high alt (`offshore_yuksek`, best rule) | — | 66 | 1.79 | 89.6% (87.6 - 91.3) |
| `Flâneur-Offshore Nano` (no FiLM, previous record) | 21.5 KB | — | — | 97.8% (96.7 - 98.5) |
| **`Flâneur-Offshore Nano FiLM`** (`flaneur_offshore_nano_film_int8.tflite`) | **24.9 KB** | **35.3** | **0.80** | **98.4% (97.4 - 99.0)** *(float 98.4%, 0.0% quant drop!)* |

#### 2. Terra `2×2 km` Controlled Multi-Seed Study (`500 iters / 16.4M steps`)
Controlled comparison on `2×2 km` (`--width 0.5 --asym 1`, same budget & hyperparameters, `1,000`-episode eval):
- **Base (no FiLM, 3 seeds):** `s0` 36.7% best (34.5% last), `s1` 47.1% best (28.9% last), `s2` 46.5% best (21.7% last) → **Mean Best `43.4%`**, **Mean Last `28.4%`** (late-training policy collapse).
- **FiLM (`--film 1`, 2 seeds):** `s0` **52.1%** best (**52.1%** last), `s1` **51.3%** best (**44.6%** last) → **Mean Best `51.7%` (+8.3 pts)**, **Mean Last `48.4%` (+20.0 pts)** — every FiLM seed beats every Base seed and eliminates late collapse.

#### 3. Real Silicon Benchmarks: ESP32-P4 & ESP32-C6 (100% Internal SRAM, No PSRAM)
Measured on physical hardware (`ESP-IDF v5.3.5`, `esp-tflite-micro 1.4.2`, `-O3`, `200` iterations each; ESP32-C6 boot free internal SRAM = `449.5 KB`):

| MCU Target | Model (Full-Int8 Static Batch=1) | Flash Size | Arena (SRAM) | Free SRAM | **Mean Latency** | Min / P50 / P95 / Max (Std) | **Control Rate** |
|---|---|---:|---:|---:|---:|---|---:|
| **ESP32-P4** (rev v1.3, 360 MHz, ESP-NN) | `Flâneur Nano` (`w=0.5`) | 21.2 KB (`21,720 B`) | 10.9 KB (`11,148 B`) | — | **0.889 ms** | — | **1,125 Hz** |
| **ESP32-P4** (rev v1.3, 360 MHz, ESP-NN) | **`Flâneur Offshore Nano FiLM`** | **24.9 KB** (`25,520 B`) | **12.5 KB** (`12,796 B`) | — | **1.069 ms** | — | **935 Hz** |
| **ESP32-S3** (rev v0.2, 240 MHz, PIE SIMD, SRAM) | `Flâneur Nano` (`w=0.5`) | 21.2 KB (`21,720 B`) | **4.7 KB** (`4,844 B`) | ~358 KB | **1.017 ms** | `1.017 / 1.017 / — / 1.026 ms` | **983.2 Hz** |
| **ESP32-S3** (rev v0.2, 240 MHz, PIE SIMD, SRAM) | **`Flâneur Offshore Nano FiLM`** | **24.9 KB** (`25,520 B`) | **6.3 KB** (`6,492 B`) | ~353 KB | **1.648 ms** | `1.625 / 1.649 / — / 1.651 ms` | **606.9 Hz** |
| **ESP32-S3 N16R8** (rev v0.2, 240 MHz, Octal PSRAM, `esp-nn 1.6.0`) | `Flâneur Nano` (`w=0.5`) | 21.2 KB (`21,720 B`) | 26.7 KB *(PSRAM)* | — | **0.95 ms** | `50 iters` *(2026-12-21)* | **1,053 Hz** |
| **ESP32-S3 N16R8** (rev v0.2, 240 MHz, Octal PSRAM, `esp-nn 1.6.0`) | **`Flâneur Offshore Nano FiLM`** | **24.9 KB** (`25,520 B`) | 28.4 KB *(PSRAM)* | — | **1.72 ms** | `50 iters` *(2026-12-21)* | **581 Hz** |
| **ESP32-C6** (rev v0.2, 160 MHz, SRAM weights) | `Flâneur Nano` (`w=0.5`) | 21.2 KB (`21,720 B`) | **4.0 KB** (`4,108 B`) | 414 KB | **4.362 ms** | — | **229 Hz** |
| **ESP32-C6** (rev v0.2, 160 MHz, SRAM weights) | **`Flâneur Offshore Nano FiLM`** | **24.9 KB** (`25,520 B`) | **5.6 KB** (`5,756 B`) | 408 KB | **4.798 ms** | — | **208 Hz** |
| **ESP32-C6** (rev v0.2, 160 MHz, XIP Flash) | `Flâneur Nano` (`w=0.5`) | 21.2 KB (`21,720 B`) | **4.0 KB** (`4,108 B`) | **435.0 KB** | **4.529 ms** | `4.523 / 4.532 / 4.538 / 4.582 ms` (`±0.007`) | **220.8 Hz** |
| **ESP32-C6** (rev v0.2, 160 MHz, XIP Flash) | **`Flâneur Offshore Nano FiLM`** | **24.9 KB** (`25,520 B`) | **5.6 KB** (`5,756 B`) | **433.0 KB** | **5.382 ms** | `5.365 / 5.382 / 5.394 / 5.416 ms` (`±0.010`) | **185.8 Hz** |
| **ESP32-C6** (rev v0.2, 160 MHz, XIP Flash) | `Flâneur Full 1 km` (`w=1.0`) | 60.2 KB (`61,608 B`) | **4.8 KB** (`4,924 B`) | **433.8 KB** | **12.925 ms** | `12.914 / 12.925 / 12.934 / 12.938 ms` (`±0.007`) | **77.4 Hz** |

*Note:* On ESP32-C6, keeping weights in XIP Flash saves `21–60 KB` of internal SRAM at a cost of only `0.17–0.58 ms` cache overhead, leaving `>433 KB` of internal SRAM free for Wi-Fi 6 / BLE / flight stack with sub-`10 µs` jitter (`std ≤ 0.010 ms`).

## 3D Interactive Flight Arena (`arena3d/`)

Numba (`sim/env.py`, `sim/env_offshore.py`) remains the high-throughput headless RL training engine (~30,000 steps/s on CPU). On top of the exact same Numba physics and real `.tflite` int8 models, **`arena3d/`** provides a lightweight **Three.js WebGL + Python stdlib** 3D visual verification and interactive flight sandbox:

```powershell
# Windows + WSL quick launch (starts server on http://127.0.0.1:8765 and opens browser)
.\arena3d\run_arena.ps1
```

- **Dual 3D Biomes:** Animated **Offshore** ocean waves, sun-glint patches, rough-wave spray, moving glint facets, wind streaks, and drifting swimmer wake — plus **Terra** instanced 3D forest canopy, swamps, and circling predatory birds.
- **Live Int8 Neural Pilot:** Runs real `flaneur_offshore_nano_film_int8.tflite` (24.9 KB), `posibrain_1km_int8.tflite` (60.7 KB), or `posibrain_nano_w05_int8.tflite` (21.8 KB) step-by-step (~0.3–0.5 ms CPU) with a live 12-action logit bar chart, dynamic altitude scan cone, and RTH battery reserve indicator.
- **1-Click AI vs Rule Compare & Manual Mode:** Overlay `LawnMowerHigh`'s ghost flight path on the exact same seed, switch cameras (`Orbit / Chase / Tactical`), or take over with keyboard controls (`W/A/S/D`, `Q/E` altitude, `Space` scan, `R` report).

## Download from Hugging Face

```python
from huggingface_hub import hf_hub_download

# config.json and one of the full-int8 policies
cfg = hf_hub_download("inviolus/Flaneur", "config.json")
model = hf_hub_download("inviolus/Flaneur", "flaneur_offshore_int8.tflite")
```

## Layout

```
sim/env.py            single-drone land simulator (numba, deterministic per seed)
sim/env_offshore.py   aerial offshore/maritime simulator (leeway drift, wind, sun glint, RTH)
sim/env_uw.py         underwater mini-AUV simulator (depth, currents, turbidity, Silent Glide hydrophone)
sim/envm.py           multi-drone simulator
sim/net.py            policy network (width multiplier, optional P(success) head, Asymmetric AC)
sim/ppo.py            PPO training (GPU)  --env_mod --asym --cosine_lr --drones --width --aux --init
sim/baselines*.py     random + lawn-mower rule baselines, Wilson intervals
sim/prune.py          structured pruning of the policy
sim/quant.py          TFLite int8 export + float vs int8 comparison in the simulator
sim/diag_multi.py     diagnosis of collapsed multi-drone policies
sim/gece*.sh          the overnight experiment queues that produced the results
docs/TASARIM.md       design notes (Turkish)
results/              training logs, quantization results, calibration
weights/              final policies (.tflite int8 and float .weights.h5)
```

The helper `sim/wsl_calistir.sh` runs the code from WSL Ubuntu with a TensorFlow-GPU environment (`/opt/tfgpu`). Simulator constants can be overridden with environment variables (`SIM_BATTERY_S=1500`); every setting needs a fresh process because numba freezes constants at first compile.

## Licence

Apache License 2.0 for code and weights. The simulation uses no third-party data. Attribution: keep `NOTICE` and credit "Flâneur (formerly Posibrain) by Erdem Aslan".
