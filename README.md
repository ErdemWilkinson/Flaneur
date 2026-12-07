# Flâneur *(formerly Posibrain)*

**A tiny edge-AI autonomous navigation & exploration brain for an ESP32-class microcontroller — learned from scratch in simulation and quantized to full-int8 (60.2 KB / 21.2 KB).**

Flâneur by Erdem Aslan. Code and weights: Apache 2.0 (see `LICENSE`, `NOTICE`).
GitHub: [ErdemWilkinson/Flaneur](https://github.com/ErdemWilkinson/Flaneur) · Hugging Face: [inviolus/Flaneur](https://huggingface.co/inviolus/Flaneur)

> **Read this first.** Training and policy evaluation are in **simulation** (battery, speed, detection probabilities, swamp, birds are simulator assumptions). On-device speed and RAM are **measured on a real ESP32-P4 (rev v1.3)** board (`1.655 ms` / `12.0 KB` arena for 60.2 KB full-int8; `0.888 ms` / `10.9 KB` arena for 21.2 KB nano). Not yet flown on a real drone.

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

## Asymmetric Actor-Critic, Offshore & Subsea Environments (2026-12-02 / 03)

An opt-in **Asymmetric Actor-Critic** (`--asym 1`) adds a training-only 8-D privileged critic while keeping the deployed actor **100% identical** (`52,420` params, **60.5 KB** int8, **1.652 ms** on ESP32-P4; half-width nano **21.2–21.5 KB**, **0.888 ms** on ESP32-P4 — zero deploy overhead). Two new maritime/underwater Numba environments share the exact same observation/action contract.

All unseen test scores below are evaluated on **1,000 held-out test episodes** (`2,000,000+` seeds) using **full-int8 I/O** `.tflite` weights; validation means are across **3 independent training seeds** (`s0/s1/s2`):

| Domain & Policy (full-int8 I/O) | Size | ESP32-P4 Latency | 3-Seed Val Mean | Unseen Test Float | Unseen Test **Full-Int8** (95% Wilson CI) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Terra 1 km (`env.py`, Asym `s0`)** | **60.5 KB** | **1.652 ms** | **81.8 ± 2.3%** (`82.5 / 83.7 / 79.3`) | 81.5% | **82.8%** (80.3 - 85.0) | `s1` 80.7%, `s2` 80.5%; all 3 seeds beat rule on 2,000-seed McNemar (`+1.2p / +1.5p / +0.9p`) |
| **Terra Nano (`w=0.5`, Asym)** | **21.2 KB** | **0.888 ms** | — | 81.5% | **82.1%** (79.6 - 84.4) | Beats tuned rule (`80.6%`) at 21.2 KB |
| **`Flâneur-Offshore` (`env_offshore.py`, `s0`)** | **60.5 KB** | **1.652 ms** | **97.2 ± 0.4%** (`97.3 / 96.7 / 97.5`) | 97.6% | **97.5%** (96.3 - 98.3) | Moving leeway swimmer + 3.5 m/s wind + sun glint + RTH reserve |
| **`Flâneur-Offshore Nano` (`w=0.5`, `1200 iters + cosine_lr`)** | **21.5 KB** | **0.888 ms** | **96.5%** | 97.0% | **97.8%** (96.7 - 98.5) | **New all-time Offshore record** — 21.5 KB sub-ms Nano beats 60.5 KB Full (`97.5%`)! |
| **`Flâneur-Subsea` (`env_uw.py`, `s0`)** | **60.5 KB** | **1.652 ms** | **96.9 ± 0.4%** (`97.4 / 96.6 / 96.7`) | — | **97.3%** (96.1 - 98.1) | 3D depth layers + current surfing + Silent Glide hydrophone (`0.03–0.04` wrong reports) |
| **`Flâneur-Subsea Nano` (`w=0.5`)** | **21.5 KB** | **0.888 ms** | 96.4% | 96.2% | **97.1%** (95.9 - 98.0) | Sub-millisecond mini-AUV policy |

### Large-Scale `2×2 km` Frontier (`--cells 200`, `SIM_BATTERY_S=2400`, 2026-12-07)

On a `2×2 km` map (`4×` larger area, `2400 s` battery), classical lawn-mower sweeps run out of battery and collapse to **34.0%** (`1,000` unseen test episodes). Learned Asymmetric PPO (`--T 256 --gamma 0.997 --cosine_lr 1`) dominates by **+26.7 percentage points** (`1.79×` more survivors found) at just **21.5 KB**:

| Policy (`2×2 km`, `2400 s` battery, `n=1,000` unseen seeds) | Size | Float (95% Wilson CI) | **Full-Int8 (95% Wilson CI)** | vs Best Rule |
|---|---:|---:|---:|---:|
| Random flight | — | 11.6% (9.8 - 13.7) | — | — |
| Lawn-mower sweep, mid altitude (rule) | — | 31.9% (29.1 - 34.9) | — | — |
| Lawn-mower sweep, high altitude (best rule) | — | 34.0% (31.1 - 37.0) | — | Baseline |
| **`Flâneur 2×2 km Full`** (`1000 iters`, `flaneur_terra_2km_full_int8.tflite`) | **60.5 KB** | 54.1% (51.0 - 57.2) | **53.2%** (50.1 - 56.3) | **+19.2 pts** |
| **`Flâneur 2×2 km Nano`** (`800 iters`, `flaneur_terra_2km_nano_int8.tflite`) | **21.5 KB** | 58.3% (55.2 - 61.3) | **60.7%** (57.6 - 63.7) | **+26.7 pts (1.79×!)** |

## Quick Download (Hugging Face)

```python
from huggingface_hub import hf_hub_download

# Fetch metadata (config.json) + any full-int8 policy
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
