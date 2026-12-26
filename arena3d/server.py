"""Flaneur 3D Flight Arena backend (stdlib ThreadingHTTPServer + Numba SearchEnv + real TFLite int8).

Run from repo root:
    python arena3d/server.py --port 8765
Then open http://127.0.0.1:8765 in any browser.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only TFLite inference (<1 ms), leaves GPU free for training

import numpy as np
import tensorflow as tf

ARENA_DIR = Path(__file__).resolve().parent
REPO_DIR = ARENA_DIR.parent
SIM_DIR = REPO_DIR / "sim"
WEIGHTS_DIR = Path(os.environ.get("FLANEUR_WEIGHTS_DIR", str(REPO_DIR / "weights")))
sys.path.insert(0, str(SIM_DIR))

import env as env_land  # noqa: E402
import env_offshore  # noqa: E402
from baselines import LawnMowerHigh  # noqa: E402

ACTION_NAMES = [
    "E", "NE", "N", "NW", "W", "SW", "S", "SE",
    "SCAN", "ALT+", "ALT-", "REPORT",
]


class TFLitePolicy:
    """Shape-matched TFLite runner supporting both full-int8 I/O and float32 I/O."""

    def __init__(self, path: Path, name: str):
        self.name = name
        self.path = path
        self.size_kb = round(path.stat().st_size / 1024.0, 1)
        self.interp = tf.lite.Interpreter(model_path=str(path), num_threads=2)
        self.interp.allocate_tensors()
        inp = self.interp.get_input_details()
        out = self.interp.get_output_details()

        def _slot(shape):
            for d in inp:
                if tuple(d["shape"][1:]) == shape:
                    return d
            raise RuntimeError(f"Input shape {shape} not found in {path.name}")

        self.s_loc = _slot((15, 15, 4))
        self.s_glo = _slot((20, 20, 1))
        self.s_vec = _slot((12,))
        self.out_det = [d for d in out if d["shape"][-1] == 12][0]

    def predict(self, loc_nchw: np.ndarray, glo_nhw: np.ndarray, vec_nf: np.ndarray):
        loc = np.ascontiguousarray(loc_nchw.transpose(0, 2, 3, 1), dtype=np.float32)
        glo = np.ascontiguousarray(glo_nhw[..., None], dtype=np.float32)
        vec = np.ascontiguousarray(vec_nf, dtype=np.float32)
        t0 = time.perf_counter()
        for d, x in ((self.s_loc, loc), (self.s_glo, glo), (self.s_vec, vec)):
            if d["dtype"] == np.int8:
                sc, zp = d["quantization"]
                q = np.clip(np.round(x / sc + zp), -128, 127).astype(np.int8)
                self.interp.set_tensor(d["index"], q)
            else:
                self.interp.set_tensor(d["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out_det["index"])[0]
        if self.out_det["dtype"] == np.int8:
            sc, zp = self.out_det["quantization"]
            logits = (y.astype(np.float32) - zp) * sc
        else:
            logits = y.astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return int(np.argmax(logits)), logits.tolist(), ms


class ArenaSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.policies: dict[str, TFLitePolicy] = {}
        off_p = WEIGHTS_DIR / "flaneur_offshore_nano_film_int8.tflite"
        land_p = WEIGHTS_DIR / "posibrain_1km_int8.tflite"
        nano_p = WEIGHTS_DIR / "posibrain_nano_w05_int8.tflite"
        if off_p.exists():
            self.policies["tflite_offshore"] = TFLitePolicy(off_p, "Flaneur Offshore Nano FiLM (24.9 KB int8)")
        if land_p.exists():
            self.policies["tflite_land"] = TFLitePolicy(land_p, "Flaneur Terra 1km Full (60.7 KB int8)")
        if nano_p.exists():
            self.policies["tflite_nano"] = TFLitePolicy(nano_p, "Flaneur Terra Nano (21.8 KB int8)")

        self.mode = "offshore"
        self.policy_id = "tflite_offshore" if "tflite_offshore" in self.policies else "lawnmower"
        self.seed = 42
        self.cells = 100
        self.E = env_offshore
        self.sim = None
        self.rule = None
        self.prev_explored = None
        self.cum_reward = 0.0
        self.reset(self.mode, self.policy_id, self.seed, self.cells)

    def _get_module(self, mode: str):
        return env_offshore if mode == "offshore" else env_land

    def reset(self, mode: str, policy_id: str, seed: int, cells: int = 100):
        with self.lock:
            self.mode = "offshore" if mode == "offshore" else "land"
            self.policy_id = policy_id
            self.seed = int(seed)
            self.cells = int(cells)
            self.E = self._get_module(self.mode)
            self.sim = self.E.SearchEnv(1, cells=self.cells)
            self.sim.reset(np.ones(1, dtype=bool), seeds=np.array([self.seed], dtype=np.int64))
            self.rule = LawnMowerHigh(1)
            self.prev_explored = np.zeros_like(self.sim.explored[0])
            self.cum_reward = 0.0
            state = self._pack_state(action=None, infer_ms=0.0, logits=[0.0] * 12, reward=0.0)
            return {
                "mode": self.mode,
                "policy": self.policy_id,
                "seed": self.seed,
                "world_m": float(self.sim.A),
                "cell_m": float(self.E.CELL),
                "grid_h": int(self.sim.H),
                "battery_max": float(self.E.BATTERY_S),
                "radii": [float(r) for r in self.E.RADIUS],
                "wind": [float(self.sim.wind[0, 0]), float(self.sim.wind[0, 1])],
                "canopy": np.round(self.sim.canopy[0], 3).tolist(),
                "swamp": self.sim.swamp[0].astype(int).tolist(),
                "available_policies": {k: {"name": v.name, "size_kb": v.size_kb} for k, v in self.policies.items()},
                "state": state,
            }

    def _pack_state(self, action, infer_ms: float, logits: list[float], reward: float):
        s = self.sim
        exp_now = s.explored[0]
        diff = (exp_now > 0) & (self.prev_explored == 0)
        ys, xs = np.where(diff)
        patch = [[int(x), int(y)] for y, x in zip(ys, xs)]
        self.prev_explored = exp_now.copy()

        alt_i = int(s.alt[0])
        dx0, dy0 = float(s.x[0]), float(s.y[0])
        rth_needed = float(np.hypot(dx0, dy0) / max(2.5, float(self.E.SPEED) - float(np.hypot(s.wind[0, 0], s.wind[0, 1]))))
        distractors = [[float(s.bx[0, k]), float(s.by[0, k])] for k in range(s.bx.shape[1])]
        return {
            "step": int(s.steps[0]),
            "action": int(action) if action is not None else None,
            "action_name": ACTION_NAMES[int(action)] if action is not None else "INIT",
            "infer_ms": round(float(infer_ms), 3),
            "logits": [round(float(v), 3) for v in logits],
            "drone": {
                "x": round(dx0, 2),
                "y": round(dy0, 2),
                "alt": alt_i,
                "radius": float(self.E.RADIUS[alt_i]),
            },
            "person": {"x": round(float(s.px[0]), 2), "y": round(float(s.py[0]), 2)},
            "distractors": [[round(p[0], 2), round(p[1], 2)] for p in distractors],
            "candidate": {
                "has": bool(s.has[0]),
                "x": round(float(s.cx[0]), 2),
                "y": round(float(s.cy[0]), 2),
            },
            "metrics": {
                "battery": round(float(s.bat[0]), 1),
                "battery_pct": round(float(s.bat[0]) / float(self.E.BATTERY_S), 4),
                "rth_needed_s": round(rth_needed, 1),
                "cover_pct": round(float(exp_now.mean()), 4),
                "reward": round(float(reward), 4),
                "cum_reward": round(float(self.cum_reward), 3),
                "wrong": int(s.wrong[0]),
                "hazard": int(s.hazard[0]),
                "done": bool(s.done[0]),
                "succ": bool(s.succ[0]),
            },
            "explored_patch": patch,
        }

    def step(self, manual_action=None):
        with self.lock:
            if bool(self.sim.done[0]):
                return self._pack_state(action=None, infer_ms=0.0, logits=[0.0] * 12, reward=0.0)
            logits = [0.0] * 12
            infer_ms = 0.0
            if manual_action is not None:
                act = int(manual_action)
                logits[act] = 1.0
            elif self.policy_id in self.policies:
                act, logits, infer_ms = self.policies[self.policy_id].predict(
                    self.sim.loc, self.sim.glo, self.sim.vec
                )
            elif self.policy_id == "lawnmower":
                t0 = time.perf_counter()
                act = int(self.rule.act(self.sim)[0])
                infer_ms = (time.perf_counter() - t0) * 1000.0
                logits[act] = 1.0
            else:
                act = 8  # hover scan fallback in manual mode if step clicked without key
            _, rew, _, _ = self.sim.step(np.array([act], dtype=np.int32), autoreset=False)
            r0 = float(rew[0])
            self.cum_reward += r0
            return self._pack_state(action=act, infer_ms=infer_ms, logits=logits, reward=r0)

    def compare(self, mode: str, policy_id: str, seed: int, cells: int = 100):
        """Run both the selected AI policy and LawnMowerHigh to completion on the exact same seed."""
        with self.lock:
            E = self._get_module(mode)

            def _rollout(pid: str):
                sim = E.SearchEnv(1, cells=int(cells))
                sim.reset(np.ones(1, dtype=bool), seeds=np.array([int(seed)], dtype=np.int64))
                rule = LawnMowerHigh(1)
                path = [[round(float(sim.x[0]), 1), round(float(sim.y[0]), 1), int(sim.alt[0])]]
                for _ in range(E.MAX_STEPS + 2):
                    if bool(sim.done[0]):
                        break
                    if pid in self.policies:
                        act, _, _ = self.policies[pid].predict(sim.loc, sim.glo, sim.vec)
                    else:
                        act = int(rule.act(sim)[0])
                    sim.step(np.array([act], dtype=np.int32), autoreset=False)
                    path.append([round(float(sim.x[0]), 1), round(float(sim.y[0]), 1), int(sim.alt[0])])
                return {
                    "policy": pid,
                    "succ": bool(sim.succ[0]),
                    "steps": int(sim.steps[0]),
                    "battery_pct": round(float(sim.bat[0]) / float(E.BATTERY_S), 4),
                    "cover_pct": round(float(sim.explored[0].mean()), 4),
                    "wrong": int(sim.wrong[0]),
                    "hazard": int(sim.hazard[0]),
                    "path": path,
                }

            ai_pid = policy_id if policy_id in self.policies else (
                "tflite_offshore" if mode == "offshore" else "tflite_land"
            )
            return {
                "seed": int(seed),
                "mode": mode,
                "ai": _rollout(ai_pid),
                "baseline": _rollout("lawnmower"),
            }


SESSION = ArenaSession()


class ArenaHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ARENA_DIR), **kwargs)

    def log_message(self, fmt, *args):
        pass  # keep terminal clean

    def _send_json(self, obj: dict, code: int = 200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        try:
            if self.path == "/api/reset":
                res = SESSION.reset(
                    body.get("mode", "offshore"),
                    body.get("policy", "tflite_offshore"),
                    int(body.get("seed", 42)),
                    int(body.get("cells", 100)),
                )
                self._send_json(res)
            elif self.path == "/api/step":
                res = SESSION.step(body.get("action"))
                self._send_json(res)
            elif self.path == "/api/compare":
                res = SESSION.compare(
                    body.get("mode", SESSION.mode),
                    body.get("policy", SESSION.policy_id),
                    int(body.get("seed", SESSION.seed)),
                    int(body.get("cells", SESSION.cells)),
                )
                self._send_json(res)
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as e:
            self._send_json({"error": str(e)}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), ArenaHandler)
    print(f"Flaneur 3D Arena live at http://{args.host}:{args.port} (loaded {list(SESSION.policies.keys())})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
