"""Rule-based baselines (Random, LawnMower, LawnMowerHigh) evaluated on env_offshore (1000 unseen seeds)."""
import sys
import time
import numpy as np
import env_offshore as E
from baselines import wilson


class RandomPolicy:
    name = "offshore_rastgele"
    def __init__(self, n, seed=0):
        self.rng = np.random.default_rng(seed)
    def act(self, e):
        a = self.rng.integers(0, 9, e.n)
        a[e.has.astype(bool)] = 11
        return a


class LawnMower:
    name = "offshore_tarama"
    def __init__(self, n, seed=0):
        self.row = np.zeros(n, np.int64)
    def act(self, e):
        A = e.A
        east = (self.row % 2) == 0
        ty = self.row * E.STEP_M
        edge = np.where(east, e.x > A - 1.5 * E.STEP_M, e.x < 1.5 * E.STEP_M)
        low = e.y < ty - 20
        high = e.y > ty + 20
        a = np.where(east, np.where(low, 1, np.where(high, 7, 0)),
                     np.where(low, 3, np.where(high, 5, 4)))
        a = np.where(edge, 2, a)
        self.row = self.row + (edge & (e.done == 0)).astype(np.int64)
        a[e.has.astype(bool)] = 11
        return a


class LawnMowerHigh(LawnMower):
    name = "offshore_yuksek"
    def act(self, e):
        a = super().act(e)
        up = (e.alt < 2) & (e.has == 0)
        return np.where(up, 9, a)


def main():
    cells = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000
    print(f"OFFSHORE {cells * E.CELL / 1000:.1f} km, {n_ep} ep (seed {seed0}+)", flush=True)
    for cls in (RandomPolicy, LawnMower, LawnMowerHigh):
        t = time.time()
        e = E.SearchEnv(n_ep, cells=cells)
        e.reset(np.ones(n_ep, bool), seeds=np.arange(seed0, seed0 + n_ep))
        pol = cls(n_ep)
        for _ in range(E.MAX_STEPS + 5):
            if e.done.all():
                break
            _, _, _, info = e.step(pol.act(e))
        s = info["succ"].astype(bool)
        k = int(s.sum())
        lo, hi = wilson(k, n_ep)
        print(f"{cls.name:18s} bulma %{100*k/n_ep:.1f} (%95 GA {100*lo:.1f}-{100*hi:.1f}) "
              f"adim {float(info['steps'][s].mean()) if k else float('nan'):.0f} "
              f"yanlis {float(info['wrong'].mean()):.2f} [{time.time()-t:.1f} s]", flush=True)


if __name__ == "__main__":
    main()
