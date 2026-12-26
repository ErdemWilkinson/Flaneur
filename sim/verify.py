"""Hizli dogrulama: ogrenen politika, kucuk bir parametre taramasiyla AYARLANMIS kurala karsi.
1) kural ailesi (sabit irtifa x serit araligi + golgeliğe gore uyarlamali irtifa) SECIM tohumlarinda (1.000.000+) taranir,
2) en iyi kural + politika TEST tohumlarinda (2.000.000+) esleştirilmis (McNemar) test ile karsilastirilir.
Kullanim: python verify.py --weights runs/t1b_1km/best.weights.h5 [--n 2000]"""
import os
import argparse
import importlib
from math import comb, sqrt
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import tensorflow as tf
from net import build, build_asym
from baselines import wilson

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--cells", type=int, default=100)
ap.add_argument("--asym", type=int, default=0)
ap.add_argument("--width", type=float, default=1.0)
ap.add_argument("--film", type=int, default=0)
ap.add_argument("--env_mod", default="env")
args = ap.parse_args()
E = importlib.import_module(args.env_mod)


class Rule:
    """Boustrophedon; k: satir araligi (k*STEP_M); alt sabit ya da canopy>=thr ise orta, degilse yuksek irtifa."""

    def __init__(self, n, alt=None, k=1, thr=None):
        self.row = np.zeros(n, np.int64)
        self.alt, self.k, self.thr = alt, k, thr

    def act(self, e):
        n, A = e.n, e.A
        x, y = e.x, e.y
        east = ((self.row // self.k) % 2) == 0
        ty = self.row * E.STEP_M
        edge = np.where(east, x > A - 1.5 * E.STEP_M, x < 1.5 * E.STEP_M)
        lo, hi = y < ty - 20, y > ty + 20
        a = np.where(east, np.where(lo, 1, np.where(hi, 7, 0)), np.where(lo, 3, np.where(hi, 5, 4)))
        a = np.where(edge, 2, a)
        if self.thr is None:
            want = np.full(n, self.alt)
        else:
            cy = np.clip((y / E.CELL).astype(int), 0, e.H - 1)
            cx = np.clip((x / E.CELL).astype(int), 0, e.H - 1)
            want = np.where(e.canopy[np.arange(n), cy, cx] >= self.thr, 1, 2)
        a = np.where(e.alt < want, 9, np.where(e.alt > want, 10, a))
        self.row = self.row + ((a == 2) & edge & (e.done == 0)).astype(np.int64)
        a[e.has.astype(bool)] = 11
        return a


def run(policy_act, n, seed0):
    e = E.SearchEnv(n, cells=args.cells)
    e.reset(np.ones(n, bool), seeds=np.arange(seed0, seed0 + n))
    for _ in range(E.MAX_STEPS + 5):
        if e.done.all():
            break
        e.step(policy_act(e))
    return e.succ.astype(bool).copy()


def mcnemar(a, b):
    """a, b: bool diziler (ayni tohumlar). b01: a basarili b degil; b10: tersi. Iki yonlu tam test."""
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    m = n01 + n10
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(n01, n10) + 1)) / 2 ** m)
    d = (n01 - n10) / len(a)
    se = sqrt(max(n01 + n10 - (n01 - n10) ** 2 / len(a), 0)) / len(a)
    return n01, n10, d, d - 1.96 * se, d + 1.96 * se, p


def fmt(s):
    k, n = int(s.sum()), len(s)
    lo, hi = wilson(k, n)
    return f"%{100*k/n:.1f} (GA {100*lo:.1f}-{100*hi:.1f})"


# 1) kural taramasi (secim tohumlari)
cands = []
for alt in (0, 1, 2):
    for k in (1, 2):
        cands.append((f"sabit irtifa {alt}, satir {k*int(E.STEP_M)} m", dict(alt=alt, k=k)))
for thr in (0.2, 0.35, 0.5):
    cands.append((f"uyarlamali (golgelik>={thr} -> orta, degilse yuksek), satir 90 m", dict(thr=thr, k=1)))
sel = []
print("== KURAL TARAMASI (secim tohumlari 1.000.000+, 1000 bolum)")
for name, kw in cands:
    rr = Rule(1000, **kw)
    s = run(lambda e: rr.act(e), 1000, 1_000_000)
    sel.append((s.mean(), name, kw))
    print(f"  {name:62s} {fmt(s)}")
sel.sort(key=lambda t: -t[0])
best_rate, best_name, best_kw = sel[0]
print(f"== SECILEN EN IYI KURAL: {best_name}")

# 2) test tohumlari: en iyi kural + eski varsayilan kural + politika(lar)
n = args.n
rule = Rule(n, **best_kw)
s_rule = run(lambda e: rule.act(e), n, 2_000_000)
old = Rule(n, alt=2, k=1)
s_old = run(lambda e: old.act(e), n, 2_000_000)
print(f"\n== TEST (tohum 2.000.000+, {n} bolum)")
print(f"  eski kural (yuksek irtifa, satir 90 m):     {fmt(s_old)}")
print(f"  AYARLANMIS en iyi kural:                    {fmt(s_rule)}")
for w in args.weights:
    if args.asym:
        m, _ = build_asym(E, args.width, False, film=bool(args.film))
    else:
        m = build(E, args.width, False)
    m.load_weights(w)

    def act(e, m=m):
        o = (np.ascontiguousarray(e.loc.transpose(0, 2, 3, 1)), e.glo[..., None].copy(), e.vec.copy())
        out = m(list(o), training=False)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        return np.argmax(logits.numpy(), axis=1)

    s_pol = run(act, n, 2_000_000)
    n01, n10, d, lo, hi, p = mcnemar(s_pol, s_rule)
    print(f"  politika {w}: {fmt(s_pol)}")
    print(f"     esleştirilmiş test vs ayarlanmis kural: politika-kazandi {n01}, kural-kazandi {n10}, "
          f"fark {100*d:+.1f} puan (%95 GA {100*lo:+.1f} ile {100*hi:+.1f}), McNemar p={p:.3f}")
