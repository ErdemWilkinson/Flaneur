"""Flaneur-Subsea (Su Alti Mini-AUV Arama Ortami) — Numba paralel, deterministik.

Su alti fizigi (Vox-Subsea):
  1. Derinlik Katmanlari (alt=0: tabana yakin dar/net, alt=1: orta, alt=2: yuksek/genis ama bulanik).
  2. Guclu Su Alti Akintisi (SPEED=1.4 m/s, MAX_CURRENT=0.60 m/s): Akintiya karsi yuzmek
     muazzam pil yakar; akintiyla suzulmek neredeyse bedavadir (Current Surfing).
  3. Bulaniklik / Backscatter (canopy kanalinda): Yuksek irtifada (tabandan uzak) tespiti
     ciddi dusurur; tabana yaklasma (alt=0) + LED kisma/sessiz tarama (act=8) ile cozulur.
  4. Yosun / Halat Dolasma Bolgeleri (swamp kanalinda): Ekstra pil ve takilma tehlikesi.
  5. Sessiz Suzulme & Pasif Hidrofon (act=8): Motorlari kapatarak cok dusuk enerjiyle hem
     pasif hidrofon menzilinde (HYDRO_R) akustik ipucu dinler hem gorsel dogrulama yapar.
"""
import math
import os as _os
import numpy as np
from numba import njit, prange

CELL = 5.0                     # m, su alti daha kompakt 500m x 500m saha (100x100 hucre)
STEP_M = 40.0                  # m, tek seyir hamlesi
SPEED = 1.40                   # m/s, su alti seyir hizi
BATTERY_S = 1800.0             # s (~30 dk aktif esdeger enerji butcesi)
RADIUS = (12.0, 26.0, 48.0)    # m, tabandan yukseklige gore gorus yaricapi
HYDRO_R = 75.0                 # m, sessiz suzulme (act=8) pasif hidrofon menzili
P_LOW, P_MID, P_HIGH = 0.96, 0.88, 0.60
TPEN_LOW, TPEN_MID, TPEN_HIGH = 0.10, 0.38, 0.78  # bulaniklik / backscatter cezasi
KELP_T = 0.75
SCAN_BONUS = 0.14
SCAN_S = 5.0                   # Silent Glide: motor=0 RPM, cok dusuk enerji!
ALT_S = 6.0
REPORT_S = 2.0
KELP_ENERGY = 2.1
N_DECOYS = 3                   # sahte biyolojik/kaya yansimalari
DECOY_STEP = 18.0
DECOY_FALSE_P = 0.22
CAND_NOISE = 12.0
REPORT_OK_R = 28.0
MAX_WIND = 0.60                # m/s, su alti akintisi
MAX_STEPS = 400
P = 15
PB = 4
G = 20
N_ACT = 12
NVEC = 12
MASK64 = (1 << 64) - 1

for _k in list(globals()):
    _ev = _os.environ.get("SIM_" + _k)
    if _ev is not None and isinstance(globals()[_k], (int, float)) and not isinstance(globals()[_k], bool):
        globals()[_k] = type(globals()[_k])(float(_ev))

P_DET = (P_LOW, P_MID, P_HIGH)
TURB_PEN = (TPEN_LOW, TPEN_MID, TPEN_HIGH)


def _seed_state(seed):
    z = (int(seed) + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = z ^ (z >> 31)
    return np.uint64(z if z else 1)


@njit(inline="always")
def _rnd(st, i):
    x = st[i]
    x ^= (x << np.uint64(13))
    x ^= (x >> np.uint64(7))
    x ^= (x << np.uint64(17))
    st[i] = x
    return float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def _noise(out, st, i, cells):
    H = out.shape[0]
    gh = cells + 2
    g = np.empty((gh, gh))
    for a in range(gh):
        for b in range(gh):
            g[a, b] = _rnd(st, i)
    for y in range(H):
        fy = y * cells / H
        y0 = int(fy)
        ty = fy - y0
        ty = ty * ty * (3.0 - 2.0 * ty)
        for x in range(H):
            fx = x * cells / H
            x0 = int(fx)
            tx = fx - x0
            tx = tx * tx * (3.0 - 2.0 * tx)
            a = g[y0, x0] * (1.0 - tx) + g[y0, x0 + 1] * tx
            b = g[y0 + 1, x0] * (1.0 - tx) + g[y0 + 1, x0 + 1] * tx
            out[y, x] = a * (1.0 - ty) + b * ty


@njit(inline="always")
def _segdist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    t = min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.sqrt((ax + t * dx - px) ** 2 + (ay + t * dy - py) ** 2)


@njit(inline="always")
def _stamp(ex, xm, ym, r):
    H = ex.shape[0]
    rc = r / CELL
    cx = int(xm / CELL)
    cy = int(ym / CELL)
    ri = int(rc) + 1
    for dy in range(-ri, ri + 1):
        for dx in range(-ri, ri + 1):
            if dx * dx + dy * dy <= rc * rc:
                xx = cx + dx
                yy = cy + dy
                if 0 <= xx < H and 0 <= yy < H:
                    ex[yy, xx] = 1


@njit
def _reset_one(i, st, canopy, swamp, explored, x, y, alt, bat, steps, px, py, bx, by,
               wind, has, cx, cy, done, succ, wrong, hazard, c1, c2, c3):
    H = canopy.shape[1]
    A = H * CELL
    n1 = np.empty((H, H))
    n2 = np.empty((H, H))
    n3 = np.empty((H, H))
    _noise(n1, st, i, c1)
    _noise(n2, st, i, c2)
    _noise(n3, st, i, c3)
    for yy in range(H):
        for xx in range(H):
            v = 0.6 * n1[yy, xx] + 0.4 * n2[yy, xx]
            canopy[i, yy, xx] = min(1.0, max(0.0, (v - 0.38) * 3.0))  # bulaniklik (turbidity)
            swamp[i, yy, xx] = 1 if n3[yy, xx] > KELP_T else 0       # yosun / halat bolgesi
            explored[i, yy, xx] = 0
    px[i] = (0.10 + 0.80 * _rnd(st, i)) * A
    py[i] = (0.10 + 0.80 * _rnd(st, i)) * A
    for b in range(bx.shape[1]):
        bx[i, b] = _rnd(st, i) * A
        by[i, b] = _rnd(st, i) * A
    ang = _rnd(st, i) * 2.0 * math.pi
    spd = (0.20 + 0.80 * _rnd(st, i)) * MAX_WIND
    wind[i, 0] = math.cos(ang) * spd
    wind[i, 1] = math.sin(ang) * spd
    x[i] = 0.0
    y[i] = 0.0
    alt[i] = 1
    bat[i] = BATTERY_S
    steps[i] = 0
    has[i] = 0
    cx[i] = 0.0
    cy[i] = 0.0
    done[i] = 0
    succ[i] = 0
    wrong[i] = 0
    hazard[i] = 0


@njit(parallel=True)
def _reset_masked(mask, st, canopy, swamp, explored, x, y, alt, bat, steps, px, py, bx, by,
                  wind, has, cx, cy, done, succ, wrong, hazard, c1, c2, c3):
    for i in prange(mask.shape[0]):
        if mask[i]:
            _reset_one(i, st, canopy, swamp, explored, x, y, alt, bat, steps, px, py, bx, by,
                       wind, has, cx, cy, done, succ, wrong, hazard, c1, c2, c3)


_DX = np.array([1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678])
_DY = np.array([0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678])


@njit(parallel=True)
def _step(act, st, canopy, swamp, explored, x, y, alt, bat, steps, px, py, bx, by,
          wind, has, cx, cy, done, succ, wrong, hazard, rew):
    n = act.shape[0]
    H = canopy.shape[1]
    A = H * CELL
    for i in prange(n):
        rew[i] = 0.0
        if done[i]:
            continue
        a = act[i]
        ox, oy = x[i], y[i]
        nx, ny = ox, oy
        dt = 0.0
        moved = False
        do_silent = False
        report = False
        if a < 8:
            moved = True
            ux, uy = _DX[a], _DY[a]
            nx = min(A - 1.0, max(0.0, ox + ux * STEP_M))
            ny = min(A - 1.0, max(0.0, oy + uy * STEP_M))
            dist = math.sqrt((nx - ox) ** 2 + (ny - oy) ** 2)
            cproj = ux * wind[i, 0] + uy * wind[i, 1]
            eff_v = max(0.35, SPEED + cproj)
            dt = max(1.0, dist / eff_v)
            gx = min(H - 1, max(0, int(nx / CELL)))
            gy = min(H - 1, max(0, int(ny / CELL)))
            if swamp[i, gy, gx]:
                dt *= KELP_ENERGY
                hazard[i] += 1
        elif a == 8:
            # Silent Glide + Pasif Hidrofon dinleme (akintiyla hafif suzulur, cok dusuk enerji!)
            dt = SCAN_S
            do_silent = True
            nx = min(A - 1.0, max(0.0, ox + wind[i, 0] * dt))
            ny = min(A - 1.0, max(0.0, oy + wind[i, 1] * dt))
        elif a == 9:
            if alt[i] < 2:
                alt[i] += 1
            dt = ALT_S
        elif a == 10:
            if alt[i] > 0:
                alt[i] -= 1
            dt = ALT_S
        else:
            dt = REPORT_S
            report = True

        # Sahte balik/kaya hedefleri hafif hareket eder
        for b in range(bx.shape[1]):
            ang = _rnd(st, i) * 2.0 * math.pi
            bx[i, b] = min(A - 1.0, max(0.0, bx[i, b] + math.cos(ang) * DECOY_STEP))
            by[i, b] = min(A - 1.0, max(0.0, by[i, b] + math.sin(ang) * DECOY_STEP))

        r = RADIUS[alt[i]]
        if moved or do_silent:
            _stamp(explored[i], nx, ny, r)
            if moved:
                _stamp(explored[i], 0.5 * (ox + nx), 0.5 * (oy + ny), r)

            d_target = _segdist(px[i], py[i], ox, oy, nx, ny)
            if d_target <= r:
                pgx = min(H - 1, max(0, int(px[i] / CELL)))
                pgy = min(H - 1, max(0, int(py[i] / CELL)))
                tb = canopy[i, pgy, pgx]
                p = P_DET[alt[i]] * (1.0 - TURB_PEN[alt[i]] * tb)
                if do_silent:
                    p = min(0.99, p + SCAN_BONUS)
                if _rnd(st, i) < p:
                    has[i] = 1
                    ang = _rnd(st, i) * 2.0 * math.pi
                    rad = math.sqrt(_rnd(st, i)) * (CAND_NOISE * (0.5 if do_silent else 1.0))
                    cx[i] = min(A - 1.0, max(0.0, px[i] + math.cos(ang) * rad))
                    cy[i] = min(A - 1.0, max(0.0, py[i] + math.sin(ang) * rad))
            elif do_silent and d_target <= HYDRO_R:
                # Pasif hidrofon akustik ipucu (genis menzil ama biraz daha gurultulu yon)
                if _rnd(st, i) < 0.70:
                    has[i] = 1
                    ang = _rnd(st, i) * 2.0 * math.pi
                    rad = math.sqrt(_rnd(st, i)) * (CAND_NOISE * 1.8)
                    cx[i] = min(A - 1.0, max(0.0, px[i] + math.cos(ang) * rad))
                    cy[i] = min(A - 1.0, max(0.0, py[i] + math.sin(ang) * rad))
            elif not has[i]:
                fp_scale = 0.30 if (do_silent or alt[i] == 0) else 1.0
                for b in range(bx.shape[1]):
                    db = _segdist(bx[i, b], by[i, b], ox, oy, nx, ny)
                    if db <= r and _rnd(st, i) < DECOY_FALSE_P * fp_scale:
                        has[i] = 1
                        cx[i] = bx[i, b]
                        cy[i] = by[i, b]
                        break

        x[i] = nx
        y[i] = ny
        bat[i] -= dt
        rew[i] -= 0.0018 * dt
        steps[i] += 1

        if report:
            if has[i]:
                dd = math.sqrt((cx[i] - px[i]) ** 2 + (cy[i] - py[i]) ** 2)
                if dd <= REPORT_OK_R:
                    succ[i] = 1
                    done[i] = 1
                    rew[i] += 10.0 + 5.0 * max(0.0, bat[i]) / BATTERY_S
                else:
                    wrong[i] += 1
                    has[i] = 0
                    rew[i] -= 3.0
            else:
                rew[i] -= 0.5

        if not done[i]:
            if bat[i] <= 0.0:
                done[i] = 1
                rew[i] -= 1.5  # pasif pozitif yuzerlikle acil yuzeye cikis
            elif steps[i] >= MAX_STEPS:
                done[i] = 1


@njit(parallel=True)
def _obs(loc, glo, vec, canopy, swamp, explored, x, y, alt, bat, steps, wind, has, cx, cy):
    n = loc.shape[0]
    H = canopy.shape[1]
    A = H * CELL
    pool = H // G
    for i in prange(n):
        ci = int(x[i] / CELL)
        cj = int(y[i] / CELL)
        for a in range(P):
            for b in range(P):
                y0 = cj + (a - P // 2) * PB - PB // 2
                x0 = ci + (b - P // 2) * PB - PB // 2
                se = sc = ss = si = 0.0
                for dy in range(PB):
                    for dx in range(PB):
                        yy = y0 + dy
                        xx = x0 + dx
                        if 0 <= yy < H and 0 <= xx < H:
                            si += 1.0
                            e = float(explored[i, yy, xx])
                            se += e
                            sc += e * canopy[i, yy, xx]
                            ss += e * swamp[i, yy, xx]
                f = 1.0 / (PB * PB)
                loc[i, 0, a, b] = se * f
                loc[i, 1, a, b] = sc * f
                loc[i, 2, a, b] = ss * f
                loc[i, 3, a, b] = si * f
        for gy in range(G):
            for gx in range(G):
                s = 0.0
                for dy in range(pool):
                    for dx in range(pool):
                        s += explored[i, gy * pool + dy, gx * pool + dx]
                glo[i, gy, gx] = s / (pool * pool)
        vec[i, 0] = max(0.0, bat[i]) / BATTERY_S
        vec[i, 1] = 1.0 if alt[i] == 0 else 0.0
        vec[i, 2] = 1.0 if alt[i] == 1 else 0.0
        vec[i, 3] = 1.0 if alt[i] == 2 else 0.0
        vec[i, 4] = x[i] / A
        vec[i, 5] = y[i] / A
        vec[i, 6] = steps[i] / MAX_STEPS
        vec[i, 7] = float(has[i])
        if has[i]:
            vec[i, 8] = min(1.0, max(-1.0, (cx[i] - x[i]) / 250.0))
            vec[i, 9] = min(1.0, max(-1.0, (cy[i] - y[i]) / 250.0))
        else:
            vec[i, 8] = 0.0
            vec[i, 9] = 0.0
        vec[i, 10] = wind[i, 0] / MAX_WIND
        vec[i, 11] = wind[i, 1] / MAX_WIND


class SearchEnv:
    def __init__(self, n, cells=100, seed0=0):
        assert cells % G == 0
        self.n, self.H = n, cells
        self.A = cells * CELL
        sc = max(1, int(round(self.A / 500.0)))
        self.c1, self.c2, self.c3 = 5 * sc, 14 * sc, 6 * sc
        z = lambda: np.zeros(n)
        self.canopy = np.zeros((n, cells, cells), np.float32)
        self.swamp = np.zeros((n, cells, cells), np.uint8)
        self.explored = np.zeros((n, cells, cells), np.uint8)
        self.x, self.y, self.bat = z(), z(), z()
        self.px, self.py, self.cx, self.cy = z(), z(), z(), z()
        self.alt = np.zeros(n, np.int64)
        self.steps = np.zeros(n, np.int64)
        self.bx = np.zeros((n, N_DECOYS))
        self.by = np.zeros((n, N_DECOYS))
        self.wind = np.zeros((n, 2))
        self.has = np.zeros(n, np.uint8)
        self.done = np.zeros(n, np.uint8)
        self.succ = np.zeros(n, np.uint8)
        self.wrong = np.zeros(n, np.int64)
        self.hazard = np.zeros(n, np.int64)
        self.st = np.ones(n, np.uint64)
        self.seed = np.zeros(n, np.int64)
        self.counter = seed0
        self.rew = np.zeros(n)
        self.loc = np.zeros((n, 4, P, P), np.float32)
        self.glo = np.zeros((n, G, G), np.float32)
        self.vec = np.zeros((n, NVEC), np.float32)
        self.reset(np.ones(n, bool))

    def reset(self, mask, seeds=None):
        mask = np.asarray(mask, bool)
        for i in np.nonzero(mask)[0]:
            s = seeds[i] if seeds is not None else self.counter
            if seeds is None:
                self.counter += 1
            self.seed[i] = s
            self.st[i] = _seed_state(s)
        _reset_masked(mask.astype(np.uint8), self.st, self.canopy, self.swamp, self.explored,
                      self.x, self.y, self.alt, self.bat, self.steps, self.px, self.py,
                      self.bx, self.by, self.wind, self.has, self.cx, self.cy, self.done,
                      self.succ, self.wrong, self.hazard, self.c1, self.c2, self.c3)
        return self.obs()

    def obs(self):
        _obs(self.loc, self.glo, self.vec, self.canopy, self.swamp, self.explored, self.x,
             self.y, self.alt, self.bat, self.steps, self.wind, self.has, self.cx, self.cy)
        return self.loc, self.glo, self.vec

    def step(self, act, autoreset=False):
        act = np.ascontiguousarray(act, np.int64)
        _step(act, self.st, self.canopy, self.swamp, self.explored, self.x, self.y, self.alt,
              self.bat, self.steps, self.px, self.py, self.bx, self.by, self.wind, self.has,
              self.cx, self.cy, self.done, self.succ, self.wrong, self.hazard, self.rew)
        info = dict(done=self.done.copy(), succ=self.succ.copy(), wrong=self.wrong.copy(),
                    hazard=self.hazard.copy(), steps=self.steps.copy(), bat=self.bat.copy(),
                    cover=self.explored.reshape(self.n, -1).mean(1))
        rew = self.rew.copy()
        done = self.done.copy()
        if autoreset and done.any():
            return self.reset(done.astype(bool)), rew, done, info
        return self.obs(), rew, done, info
