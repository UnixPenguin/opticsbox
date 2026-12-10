"""OpticsBox thin films: the maths of thinfilm.html as a Python library.

Characteristic-matrix method (H. A. Macleod, Thin-Film Optical Filters, ch. 2). Complex index N = n - ik (k >= 0 absorbs),
fields ~ exp(i(wt - kz)), the same sign as the rest of OpticsBox (exp(-j beta L)). Admittances are in free-space units:
eta_s = N cos(theta), eta_p = N / cos(theta). For each layer delta = 2 pi N d cos(theta) / lambda and
M = [[cos d, i sin d / eta], [i eta sin d, cos d]]; [B, C] = M1 M2 ... Mq [1, eta_sub];
r = (eta0 B - C) / (eta0 B + C), R = |r|^2, T = 4 eta0 Re(eta_sub) / |eta0 B + C|^2, A = 1 - R - T.
Wavelengths and thicknesses in nm. The substrate is semi-infinite (its back surface is ignored).

    import opticsbox_thinfilm as tf
    st = tf.Stack("air", "bk7", [("mgf2", 99.7)])
    tf.solve(st, 550, 0, "s")["R"]

python opticsbox_thinfilm.py runs the self-test (and compares with the page's JavaScript when Node.js is installed).
"""
import cmath
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile


def _sell(B, C):
    def n(l):
        l2 = l * l
        return math.sqrt(1 + sum(b * l2 / (l2 - c) for b, c in zip(B, C)))
    return n


def _cauchy(a):
    return lambda l: sum(c / l ** (2 * i) for i, c in enumerate(a))


# n(lambda in um), valid range in um, source (all from refractiveindex.info)
MATERIALS = {
    "air": (lambda l: 1.0, (0, 1e9), "n = 1"),
    "sio2": (_sell([0.6961663, 0.4079426, 0.8974794], [0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2]), (0.21, 6.7), "Malitson 1965, Sellmeier"),
    "bk7": (_sell([1.03961212, 0.231792344, 1.01046945], [0.00600069867, 0.0200179144, 103.560653]), (0.3, 2.5), "SCHOTT Zemax catalog 2017-01-20b"),
    "mgf2": (_sell([0.48755108, 0.39875031, 2.3120353], [0.04338408 ** 2, 0.09461442 ** 2, 23.793604 ** 2]), (0.2, 7.0), "Dodge 1984, ordinary"),
    "hfo2": (_cauchy([1.875, 6.28e-3, 5.80e-4]), (0.2, 2.0), "Al-Kuhaili 2004, Cauchy"),
    "ta2o5": (_cauchy([2.073986, 0.0251910]), (0.35, 1.8), "2-term Cauchy through Gao 2012 at 550 / 1064 nm"),
    "tio2": (_cauchy([2.038050, 0.0382078]), (0.3, 1.69), "2-term Cauchy through Sarkar 2019 at 550 / 1064 nm"),
}


def index(mat, lam):
    """Complex index N = n - ik at lam (nm). mat is a name, or ("custom", n, k)."""
    if isinstance(mat, (tuple, list)):
        return complex(float(mat[1]), -abs(float(mat[2]) if len(mat) > 2 else 0.0))
    return complex(MATERIALS[mat][0](lam / 1000.0), 0.0)


class Stack:
    """incident medium, substrate, and layers from the light's side: (material, d_nm) or ("custom", d_nm, n, k)."""

    def __init__(self, incident="air", substrate="bk7", layers=()):
        self.incident, self.substrate = incident, substrate
        self.layers = [tuple(l) for l in layers]

    def numeric(self, lam):
        n0 = index(self.incident, lam).real
        ly = []
        for l in self.layers:
            N = index(("custom", l[2], l[3] if len(l) > 3 else 0), lam) if l[0] == "custom" else index(l[0], lam)
            ly.append((N, float(l[1])))
        return n0, ly, index(self.substrate, lam)


def tilted(N, s0, pol):
    """N cos(theta) on the decaying / forward branch (Im <= 0, then Re >= 0) and the tilted admittance."""
    nc = cmath.sqrt(N * N - s0 * s0)
    if nc.imag > 1e-15 or (abs(nc.imag) <= 1e-15 and nc.real < 0):
        nc = -nc
    eta = N * N / (nc if nc != 0 else 1e-300) if pol == "p" else nc
    return nc, eta


def layer_matrix(N, d, lam, s0, pol):
    nc, eta = tilted(N, s0, pol)
    dl = nc * 2 * math.pi * d / lam
    if dl.imag < -300:                      # opaque: e^-300 is nothing; keeps cos and sin finite
        dl = complex(dl.real, -300)
    c, s = cmath.cos(dl), cmath.sin(dl)
    return {"eta": eta, "delta": dl, "M": [[c, 1j * s / eta], [1j * eta * s, c]]}


def solve_numeric(n0, layers, Ns, lam, aoi_deg, pol):
    s0 = n0 * math.sin(math.radians(aoi_deg))
    e0, es = tilted(complex(n0), s0, pol)[1], tilted(Ns, s0, pol)[1]
    B, C, logS = 1 + 0j, es, 0.0
    for N, d in reversed(layers):
        M = layer_matrix(N, d, lam, s0, pol)["M"]
        B, C = M[0][0] * B + M[0][1] * C, M[1][0] * B + M[1][1] * C
        sc = max(abs(B), abs(C)) or 1.0
        B, C, logS = B / sc, C / sc, logS + math.log(sc)
    den = e0 * B + C
    r = (e0 * B - C) / den
    R = abs(r) ** 2
    T = max(0.0, 4 * e0.real * es.real / abs(den) ** 2 * math.exp(-2 * logS))
    return {"r": r, "R": R, "T": T, "A": max(0.0, 1 - R - T), "B": B, "C": C, "logS": logS}


def solve(stack, lam, aoi_deg=0.0, pol="s"):
    """R, T, A and r of a Stack at lam (nm), angle in the incident medium (deg), pol "s", "p" or "avg"."""
    n0, ly, Ns = stack.numeric(lam)
    if pol == "avg":
        s, p = solve_numeric(n0, ly, Ns, lam, aoi_deg, "s"), solve_numeric(n0, ly, Ns, lam, aoi_deg, "p")
        return {"R": (s["R"] + p["R"]) / 2, "T": (s["T"] + p["T"]) / 2, "A": (s["A"] + p["A"]) / 2, "r": None, "s": s, "p": p}
    return solve_numeric(n0, ly, Ns, lam, aoi_deg, pol)


def quarter_wave(mat, lam):
    return lam / (4 * index(mat, lam).real)


def qw_pairs(H, L, lam, n, cap=True):
    out = []
    for _ in range(n):
        out += [(H, quarter_wave(H, lam)), (L, quarter_wave(L, lam))]
    if cap:
        out.append((H, quarter_wave(H, lam)))
    return out


# ---------- self-test ----------
_JS = r"""
const fs = require("fs"), path = require("path");
const html = fs.readFileSync(path.join(process.argv[2], "thinfilm.html"), "utf8");
const a = html.indexOf("// ---------- physics (no DOM) ----------"), b = html.indexOf("// ---------- end of physics ----------");
const P = new Function(html.slice(a, b) + "\nreturn {solveStack, MATS};")();
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const out = cases.map(c => {
  if (c.f === "mat") return {n: P.MATS[c.m].n(c.lam / 1000)};
  const r = P.solveStack(c.n0, c.layers.map(l => ({N: l.N, d: l.d})), c.Ns, c.lam, c.aoi, c.pol);
  return {R: r.R, T: r.T, A: r.A, r: r.r};
});
process.stdout.write(JSON.stringify(out));
"""


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (here, os.path.dirname(here)):
        if os.path.exists(os.path.join(d, "thinfilm.html")):
            return d
    return None


def _js_crosscheck(report):
    root, node = _find_root(), shutil.which("node")
    if not node or not root:
        print("note  JS cross-check skipped: " + ("Node.js not found" if not node else "thinfilm.html not found next to this file"))
        return
    rnd = random.Random(20261206)
    cases = []
    for _ in range(300):
        ly = []
        for _ in range(rnd.randint(0, 12)):
            k = rnd.choice([0, 0, 0, rnd.uniform(0, 3)])
            ly.append({"N": [rnd.uniform(1.2, 3.5), -k], "d": rnd.uniform(0, 600)})
        cases.append({"f": "stack", "n0": rnd.choice([1.0, 1.33, 1.5]), "layers": ly, "Ns": [rnd.uniform(1.0, 3.5), -rnd.choice([0, 0, rnd.uniform(0, 1)])],
                      "lam": rnd.uniform(300, 2000), "aoi": rnd.uniform(0, 85), "pol": rnd.choice(["s", "p"])})
    for m in MATERIALS:
        for lam in (400, 550, 633, 1064, 1550):
            cases.append({"f": "mat", "m": m, "lam": lam})
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, "film_xcheck.js")
        with open(js, "w", encoding="utf-8", newline="") as fh:
            fh.write(_JS)
        r = subprocess.run([node, js, root], input=json.dumps(cases), capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        report("JS cross-check runs", False, r.stderr.strip()[:400])
        return
    res = json.loads(r.stdout)
    ws, wm = 0.0, 0.0
    for c, j in zip(cases, res):
        if c["f"] == "mat":
            wm = max(wm, abs(MATERIALS[c["m"]][0](c["lam"] / 1000) - j["n"]))
            continue
        p = solve_numeric(c["n0"], [(complex(*l["N"]), l["d"]) for l in c["layers"]], complex(*c["Ns"]), c["lam"], c["aoi"], c["pol"])
        ws = max(ws, abs(p["R"] - j["R"]), abs(p["T"] - j["T"]), abs(p["r"] - complex(*j["r"])))
    report(f"JS = Python: R, T and r of {len(cases) - 5 * len(MATERIALS)} random stacks (absorbing, oblique, s and p)", ws < 1e-11, f"worst difference {ws:.1e}")
    report(f"JS = Python: material indices ({len(MATERIALS)} materials x 5 wavelengths)", wm < 1e-14, f"worst difference {wm:.1e}")


def _selftest():
    res = []

    def report(name, ok, detail=""):
        res.append(bool(ok))
        print(("ok    " if ok else "FAIL  ") + name + (f"  -- {detail}" if detail else ""))

    def close(a, b, tol=1e-9):
        return abs(a - b) <= tol * max(1, abs(a), abs(b))

    n = 1.52
    report("bare interface: R = ((n-1)/(n+1))^2", close(solve_numeric(1, [], n, 600, 0, "s")["R"], ((n - 1) / (n + 1)) ** 2, 1e-12))
    th, n2 = math.radians(50), 1.7
    c2 = math.sqrt(1 - (math.sin(th) / n2) ** 2)
    Rs, Rp = ((math.cos(th) - n2 * c2) / (math.cos(th) + n2 * c2)) ** 2, ((n2 * math.cos(th) - c2) / (n2 * math.cos(th) + c2)) ** 2
    report("oblique interface = Fresnel (s, p)", close(solve_numeric(1, [], n2, 800, 50, "s")["R"], Rs, 1e-12) and close(solve_numeric(1, [], n2, 800, 50, "p")["R"], Rp, 1e-12))
    report("Brewster: R_p = 0 at atan(n)", solve_numeric(1, [], 1.5, 600, math.degrees(math.atan(1.5)), "p")["R"] < 1e-24)
    s, p = solve_numeric(1.5, [], 1, 600, 60, "s"), solve_numeric(1.5, [], 1, 600, 60, "p")
    report("total internal reflection: R = 1, T = 0", close(s["R"], 1, 1e-12) and close(p["R"], 1, 1e-12) and s["T"] == 0 and p["T"] == 0)
    n1, ns = 1.38, 1.52
    report("quarter-wave AR: ((ns - n1^2)/(ns + n1^2))^2", close(solve_numeric(1, [(n1, 550 / (4 * n1))], ns, 550, 0, "s")["R"], ((ns - n1 * n1) / (ns + n1 * n1)) ** 2, 1e-12))
    report("half-wave layer is absent", close(solve_numeric(1, [(2.1, 1064 / 4.2)], 1.45, 1064, 0, "s")["R"], (0.45 / 2.45) ** 2, 1e-12))
    nH, nL, N = 2.1, 1.45, 8
    ly = [(nH, 1064 / (4 * nH)), (nL, 1064 / (4 * nL))] * N + [(nH, 1064 / (4 * nH))]
    Y = (nH / nL) ** (2 * N) * nH * nH / 1.45
    report("(HL)^n H mirror: ((1-Y)/(1+Y))^2", close(solve_numeric(1, ly, 1.45, 1064, 0, "s")["R"], ((1 - Y) / (1 + Y)) ** 2, 1e-12))
    rnd, worst = random.Random(7), 0.0
    for _ in range(60):
        ly = [(rnd.uniform(1.3, 2.5), rnd.uniform(0, 400)) for _ in range(rnd.randint(1, 10))]
        for pol in "sp":
            q = solve_numeric(1, ly, rnd.uniform(1.4, 2.4), rnd.uniform(400, 1200), rnd.uniform(0, 85), pol)
            worst = max(worst, abs(q["R"] + q["T"] - 1))
    report("lossless: R + T = 1 (random stacks, s and p)", worst < 1e-12, f"{worst:.1e}")
    ly = [(1.9, 120), (complex(3, -1.2), 15), (1.46, 200)]
    a, b = solve_numeric(1, ly, 1.5, 700, 0, "s"), solve_numeric(1.5, ly[::-1], 1, 700, 0, "s")
    report("same T from either side, different R (absorbing layer)", close(a["T"], b["T"], 1e-12) and abs(a["R"] - b["R"]) > 1e-3)
    q = solve_numeric(1, [(complex(0.2, -3.5), 5e5)], 1.5, 600, 30, "p")
    report("thick absorber: T -> 0, A = 1 - R", q["T"] < 1e-200 and close(q["A"], 1 - q["R"], 1e-12))
    report("fused silica n_d = 1.4585, N-BK7 n_d = 1.5168", abs(MATERIALS["sio2"][0](0.5875618) - 1.4585) < 1e-4 and abs(MATERIALS["bk7"][0](0.5875618) - 1.5168) < 1e-4)
    report("Ta2O5 / TiO2 fits through the tabulated points", abs(MATERIALS["ta2o5"][0](0.55) - 2.157262) < 1e-5 and abs(MATERIALS["tio2"][0](0.55) - 2.164358) < 1e-5)
    st = Stack("air", "bk7", [("mgf2", quarter_wave("mgf2", 550))])
    report("Stack API: MgF2 quarter wave on BK7 at 550 nm", 0.012 < solve(st, 550)["R"] < 0.014, f"R = {100 * solve(st, 550)['R']:.3f} %")
    _js_crosscheck(report)
    print(f"\n{sum(res)} of {len(res)} checks passed")
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
