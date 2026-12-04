"""OpticsBox beams - ABCD matrices, Gaussian beams, cavities, mode matching, fiber coupling and mirror alignment.

The maths of the OpticsBox "Beams & cavities" and "Alignment helper" pages (https://unixpenguin.github.io/opticsbox/)
as a small Python library (NumPy only). Same conventions and the same numbers as the pages; run this file to check
both: textbook values, and (when Node.js and the pages are next to it) the page code itself on random inputs.

Conventions (identical to the pages; equation reference: docs/OpticsBox-beams.pdf)
    * Ray vector [x, theta] with the REAL slope theta = dx/dz (Saleh & Teich). A flat interface n1 -> n2 is
      [[1, 0], [0, n1/n2]], so det M = n1/n2, and a slab of thickness d and index n (in air) acts like free space d/n.
      (Siegman uses reduced slopes n*theta, which makes every det = 1; the beam results are the same.)
    * Field ~ exp(-j k z). Complex beam parameter 1/q = 1/R - j lambda/(pi n w^2), lambda the VACUUM wavelength, n the
      local index. At a waist q = j z_R; q(z) = (z - z_waist) + j z_R, z_R = pi n w0^2 / lambda.
    * q2 = (A q1 + B)/(C q1 + D) with these real-slope matrices, q taken in the local medium.
    * Gouy phase through a system: psi = -arg(A + B/q1)  (= atan(L/z_R) for free space L from a waist).
    * Mirrors are unfolded: radius R (R > 0 concave, focusing) is [[1, 0], [-2/R_e, 1]], R_e = R cos(aoi) in the
      tangential plane ("t"), R / cos(aoi) in the sagittal plane ("s"). Thin lens f > 0 converging: [[1, 0], [-1/f, 1]].
    * Augmented 3x3 [[A, B, E], [C, D, F], [0, 0, 1]] acts on [x, theta, 1] and carries misalignment (Siegman 15.4).
    * Systems compose as M_total = M_n @ ... @ M_1 (in the order the light meets the elements).
    * Units: the core functions take any one length unit, as long as lambda is in the same unit (the beams page uses mm).
      Functions copied from a page keep that page's units; each docstring says which.

Quick start
    from opticsbox_beams import *
    lam = 1.064e-3                                       # mm
    q = q_waist(0.5, lam)                                # 0.5 mm waist
    q = q_apply(system(prop(200), lens(100)), q)         # 200 mm, then a lens f = 100 mm
    print(beam(q, lam))                                  # w, R, z (distance past the waist), zR, w0
    print(two_mirror(100, 200, 200, lam))                # g1, g2, stable, w0, z1, w1, w2, gouyRT
    line = cavity_line(0.99, 0.99, 0.001)                # mirror power reflectivities, extra round-trip loss
    print(line["F"], line["coupling"], line_hz(line, fsr(200), lam))   # finesse, coupling; linewidth, lifetime, Q
    print(fiber_eta(lam=1.55, w1=5.0, w2=5.2, dx=1.0))   # fiber coupling (micrometres)
    print(solve_turns(geo_response(default_geo())["R"], [0.1, -0.2, 0.3, 0.05]))   # knob turns to undo an offset
    T = default_table()                                  # any number of mirrors and lenses at positions in mm
    sec = {"m": ["m1", "m2"], "a": "a", "b": "b"}         # steering mirrors and the targets A, B
    print(section_response(T, sec)["R"])                 # mm per turn, rows x_A, y_A, x_B, y_B

The knob senses of a mirror follow from the corner of its mount that holds the pivot: corner_signs(), set_pivot(),
set_reversed() and mount_check_plan() / mount_check_apply(), as on the alignment page.

Cavity stability and alignment (beams page):
    cav = {"kind": "two", "lam": 1064, "R1": 100, "R2": 150, "L": 60}
    print(stability_scan(cav, "L", 0, 300)["t"]["bands"])     # stable lengths (mm)
    print(cavity_tilt(cav)["plane"]["t"]["m"])                # axis shift (mm) and slope per mrad of mirror tilt

Pulsed source (beams page; a glass on a slab, thick lens or Brewster plate gives dispersion, its n still sets the beam):
    cav = {"kind": "two", "lam": 800, "R1": 3000, "R2": 3000, "L": 1500, "Rp2": 95, "ptau": 50, "pavg": 1.0}
    print(pulse_cavity(cav)["rep"], pulse_cavity(cav)["E"])   # 99.93 MHz, 200 nJ circulating
    print(glass_dispersion("fs", 800)["gvd"])                 # 36.16 fs^2/mm

Not mirrored here (page-only): editing the element list on the bench, the lens-search optimiser of the mode-matching tab, the simulated lab, the camera
centroid, the drift log, the table layout warnings, and all drawing.

References: A. E. Siegman, Lasers (University Science Books, 1986); B. E. A. Saleh and M. C. Teich, Fundamentals of
Photonics (Wiley); H. Kogelnik and T. Li, Appl. Opt. 5, 1550 (1966); W. B. Joyce and B. C. DeLoach, Appl. Opt. 23,
4187 (1984); D. Z. Anderson, Appl. Opt. 23, 2944 (1984); H. Kogelnik, E. P. Ippen, A. Dienes, C. V. Shank,
IEEE J. Quantum Electron. 8, 373 (1972); R. Hauck, H. P. Kortz, H. Weber, Appl. Opt. 19, 598 (1980); N. Ismail, C. C. Kores, D. Geskus, M. Pollnau, Opt. Express 24, 16366 (2016).
"""
from __future__ import annotations

import cmath
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

__all__ = [
    "CORNERS", "corner_signs", "corner_from_signs", "pivot_of", "mount_reversed", "set_pivot", "set_reversed",
    "mount_check_plan", "mount_check_apply", "mirror_to_target", "MOUNT_SEEN", "MOUNT_Q",
    "I2", "I3", "aug", "abcd", "det2", "system", "prop", "lens", "interface_flat", "interface_curved", "slab",
    "thick_lens", "mirror_re", "mirror", "tilted_plate", "brewster_plate", "misaligned", "mirror_mis", "misaligned_len",
    "mirror_tilt_deflection", "q_waist", "q_from", "q_apply", "beam", "gouy", "trace", "stability", "cavity_mode",
    "two_mirror", "fsr", "transverse_spacing", "C_MM", "el_info", "trace_bench", "cavity_setup", "analyze_cavity",
    "PULSE_SHAPES", "GLASS", "glass_index", "glass_dispersion", "gauss_out", "pulse_after", "el_dispersion", "list_dispersion",
    "tightest", "find_waists", "on_spot", "pulse_beam", "pulse_cavity",
    "mode_spectrum", "two_mirror_tilt", "cavity_tilt", "scan_get", "scan_set", "scan_m", "scan_plane", "stability_scan", "G_HALF", "cavity_line", "airy_at", "line_hz", "deg_tolerance", "overlap1", "overlap", "match_lens", "overlap_1d", "fiber_eta", "tol_1db", "cavity_modes",
    "hermite", "hg_u", "svd_sorted", "pinv", "solve_turns", "sv2", "default_geo", "knob_rad", "walk_chain",
    "geo_response", "frac_turn", "mirror_el", "lens_el", "target_el", "table_from_geo", "default_table",
    "beam_path", "layout_walk", "mirror_knob_rad", "section_tilts", "section_response",
]

INF = math.inf
C_MM = 299792458e3          # speed of light in mm/s (exact, SI definition)
DEG = math.pi / 180


def _num(v, d=0.0):
    """Page-style number: 'inf' / '-inf' strings and +-inf floats are infinite, anything unreadable gives d."""
    if v == "inf" or v == INF:
        return INF
    if v == "-inf" or v == -INF:
        return -INF
    try:
        x = float(v)
    except (TypeError, ValueError):
        return d
    return x if math.isfinite(x) else d


# =====================================================================================================
# ABCD elements (2x2, real slopes) and augmented 3x3 matrices
# =====================================================================================================
def I2():
    """2x2 identity."""
    return np.eye(2)


def I3():
    """3x3 identity."""
    return np.eye(3)


def aug(M, E=0.0, F=0.0):
    """Augmented matrix [[A, B, E], [C, D, F], [0, 0, 1]] from a 2x2 M and the misalignment terms E (length), F (rad)."""
    M = np.asarray(M, float)
    return np.array([[M[0, 0], M[0, 1], E], [M[1, 0], M[1, 1], F], [0.0, 0.0, 1.0]])


def abcd(M3):
    """The 2x2 part of an augmented matrix."""
    return np.asarray(M3, float)[:2, :2].copy()


def det2(M):
    """Determinant of a 2x2 matrix (= n_in/n_out for a real-slope system)."""
    M = np.asarray(M, float)
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def system(*mats):
    """Product of matrices given IN THE ORDER THE LIGHT MEETS THEM: system(M1, M2, M3) = M3 @ M2 @ M1."""
    out = np.eye(np.asarray(mats[0]).shape[0])
    for m in mats:
        out = np.asarray(m, float) @ out
    return out


def prop(d):
    """Free space (or a uniform medium, real slopes) of length d: [[1, d], [0, 1]]."""
    return np.array([[1.0, d], [0.0, 1.0]])


def lens(f):
    """Thin lens, f > 0 converging: [[1, 0], [-1/f, 1]]."""
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])


def interface_flat(n1, n2):
    """Flat interface n1 -> n2 (real slopes, Snell for small angles): [[1, 0], [0, n1/n2]]."""
    return np.array([[1.0, 0.0], [0.0, n1 / n2]])


def interface_curved(n1, n2, R):
    """Curved interface n1 -> n2, radius R > 0 when the centre of curvature lies after the surface:
    [[1, 0], [(n1 - n2)/(n2 R), n1/n2]]."""
    return np.array([[1.0, 0.0], [(n1 - n2) / (n2 * R), n1 / n2]])


def slab(d, n, n0=1.0):
    """Plane-parallel slab of thickness d and index n, seen from a medium n0: interface, d, interface = [[1, d n0/n], [0, 1]]."""
    return interface_flat(n, n0) @ prop(d) @ interface_flat(n0, n)


def thick_lens(R1, R2, d, n, n0=1.0):
    """Thick lens (surfaces R1, R2 with the sign rule of interface_curved; biconvex R1 > 0, R2 < 0), centre thickness d."""
    return interface_curved(n, n0, R2) @ prop(d) @ interface_curved(n0, n, R1)


def mirror_re(R, aoi=0.0, plane="t"):
    """Effective radius of a mirror hit at angle of incidence aoi (rad): R cos(aoi) tangential, R / cos(aoi) sagittal."""
    return R * math.cos(aoi) if plane == "t" else R / math.cos(aoi)


def mirror(R, aoi=0.0, plane="t"):
    """Curved mirror, unfolded: [[1, 0], [-2/R_e, 1]]; R > 0 concave. R = inf (flat) or 0 gives the identity."""
    if not (math.isfinite(R) and R != 0):
        return np.eye(2)
    return np.array([[1.0, 0.0], [-2.0 / mirror_re(R, aoi, plane), 1.0]])


def tilted_plate(d, n, theta, n0=1.0):
    """Plane-parallel plate of thickness d (normal to its faces), index n, in a medium n0, hit at angle of incidence
    theta (rad). Returns (M_t, M_s) built from tilted-interface matrices (Siegman ch. 15): tangential
    [[cos t2/cos t1, 0], [0, n1 cos t1/(n2 cos t2)]], sagittal [[1, 0], [0, n1/n2]], with the path d/cos t2 inside.
    Effective lengths: B_s = L n0/n, B_t = L (n0/n)(cos t1/cos t2)^2, L = d/cos t2. (The beams page's "brew" element.)"""
    B = _brew_info(d, n, theta / DEG, n0)
    return B["outT"] @ prop(B["L"]) @ B["inT"], B["outS"] @ prop(B["L"]) @ B["inS"]


def _brew_info(d, n, ang, n0=1.0):
    """Port of the beams page's brewInfo: ang in degrees, or "B" for Brewster's angle atan(n/n0)."""
    th = math.atan(n / n0) if ang == "B" else _num(ang, 0) * DEG
    tir = not n0 * math.sin(th) / n < 1 - 1e-12
    th2 = math.asin(min(0.999999, n0 * math.sin(th) / n))
    c1, c2 = math.cos(th), math.cos(th2)
    L = d / c2
    return {"th": th, "th2": th2, "L": L, "brewster": ang == "B", "tir": tir,
            "inT": np.array([[c2 / c1, 0.0], [0.0, n0 * c1 / (n * c2)]]), "outT": np.array([[c1 / c2, 0.0], [0.0, n * c2 / (n0 * c1)]]),
            "inS": interface_flat(n0, n), "outS": interface_flat(n, n0), "dt": L * n0 * c1 * c1 / (n * c2 * c2), "ds": L * n0 / n}


def brewster_plate(d, n):
    """Plate at Brewster's angle (tan theta = n) in air: (M_t, M_s), with the closed forms (Kogelnik et al. 1972)
    B_t = d sqrt(n^2 + 1)/n^4 and B_s = d sqrt(n^2 + 1)/n^2."""
    return tilted_plate(d, n, math.atan(n), 1.0)


def misaligned(M, dx=0.0, tilt=0.0):
    """Thin element M displaced by dx and tilted by tilt (rad): E = dx(1 - A) - B tilt, F = -C dx + tilt(1 - D)."""
    M = np.asarray(M, float)
    return aug(M, dx * (1 - M[0, 0]) - M[0, 1] * tilt, -M[1, 0] * dx + tilt * (1 - M[1, 1]))


def mirror_mis(R, aoi=0.0, plane="t", dx=0.0, tilt=0.0, out_of_plane=False):
    """Mirror displaced by dx and tilted by tilt (rad): the unfolded beam is deflected by F = -C dx + 2 tilt.
    out_of_plane=True: the tilt is about the in-plane axis (normally with plane "s"), deflection 2 tilt cos(aoi)."""
    M = mirror(R, aoi, plane)
    return aug(M, 0.0, -M[1, 0] * dx + 2 * tilt * (math.cos(aoi or 0.0) if out_of_plane else 1.0))


def misaligned_len(M, dx=0.0, tilt=0.0, Lz=0.0):
    """Element of physical length Lz (slab, thick lens) displaced by dx and tilted by tilt about its entrance plane:
    E = dx(1 - A) - B tilt + Lz tilt, F = -C dx + tilt(1 - D). A tilted slab in air gives E = d tilt (1 - 1/n)."""
    M = np.asarray(M, float)
    return aug(M, dx * (1 - M[0, 0]) - M[0, 1] * tilt + Lz * tilt, -M[1, 0] * dx + tilt * (1 - M[1, 1]))


def mirror_tilt_deflection(alpha, aoi=0.0, axis="in"):
    """Beam deflection (rad) from a mirror mount tilted by alpha (rad): 2 alpha about the axis normal to the plane of
    incidence ("in": the beam moves in that plane), 2 alpha cos(aoi) about the in-plane axis ("out"), from r' = r - 2(r.n)n."""
    return 2 * alpha if axis == "in" else 2 * alpha * math.cos(aoi)


# =====================================================================================================
# Gaussian beams: q parameter (complex numbers; q in the length unit of lambda)
# =====================================================================================================
def q_waist(w0, lam, n=1.0):
    """q = j z_R at a waist of radius w0 (1/e^2 intensity), z_R = pi n w0^2 / lam."""
    return complex(0.0, math.pi * n * w0 * w0 / lam)


def q_from(w, R, lam, n=1.0):
    """q from the beam radius w and wavefront radius R (inf = flat): 1/q = 1/R - j lam/(pi n w^2)."""
    inv_r = 1.0 / R if (math.isfinite(R) and R != 0) else 0.0
    return 1.0 / complex(inv_r, -lam / (math.pi * n * w * w))


def q_apply(M, q):
    """ABCD law q2 = (A q + B)/(C q + D) (2x2 or the 2x2 part of a 3x3)."""
    M = np.asarray(M, float)
    return (q * M[0, 0] + M[0, 1]) / (q * M[1, 0] + M[1, 1])


def beam(q, lam, n=1.0):
    """Beam described by q: dict w (radius), R (inf when flat), z (= Re q, distance PAST the waist), zR, w0."""
    iq = 1.0 / q
    zR = q.imag
    w0 = math.sqrt(max(0.0, zR) * lam / (math.pi * n))
    w = math.sqrt(-lam / (math.pi * n * iq.imag)) if iq.imag < 0 else math.nan
    R = INF if abs(iq.real) < 1e-300 else 1.0 / iq.real
    return {"w": w, "R": R, "z": q.real, "zR": zR, "w0": w0}


def gouy(M, q1):
    """Gouy phase picked up through the system M by a beam entering with q1: psi = -arg(A + B/q1) (rad, in (-pi, pi])."""
    M = np.asarray(M, float)
    v = M[0, 0] + M[0, 1] / q1
    return -math.atan2(v.imag, v.real)


def trace(q, *mats):
    """Send q through matrices in order; returns (q_out, total Gouy phase summed element by element, so no wrap)."""
    psi = 0.0
    for m in mats:
        psi += gouy(m, q)
        q = q_apply(m, q)
    return q, psi


# =====================================================================================================
# Resonators
# =====================================================================================================
def stability(M):
    """Stability parameter m = (A + D)/2 of a round-trip matrix; the cavity is stable for |m| < 1."""
    M = np.asarray(M, float)
    return (M[0, 0] + M[1, 1]) / 2


def cavity_mode(M, lam=None, n=1.0):
    """Self-consistent q at the reference plane of round-trip matrix M (q = (Aq + B)/(Cq + D)), or None if unstable:
    1/q = (D - A)/(2B) - j sqrt(1 - m^2)/|B|  (the root with Im(1/q) < 0, a confined beam). lam, n are not needed."""
    M = np.asarray(M, float)
    A, B, D = M[0, 0], M[0, 1], M[1, 1]
    m = (A + D) / 2
    if not (abs(m) < 1) or B == 0:
        return None
    return 1.0 / complex((D - A) / (2 * B), -math.sqrt(1 - m * m) / abs(B))


def two_mirror(L, R1, R2, lam, n=1.0):
    """Two-mirror cavity of length L in index n, mirror radii R1, R2 (inf = flat), same length unit as lam (Siegman ch. 19).
    Returns g1 = 1 - L/R1, g2, stable (0 < g1 g2 < 1), edge (g1 g2 = 0 or 1) and, when stable: waist w0, its distance z1
    from mirror 1, spots w1, w2 on the mirrors and the round-trip Gouy phase gouyRT = 2 acos(+-sqrt(g1 g2)) (sign of g1).
    The symmetric confocal cavity (g1 = g2 = 0) is taken as its limit: w0^2 = lam L/(2 pi n) at L/2."""
    g1, g2 = 1 - L / R1, 1 - L / R2
    G, k = g1 * g2, lam * L / (math.pi * n)
    out = {"g1": g1, "g2": g2, "stable": bool(0 < G < 1), "edge": bool(abs(G) < 1e-12 or abs(G - 1) < 1e-12)}
    if abs(g1) < 1e-12 and abs(g2) < 1e-12:
        out.update(stable=True, w0=math.sqrt(k / 2), z1=L / 2, w1=math.sqrt(k), w2=math.sqrt(k), gouyRT=math.pi)
        return out
    if not (0 < G < 1):
        return out
    den = g1 + g2 - 2 * G
    out.update(w0=math.sqrt(k * math.sqrt(G * (1 - G)) / abs(den)), z1=L * g2 * (1 - g1) / den,
               w1=math.sqrt(k * math.sqrt(g2 / (g1 * (1 - G)))), w2=math.sqrt(k * math.sqrt(g1 / (g2 * (1 - G)))),
               gouyRT=2 * math.acos((-1 if g1 < 0 else 1) * math.sqrt(G)))
    return out


def fsr(L_opt_rt):
    """Free spectral range c / (round-trip optical path), path in mm -> Hz (a linear cavity of length L: c/(2nL))."""
    return C_MM / L_opt_rt


def transverse_spacing(psi_rt, fsr_hz):
    """Spacing between TEM_00 and TEM_10 of the same longitudinal order: (psi_rt / 2 pi) * FSR (psi_rt = round-trip Gouy)."""
    return psi_rt / (2 * math.pi) * fsr_hz


# ---- linewidth, finesse and coupling (Airy resonator), as on the beams page ----
G_HALF = 3 - 2 * math.sqrt(2)      # smallest round-trip field survival g at which the Airy curve still has a half maximum


def cavity_line(R1, R2, loss=0.0):
    """Linewidth, finesse and coupling of a resonator with two coupling mirrors of POWER reflectivity R1 (input) and R2
    (output), mirrors lossless (T = 1 - R), and a fraction `loss` of the circulating power lost per round trip elsewhere
    (all fractions 0 ... 1). g = sqrt(R1 R2 (1 - loss)) is the round-trip FIELD survival; with x = (nu - nu_q)/FSR and
    D = (1 - g)^2 + 4 g sin^2(pi x): circulating (just inside M1) T1/D, transmitted T1 T2 sqrt(1 - loss)/D (half of the
    loss between M1 and M2: exact for a standing wave with the loss between the mirrors, an assumption for a ring), reflected ((sqrt(R1) - sqrt(R2 (1 - loss)))^2 + 4 g sin^2(pi x))/D, relative to the input.
    Returns a dict: g, g2; F = FSR/FWHM, exact Airy pi/(2 asin((1 - g)/(2 sqrt g))) (None if g < 3 - 2 sqrt 2: no half
    maximum); Fapprox = pi sqrt(g)/(1 - g) (small-angle textbook form); Florentz = pi/(-ln g) (photon lifetime);
    on resonance buildup, Tres, Rres, absorbed; Tmin, Rmax half way between resonances; coupling "critical" (R1 =
    R2 (1 - loss), judged as |sqrt R1 - sqrt(R2 (1 - loss))| <= 1e-6 (1 - g)), "under" (R1 larger), "over" (R1 smaller),
    "nocavity" (g = 0), "none" (R1 = 1) or "closed" (no loss at all: those resonance numbers are None); gain = 1/g^2, the
    round-trip power gain at laser threshold, gainLn = -ln g^2 (= 2 gamma l in a standing wave, gamma l in a ring, gamma
    the medium's power gain per unit length and l its length).
    Several losses l_i combine as 1 - loss = product(1 - l_i). A fold mirror of reflectivity Rf keeps Rf^2 of the power
    per round trip of a standing-wave cavity (loss 1 - Rf^2), Rf in a ring.
    (Ismail et al., Opt. Express 24, 16366 (2016); Siegman, Lasers; Saleh & Teich, resonators.)"""
    R1, R2, loss = (min(1.0, max(0.0, float(v))) for v in (R1, R2, loss))
    V = 1 - loss
    g2 = R1 * R2 * V
    g, r1, h, T1, T2 = math.sqrt(g2), math.sqrt(R1), math.sqrt(R2 * V), 1 - R1, 1 - R2
    closed = 1 - g < 1e-14
    x = (1 - g) / (2 * math.sqrt(g)) if g > 0 else INF
    F = INF if closed else math.pi / (2 * math.asin(min(1.0, x))) if x <= 1 + 1e-12 else None
    out = {"R1": R1, "R2": R2, "loss": loss, "g": g, "g2": g2, "F": F,
           "Fapprox": INF if closed else math.pi * math.sqrt(g) / (1 - g),
           "Florentz": INF if closed else math.pi / -math.log(g) if g > 0 else 0.0,
           "buildup": None, "Tres": None, "Rres": None, "Tmin": None, "Rmax": None, "absorbed": None, "coupling": "closed",
           "gain": 1 / g2 if g2 > 0 else INF, "gainLn": -math.log(g2) if g2 > 0 else INF}
    if not closed:
        D = (1 - g) ** 2
        Tres, Rres = T1 * T2 * math.sqrt(V) / D, (r1 - h) ** 2 / D
        out.update(buildup=T1 / D, Tres=Tres, Rres=Rres, Tmin=T1 * T2 * math.sqrt(V) / (1 + g) ** 2,
                   Rmax=(r1 + h) ** 2 / (1 + g) ** 2, absorbed=max(0.0, 1 - Tres - Rres),
                   coupling="nocavity" if g == 0 else "none" if T1 == 0 else "critical" if abs(r1 - h) <= 1e-6 * (1 - g)
                   else "under" if r1 > h else "over")
    return out


def airy_at(line, x):
    """Circulating, transmitted and reflected power (fractions of the input) of a cavity_line() at detuning x in FSR."""
    R1, R2, loss, g = (line[k] for k in ("R1", "R2", "loss", "g"))
    V = 1 - loss
    s = 4 * g * math.sin(math.pi * x) ** 2
    D, h = (1 - g) ** 2 + s, math.sqrt(R2 * V)
    if not D > 0:
        return {"circ": None, "T": None, "R": None}
    return {"circ": (1 - R1) / D, "T": (1 - R1) * (1 - R2) * math.sqrt(V) / D, "R": ((math.sqrt(R1) - h) ** 2 + s) / D}


def line_hz(line, fsr_hz, lam_mm):
    """Dimensional numbers of a cavity_line(): nu = c/lambda (Hz, lambda the vacuum wavelength in mm); dnu = FSR/F, the
    Airy FWHM (Hz, None if there is none); tau = t_rt/(-2 ln g), the photon (energy) lifetime in s, t_rt = 1/FSR;
    dnuL = 1/(2 pi tau), the Lorentzian width; Q = nu/dnu; Qtau = 2 pi nu tau."""
    nu, g, F = C_MM / lam_mm, line["g"], line["F"]
    closed = F == INF
    dnu = None if F is None else 0.0 if closed else fsr_hz / F
    tau = INF if closed else 1 / (fsr_hz * -2 * math.log(g)) if g > 0 else 0.0
    dnuL = 0.0 if closed else fsr_hz / line["Florentz"] if g > 0 else INF
    return {"nu": nu, "dnu": dnu, "tau": tau, "dnuL": dnuL,
            "Q": None if dnu is None else nu / dnu if dnu > 0 else INF, "Qtau": 2 * math.pi * nu * tau}


def deg_tolerance(cav, line):
    """The page's degeneracy criterion in FSR: one linewidth (1/F) when cav["deg"] is not "tol" and there is a finite
    width, otherwise the fixed cav["tol"]. Below F = 2 the lines overlap everywhere: "by" is "overlap" and tol 0 (no mode
    singled out). Returns {"tol", "by": "line" | "tol" | "overlap", "fallback"}; use tol in mode_spectrum()."""
    tol = _num(cav.get("tol"), 0.02)
    F = line.get("F") if line else None
    if cav.get("deg") != "tol" and F is not None and F != INF and F > 0:
        if F < 2:
            return {"tol": 0, "by": "overlap", "fallback": False}
        return {"tol": 1 / F, "by": "line", "fallback": False}
    return {"tol": tol, "by": "tol", "fallback": cav.get("deg") != "tol"}


# ---- the beams page's element lists (lengths mm, lambda nm in the input, aoi degrees, tilt mrad) ----
_FIELDS = {"gap": {"d": 100}, "lens": {"f": 100}, "mirror": {"R": 200, "aoi": 0}, "iface": {"n2": 1.5},
           "slab": {"d": 10, "n": 1.5}, "thick": {"R1": 100, "R2": -100, "d": 5, "n": 1.5}, "brew": {"d": 4, "n": 1.76, "ang": "B"}}
_MIS = {"lens", "mirror", "iface", "slab", "thick"}


def _store(x):
    return "inf" if x == INF else "-inf" if x == -INF else x


def _fill_el(e):
    t = e.get("t") if isinstance(e, dict) and e.get("t") in _FIELDS else "gap"
    o = {"t": t}
    for k, d in _FIELDS[t].items():
        v = e.get(k) if isinstance(e, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            o[k] = v
        elif v in ("inf", "-inf"):
            o[k] = v
        else:
            try:
                o[k] = float(v) if math.isfinite(float(v)) else d
            except (TypeError, ValueError):
                o[k] = d
    if t in _MIS:
        o["dx"] = _num(e.get("dx") if isinstance(e, dict) else None, 0)
        o["tilt"] = _num(e.get("tilt") if isinstance(e, dict) else None, 0)
    if t in ("slab", "thick", "brew") and e.get("glass") in ("fs", "bk7", "sapphire", "sf11"):
        o["glass"] = e["glass"]          # dispersion only (pulsed source); never changes n
    return o


def el_info(e, n_in):
    """An element dict of the beams page ({"t": "gap", "d": mm} | lens f | mirror R, aoi (deg) | iface n2 | slab d, n |
    thick R1, R2, d, n | brew d, n, ang (deg or "B"); lens/mirror/slab/thick/iface also dx (mm), tilt (mrad)) in a medium n_in -> dict with steps
    (thin matrices {"Mt","Ms"} or propagation {"p": length, "n": index}), Mt, Ms (2x2 tangential/sagittal), A3 (3x3,
    tangential, with misalignment), len (geometric length), nOut, opt (optical path n*d)."""
    dx, tl = _num(e.get("dx"), 0), _num(e.get("tilt"), 0) * 1e-3
    t = e.get("t")

    def thin(Mt, Ms=None, A3=None, n_out=n_in):
        Ms = Mt if Ms is None else Ms
        return {"steps": [{"Mt": Mt, "Ms": Ms}], "Mt": Mt, "Ms": Ms, "A3": aug(Mt) if A3 is None else A3,
                "len": 0.0, "nOut": n_out, "opt": 0.0}

    if t == "lens":
        f = _num(e.get("f"), 100)
        M = np.eye(2) if f == 0 else lens(f)
        return thin(M, M, misaligned(M, dx, tl))
    if t == "mirror":
        R, a = _num(e.get("R"), INF), _num(e.get("aoi"), 0) * DEG
        return thin(mirror(R, a, "t"), mirror(R, a, "s"), mirror_mis(R, a, "t", dx, tl))
    if t == "iface":
        n2 = _num(e.get("n2"), 1.5)
        M = interface_flat(n_in, n2)
        return thin(M, M, misaligned_len(M, 0, tl, 0), n2)
    if t in ("slab", "thick"):
        d, n = max(0.0, _num(e.get("d"), 0)), _num(e.get("n"), 1.5)
        if t == "slab":
            M, S1, S2 = slab(d, n, n_in), interface_flat(n_in, n), interface_flat(n, n_in)
        else:
            R1, R2 = _num(e.get("R1"), 100), _num(e.get("R2"), -100)
            S1, S2, M = interface_curved(n_in, n, R1), interface_curved(n, n_in, R2), thick_lens(R1, R2, d, n, n_in)
        return {"steps": [{"Mt": S1, "Ms": S1}, {"p": d, "n": n}, {"Mt": S2, "Ms": S2}], "Mt": M, "Ms": M,
                "A3": misaligned_len(M, dx, tl, d), "len": d, "nOut": n_in, "opt": d * n}
    if t == "brew":
        d, n = max(0.0, _num(e.get("d"), 0)), _num(e.get("n"), 1.76)
        B = _brew_info(d, n, e.get("ang"), n_in)
        Mt, Ms = B["outT"] @ prop(B["L"]) @ B["inT"], B["outS"] @ prop(B["L"]) @ B["inS"]
        return {"steps": [{"Mt": B["inT"], "Ms": B["inS"]}, {"p": B["L"], "n": n}, {"Mt": B["outT"], "Ms": B["outS"]}], "Mt": Mt, "Ms": Ms,
                "A3": aug(Mt), "len": B["L"], "nOut": n_in, "opt": B["L"] * n, "brew": B}
    d = max(0.0, _num(e.get("d"), 0))
    M = prop(d)
    return {"steps": [{"p": d, "n": n_in}], "Mt": M, "Ms": M, "A3": aug(M), "len": d, "nOut": n_in, "opt": d * n_in}


def trace_bench(start, els):
    """Trace a beam through a list of element dicts. start: {"lam" (mm), "n", "qt", "qs" (complex), "x" (mm), "th" (rad)}.
    Returns Mt, Ms, M3 (system matrices), qt, qs (output), gt, gs (Gouy phases summed over the free-space pieces, no
    wrap), X (output ray [x, theta, 1]), z (length), opt (optical path), n (index at the end), marks (per element: qin, qout,
    nIn, nOut, z0, z1), segs (free-space pieces: z0, z1, n, q at the start, element number)."""
    z, n, qt, qs, gt, gs = 0.0, start["n"], start["qt"], start["qs"], 0.0, 0.0
    X = np.array([start.get("x", 0.0) or 0.0, start.get("th", 0.0) or 0.0, 1.0])
    Mt, Ms, M3, opt, marks, segs = np.eye(2), np.eye(2), np.eye(3), 0.0, [], []
    for i, e in enumerate(els):
        info, z0, qin, n_in = el_info(e, n), z, (qt, qs), n
        X = info["A3"] @ X
        for s in info["steps"]:
            if "p" in s:
                if s["p"] > 0:
                    segs.append({"z0": z, "z1": z + s["p"], "n": s["n"], "qt": qt, "qs": qs, "el": i})
                    gt += gouy(prop(s["p"]), qt)
                    gs += gouy(prop(s["p"]), qs)
                    qt, qs, z = qt + s["p"], qs + s["p"], z + s["p"]
            else:
                qt, qs = q_apply(s["Mt"], qt), q_apply(s["Ms"], qs)
        n = info["nOut"]
        opt += info["opt"]
        Mt, Ms, M3 = info["Mt"] @ Mt, info["Ms"] @ Ms, info["A3"] @ M3
        marks.append({"i": i, "t": e.get("t"), "z0": z0, "z1": z, "qin": qin, "qout": (qt, qs), "nIn": n_in, "nOut": n})
    return {"Mt": Mt, "Ms": Ms, "M3": M3, "qt": qt, "qs": qs, "gt": gt, "gs": gs, "X": X, "z": z, "opt": opt, "n": n,
            "marks": marks, "segs": segs, "lam": start["lam"]}


def _rev_el(e, n_before):
    if e["t"] == "iface":
        return {"t": "iface", "n2": n_before}
    if e["t"] == "thick":
        return {**e, "R1": _store(-_num(e.get("R2"), -100)), "R2": _store(-_num(e.get("R1"), 100)), "dx": 0, "tilt": 0}
    return {**e, "dx": 0, "tilt": 0}


def cavity_setup(cav):
    """Round trip of a cavity of the beams page. cav: {"kind": "two", "L", "R1", "R2", "n"} | {"kind": "linear", "els":
    [mirror, ..., mirror]} | {"kind": "ring", "ringEls" or "els": one loop}. Reference plane just after M1 (start of list).
    Returns {"n0", "pass", "rt", "M1", ...} or {"err": text}."""
    n0 = _num(cav.get("n"), 1)
    n0 = n0 if n0 > 0 else 1.0

    def clean(e):
        o = _fill_el(e)
        if "dx" in o:
            o["dx"], o["tilt"] = 0, 0
        return o
    if cav.get("kind") == "two":
        R1, R2 = _num(cav.get("R1"), 100), _num(cav.get("R2"), 100)
        L = _num(cav.get("L"), 50) if _num(cav.get("L"), 50) > 0 else 1.0
        M1 = {"t": "mirror", "R": _store(R1), "aoi": 0, "dx": 0, "tilt": 0}
        M2 = {"t": "mirror", "R": _store(R2), "aoi": 0, "dx": 0, "tilt": 0}
        g = {"t": "gap", "d": L}
        return {"n0": n0, "pass": [g, M2], "rt": [g, M2, g, M1], "M1": M1, "names": True, "linear": True}
    src = cav.get("ringEls") if cav.get("kind") == "ring" and cav.get("ringEls") else cav.get("els")
    els = [clean(e) for e in (src if isinstance(src, list) else [])]
    if cav.get("kind") == "ring":
        if not any(e["t"] != "gap" or _num(e.get("d")) > 0 for e in els):
            return {"err": "Add the elements of one loop (mirrors and the spaces between them)."}
        return {"n0": n0, "pass": els, "rt": els, "M1": None, "ring": True}
    if len(els) < 2 or els[0]["t"] != "mirror" or els[-1]["t"] != "mirror":
        return {"err": "A standing-wave cavity starts and ends with a mirror: element 1 is M1, the last one is M2."}
    inner, M1, M2, nb, n = els[1:-1], els[0], els[-1], [], n0
    for e in inner:
        nb.append(n)
        n = el_info(e, n)["nOut"]
    back = [_rev_el(e, nb[i]) for i, e in enumerate(inner)][::-1]
    return {"n0": n0, "pass": inner + [M2], "rt": inner + [M2] + back + [M1], "M1": M1, "linear": True}


def analyze_cavity(cav):
    """Round-trip analysis of a beams-page cavity (cav also has "lam" in nm; lengths mm, aoi deg). Returns lam (mm), Mt, Ms,
    mt, ms (stability per plane), qt, qs (mode at the reference plane, or None), FSR (Hz), Lopt (mm), psiT, psiS (round-trip
    Gouy phases, summed along the path), dT, dS (transverse-mode spacing, Hz), spots [(name, w_t, w_s)] on the mirrors."""
    lam = _num(cav.get("lam"), 1064) * 1e-6
    C = cavity_setup(cav)
    if "err" in C:
        return {"err": C["err"], "lam": lam}
    n, Mt, Ms, Lopt, Lgeo = C["n0"], np.eye(2), np.eye(2), 0.0, 0.0
    for e in C["rt"]:
        I = el_info(e, n)
        Mt, Ms, Lopt, Lgeo, n = I["Mt"] @ Mt, I["Ms"] @ Ms, Lopt + I["opt"], Lgeo + I["len"], I["nOut"]
    mt, ms, scale = stability(Mt), stability(Ms), max(Lgeo, 1e-9)

    def plane(M, m):
        degen = abs(M[0, 1]) < 1e-9 * scale and abs(M[1, 0]) * scale < 1e-9
        st = abs(m) < 1 - 1e-12 and not degen
        return {"m": m, "edge": abs(abs(m) - 1) < 1e-9, "degen": degen, "stable": st, "q": cavity_mode(M) if st else None}
    pt, ps = plane(Mt, mt), plane(Ms, ms)
    tm = None
    if cav.get("kind") == "two":
        tm = two_mirror(_num(cav.get("L"), 50), _num(cav.get("R1"), 100), _num(cav.get("R2"), 100), lam, C["n0"])
        if tm["stable"] and tm.get("w0", 0) > 0:
            q = complex(-tm["z1"], math.pi * C["n0"] * tm["w0"] ** 2 / lam)
            pt["q"] = ps["q"] = q
            pt["stable"] = ps["stable"] = True
    res = {"lam": lam, "n0": C["n0"], "Mt": Mt, "Ms": Ms, "mt": mt, "ms": ms, "pt": pt, "ps": ps, "tm": tm,
           "qt": pt["q"], "qs": ps["q"], "Lopt": Lopt, "Lgeo": Lgeo, "FSR": C_MM / Lopt, "kind": cav.get("kind"), "C": C}
    if not (pt["q"] and ps["q"]):
        return res
    start = {"lam": lam, "n": C["n0"], "qt": pt["q"], "qs": ps["q"], "x": 0.0, "th": 0.0}
    rtr = trace_bench(start, C["rt"])
    res["psiT"], res["psiS"] = rtr["gt"], rtr["gs"]
    res["dT"], res["dS"] = transverse_spacing(res["psiT"], res["FSR"]), transverse_spacing(res["psiS"], res["FSR"])
    tr = trace_bench(start, C["pass"])
    spots = []
    if C["M1"]:
        spots.append(("M1", beam(pt["q"], lam, C["n0"])["w"], beam(ps["q"], lam, C["n0"])["w"]))
    for j, mk in enumerate(tr["marks"]):
        if mk["t"] == "mirror":
            spots.append((str(j), beam(mk["qin"][0], lam, mk["nIn"])["w"], beam(mk["qin"][1], lam, mk["nIn"])["w"]))
    res["spots"], res["trace"] = spots, tr
    return res


def mode_spectrum(psiT, psiS, tol, maxN):
    """TEM_mn frequencies relative to TEM_00 in units of the FSR, f = (m psiT + n psiS)/2 pi, orders N = m + n = 1..maxN;
    'near' flags a mode within tol*FSR of some TEM_00 (dq = nearest whole number). Round beams list each order once."""
    out, rnd = [], abs(psiT - psiS) < 1e-9
    for N in range(1, maxN + 1):
        for m in range(N, -1, -1):
            nn = N - m
            if rnd and nn > 0:
                continue
            f = (m * psiT + nn * psiS) / (2 * math.pi)
            dq = math.floor(f + 0.5)          # JS Math.round
            out.append({"m": m, "n": nn, "N": N, "f": f, "dq": dq, "off": f - dq, "near": abs(f - dq) < tol, "round": rnd})
    return out


# ---- resonator misalignment (mirror tilts), as on the beams page ----
def two_mirror_tilt(L, R1, R2, a1, a2):
    """Axis of a two-mirror cavity whose mirrors are tilted by a1, a2 (rad; + turns a mirror so that the beam it reflects -
    for M2 the returning beam - leaves towards +x): x1 = L (g2 a1 + a2)/(1 - g1 g2), x2 = L (a1 + g1 a2)/(1 - g1 g2) at the mirrors, slope
    (x2 - x1)/L. It is the line through the two centres of curvature."""
    g1, g2 = 1 - L / R1, 1 - L / R2
    D = 1 - g1 * g2
    x1, x2 = L * (g2 * a1 + a2) / D, L * (a1 + g1 * a2) / D
    return {"x1": x1, "x2": x2, "slope": (x2 - x1) / L}


def cavity_tilt(cav):
    """One tilt of 1 mrad per mirror -> the resonator's own axis at every mirror, for a beams-page cavity.
    The periodic ray of the augmented round trip: v = p (M v + E), det(I - p M) = 2 - p (A + D); p = -1 only in the plane
    ("t") of a ring with an odd number of mirrors (one round trip mirrors the beam left-right), else +1. A mirror tilted
    in the plane kicks by 2 a, out of the plane by 2 a cos(aoi); a fold mirror of a standing-wave cavity is met twice.
    Returns {"mirrors": [{"name", "i", "R", "aoi"}], "flip", "plane": {"t": P, "s": P}} with P = None if that plane has no
    stable mode, else {"m": [for the tilted mirror j: [for mirror k: {"x" (mm per mrad), "th" (mrad per mrad), "xb"
    (position at the return hit or None)}]], "w": spot radii (mm), "rel": per j the largest |x|/w, "worst", "sign": p}.
    Not modelled: tilted lenses or plates, shifted mirrors, apertures, changes of the mode shape."""
    a = analyze_cavity(cav)
    if "err" in a:
        return {"err": a["err"]}
    C = a["C"]
    ring = bool(C.get("ring"))
    if cav.get("kind") == "two":
        mirrors = [{"i": 0, "name": "M1", "e": C["M1"]}, {"i": 1, "name": "M2", "e": C["rt"][1]}]

        def hit(k):
            return 1 if k == 1 else 0 if k == 3 else -1
    else:
        els = C["rt"] if ring else [C["M1"], *C["pass"]]
        n_el, mirrors = len(els), []
        for i, e in enumerate(els):
            if e["t"] == "mirror":
                name = "M1" if not ring and i == 0 else "M2" if not ring and i == n_el - 1 else str(i + 1)
                mirrors.append({"i": i, "name": name, "e": e})
        m = n_el - 2

        def hit(k):          # rt = inner, M2, inner reversed, M1
            i = k if ring else k + 1 if k < m else n_el - 1 if k == m else 2 * m + 1 - k if k <= 2 * m else 0
            return next((j for j, o in enumerate(mirrors) if o["i"] == i), -1)
    flip = ring and len(mirrors) % 2 == 1
    out = {"mirrors": [{"name": o["name"], "i": o["i"], "R": _num(o["e"].get("R"), INF), "aoi": _num(o["e"].get("aoi"), 0)} for o in mirrors],
           "ring": ring, "flip": flip, "plane": {"t": None, "s": None}}
    if not mirrors:
        return {**out, "err": "No mirrors in the cavity."}
    steps, n = [], C["n0"]
    for e in C["rt"]:
        I = el_info(e, n)
        steps.append((I, e))
        n = I["nOut"]
    for p in ("t", "s"):
        P = a["pt" if p == "t" else "ps"]
        if not P["q"]:
            continue
        key = "Mt" if p == "t" else "Ms"
        sign = -1 if flip and p == "t" else 1
        w, q, nn = [None] * len(mirrors), P["q"], C["n0"]
        for k, (I, e) in enumerate(steps):
            j = hit(k)
            if j >= 0 and w[j] is None:
                w[j] = beam(q, a["lam"], nn)["w"]
            q, nn = q_apply(I[key], q), I["nOut"]
        rows = [None] * len(mirrors)
        for j in range(len(mirrors)):
            mats = [mirror_mis(_num(e.get("R"), INF), _num(e.get("aoi"), 0) * DEG, p, 0, 1e-3, p == "s") if hit(k) == j else aug(I[key])
                    for k, (I, e) in enumerate(steps)]
            T = system(*mats)
            A = np.eye(2) - sign * T[:2, :2]
            det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
            if not abs(det) > 1e-12:
                continue
            E, F = sign * T[0, 2], sign * T[1, 2]
            v = np.array([(E * A[1, 1] - A[0, 1] * F) / det, (A[0, 0] * F - A[1, 0] * E) / det, 1.0])
            seen = [None] * len(mirrors)
            for k, M in enumerate(mats):
                before, v = v, M @ v
                h = hit(k)
                if h < 0:
                    continue
                name = mirrors[h]["name"]
                th = (before if not ring and name == "M2" else v)[1] / 1e-3
                if not ring and name == "M1":
                    seen[h] = {"x": v[0], "th": v[1] / 1e-3, "xb": None}
                elif seen[h] is None:
                    seen[h] = {"x": v[0], "th": th, "xb": None}
                else:
                    seen[h]["xb"] = v[0]
            rows[j] = seen
        rel = [max(abs(o["x"]) / w[k] if o and w[k] > 0 else 0 for k, o in enumerate(row)) if row else None for row in rows]
        worst = max(rel) if all(v is not None for v in rel) else None
        out["plane"][p] = {"m": rows, "w": w, "rel": rel, "worst": worst, "sign": sign}
    return out


# ---- stability scan, as on the beams page ----
def _list_key(cav):
    return "ringEls" if cav.get("kind") == "ring" else "els"


def scan_get(cav, key):
    """The swept quantity: "L", "R1", "R2" (two mirrors), "e<i>.<field>" (element i of the list, from 0) or "folds" (all
    fold-mirror angles of incidence)."""
    if key == "folds":
        i = _fold_idx(cav)
        return _num(cav[_list_key(cav)][i[0]].get("aoi"), 0) if i else math.nan
    if key.startswith("e"):
        i, f = key[1:].split(".")
        return _num(cav[_list_key(cav)][int(i)].get(f), math.nan)
    return _num(cav.get(key), 50 if key == "L" else 100)


def _fold_idx(cav):
    a = cav.get(_list_key(cav)) or []
    return [i for i, e in enumerate(a) if e["t"] == "mirror" and (cav.get("kind") == "ring" or 0 < i < len(a) - 1)]


def scan_set(cav, key, v):
    """A copy of the cavity with the swept quantity set to v."""
    o = dict(cav)
    if cav.get("kind") == "two":
        o[key] = _store(v)
        return o
    L = _list_key(cav)
    if key == "folds":
        idx = _fold_idx(cav)
        o[L] = [{**e, "aoi": v} if i in idx else e for i, e in enumerate(cav[L])]
    else:
        i, f = key[1:].split(".")
        o[L] = [{**e, f: _store(v)} if k == int(i) else e for k, e in enumerate(cav[L])]
    return o


def _scan_clamp(key, x, span):
    if key == "folds" or key.endswith("aoi") or key.endswith("ang"):
        return min(89, max(0, x))
    if key == "L" or key.endswith(".d"):
        return max(x, 1e-9 * span if key == "L" else 0)
    return 1e-9 * span if abs(x) < 1e-9 * span else x


def scan_m(cav):
    """(m_t, m_s) = (A + D)/2 of the round trip; nan if the list is not a cavity."""
    C = cavity_setup(cav)
    if "err" in C:
        return math.nan, math.nan
    n, Mt, Ms = C["n0"], np.eye(2), np.eye(2)
    for e in C["rt"]:
        I = el_info(e, n)
        if I.get("brew", {}).get("tir"):
            return math.nan, math.nan          # total internal reflection: no beam
        Mt, Ms, n = I["Mt"] @ Mt, I["Ms"] @ Ms, I["nOut"]
    return stability(Mt), stability(Ms)


def _scan_kind(key):
    angle = key == "folds" or key.endswith("aoi")
    inv = key in ("R", "R1", "R2") or key.endswith((".R", ".R1", ".R2", ".f"))
    return angle, inv


def _scan_form(cav, key, plane):
    """m(u) of one plane as a polynomial: every element matrix is affine in u (u = a length; 1/R or 1/f; for angles of
    incidence 1/cos in the tangential and cos in the sagittal plane). None if the quantity has no such form."""
    angle, inv = _scan_kind(key)
    if not (angle or inv or key == "L" or key.endswith(".d")):
        return None
    if angle:
        to_u = (lambda x: 1 / math.cos(x * DEG)) if plane == "t" else (lambda x: math.cos(x * DEG))
        from_u = lambda u: math.acos(max(-1.0, min(1.0, 1 / u if plane == "t" else u))) / DEG
    elif inv:
        to_u = from_u = lambda x: 1 / x
    else:
        to_u = from_u = lambda x: x
    probe = (0, 60) if angle else (100, 50) if inv else (1, 2)
    C = [cavity_setup(scan_set(cav, key, x)) for x in probe]
    if "err" in C[0] or "err" in C[1]:
        return None
    u1, u2, steps, n, deg = to_u(probe[0]), to_u(probe[1]), [], C[0]["n0"], 0
    for k in range(len(C[0]["rt"])):
        I = [el_info(C[0]["rt"][k], n), el_info(C[1]["rt"][k], n)]
        E = [[float(v) for v in o["Mt" if plane == "t" else "Ms"].flat] for o in I]
        M1 = [(E[1][j] - v) / (u2 - u1) for j, v in enumerate(E[0])]
        moves = any(v != 0 for v in M1)
        deg += moves
        steps.append(([v - u1 * M1[j] for j, v in enumerate(E[0])], M1 if moves else None))
        n = I[0]["nOut"]
    return {"steps": steps, "deg": deg, "to_u": to_u, "from_u": from_u, "angle": angle, "inv": inv}


def _scan_poly(F, u, k=0):
    """The k-th Taylor coefficient of m at u."""
    def mul(a, b):
        return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]]
    J = [[1.0, 0.0, 0.0, 1.0]] + [[0.0] * 4 for _ in range(k)]
    for M0, M1 in F["steps"]:
        A = [v + u * M1[i] for i, v in enumerate(M0)] if M1 else M0
        for j in range(k, -1, -1):
            p = mul(A, J[j])
            if M1 and j:
                p = [x + y for x, y in zip(p, mul(M1, J[j - 1]))]
            J[j] = p
    return (J[k][0] + J[k][3]) / 2


def _scan_roots_u(F, a, b):
    """All u in [a, b] where m(u) = +1 or -1: isolated between the roots of m', those between the roots of m'', ..."""
    def sweep(g, pts, zero):
        out, v = [], [g(p) for p in pts]
        for i in range(len(pts)):
            if abs(v[i]) <= zero:
                out.append(pts[i])
                v[i] = 0
            if i and v[i] * v[i - 1] < 0:
                lo, hi, neg = pts[i - 1], pts[i], v[i - 1] < 0
                for _ in range(200):
                    c = (lo + hi) / 2
                    if c <= lo or c >= hi:
                        break
                    if (g(c) < 0) == neg:
                        lo = c
                    else:
                        hi = c
                out.append((lo + hi) / 2)
        return out
    crit = []
    for k in range(F["deg"] - 1, 0, -1):
        crit = sorted(sweep(lambda u, k=k: _scan_poly(F, u, k), [a, *crit, b], 0))
    pts = [a, *[u for u in crit if a < u < b], b]
    return sorted(sweep(lambda u: _scan_poly(F, u) - 1, pts, 1e-10) + sweep(lambda u: _scan_poly(F, u) + 1, pts, 1e-10))


def _is_stable(m):
    return abs(m) < 1 - 1e-12


def scan_plane(cav, key, lo, hi, plane="t"):
    """One plane ("t" or "s") while one quantity (see scan_get) runs over [lo, hi]: {"edges" (stability changes), "touch"
    (|m| reaches 1 inside a stable range), "bands" (stable intervals), "openLo", "openHi" (stable beyond that end)}."""
    j, span, F = 0 if plane == "t" else 1, hi - lo, _scan_form(cav, key, plane)

    def stable_at(x):
        return _is_stable(scan_m(scan_set(cav, key, _scan_clamp(key, x, span)))[j])
    roots, breaks = [], []
    if F:
        if F["inv"] and lo < 0 < hi:
            parts = [(lo, -1e-9 * span), (1e-9 * span, hi)]
            breaks = [0.0]
        elif F["inv"]:
            parts = [(_scan_clamp(key, lo, span), _scan_clamp(key, hi, span))]
        else:
            parts = [(lo, hi)]
        for a, b in parts:
            if b > a:
                u = sorted((F["to_u"](a), F["to_u"](b)))
                roots += [F["from_u"](r) for r in _scan_roots_u(F, u[0], u[1])]
    else:                       # no polynomial form (a plate angle): sample finely and bisect where stability changes
        N, p = 2000, stable_at(lo)
        for i in range(1, N + 1):
            x = lo + span * i / N
            s = stable_at(x)
            if s != p:
                a, b = lo + span * (i - 1) / N, x
                for _ in range(60):
                    c = (a + b) / 2
                    if stable_at(c) == p:
                        a = c
                    else:
                        b = c
                roots.append((a + b) / 2)
            p = s

    def tol(x):
        return 1e-9 * max(1e-3 * span, min(span, abs(x)))
    roots.sort()
    inner = []
    for x in sorted(roots + breaks):
        if lo + tol(lo) < x < hi - tol(hi) and not (inner and x - inner[-1] <= tol(x)):
            inner.append(x)
    cuts = [lo, *inner, hi]
    st = [stable_at(a + 0.381966 * (b - a)) for a, b in zip(cuts, cuts[1:])]
    edges, touch, bands = [], [], []
    for i, s in enumerate(st):
        if s:
            if i and st[i - 1]:
                bands[-1][1] = cuts[i + 1]
            else:
                bands.append([cuts[i], cuts[i + 1]])
    for i in range(1, len(st)):
        if st[i] and st[i - 1]:
            touch.append(cuts[i])
        elif st[i] != st[i - 1]:
            edges.append(cuts[i])
    opened = []
    for x, d, inside in ((lo, -1e-4 * span, st[0]), (hi, 1e-4 * span, st[-1])):
        o = bool(F and inside and not (F["inv"] and x == 0) and not ((key == "L" or key.endswith(".d") or F["angle"]) and x + d < 0)
                 and _is_stable(_scan_poly(F, F["to_u"](x + d))))
        if o and any(abs(r - x) <= 1e-6 * span for r in roots):
            touch.append(x)
        opened.append(o)
    return {"edges": edges, "touch": sorted(touch), "bands": bands, "openLo": opened[0], "openHi": opened[1]}


def stability_scan(cav, key, lo, hi):
    """Stable ranges of both planes while one quantity (see scan_get) runs from lo to hi: {"t": scan_plane(...), "s": ...}."""
    return {p: scan_plane(cav, key, lo, hi, p) for p in "ts"}


# =====================================================================================================
# Mode matching
# =====================================================================================================
# ---- pulsed source, as on the beams page (durations fs = intensity FWHM, GDD fs^2, energy J, spot radii mm) ----
# The pulse maths mirrors the pages' shared PULSE code. n^2 = 1 + sum B l^2/(l^2 - C), l in um (Malitson: fused silica and
# sapphire, ordinary; Schott: N-BK7, N-SF11); "range" = validity of the fit in um.
C0 = 299792458.0
PULSE_SHAPES = {
    "gauss": {"peak": 2 * math.sqrt(math.log(2) / math.pi)},        # peak power = peak * E / tau
    "sech2": {"peak": math.acosh(math.sqrt(2))},
}
GLASS = {
    "fs": {"B": (0.6961663, 0.4079426, 0.8974794), "C": (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2), "range": (0.21, 3.7)},
    "bk7": {"B": (1.03961212, 0.231792344, 1.01046945), "C": (0.00600069867, 0.0200179144, 103.560653), "range": (0.31, 2.5)},
    "sapphire": {"B": (1.4313493, 0.65054713, 5.3414021), "C": (0.0726631 ** 2, 0.1193242 ** 2, 18.028251 ** 2), "range": (0.2, 5)},
    "sf11": {"B": (1.73759695, 0.313747346, 1.89878101), "C": (0.013188707, 0.0623068142, 155.23629), "range": (0.37, 2.5)},
}


def glass_index(key, um):
    g, l2, s = GLASS[key], um * um, 0.0
    for b, c in zip(g["B"], g["C"]):
        s = s + b * l2 / (l2 - c)
    return math.sqrt(1 + s)


def glass_dispersion(key, lam_nm):
    """Index n, group index ng, GVD (fs^2/mm) and third order (fs^3/mm) of a glass at the vacuum wavelength lam_nm, from
    k(w) = n(w) w/c by central differences; None outside the range of the Sellmeier fit."""
    um = lam_nm / 1000
    if not GLASS[key]["range"][0] <= um <= GLASS[key]["range"][1]:
        return None
    w0 = 2 * math.pi * C0 / (lam_nm * 1e-9)
    h = w0 * 2e-3

    def f(j):
        w = w0 + j * h
        return glass_index(key, 2 * math.pi * C0 / w * 1e6) * w / C0
    k1 = (-f(2) + 8 * f(1) - 8 * f(-1) + f(-2)) / (12 * h)
    k2 = (-f(2) + 16 * f(1) - 30 * f(0) + 16 * f(-1) - f(-2)) / (12 * h * h)
    k3 = (-f(3) + 8 * f(2) - 13 * f(1) + 13 * f(-1) - 8 * f(-2) + f(-3)) / (8 * h ** 3)
    return {"n": glass_index(key, um), "ng": k1 * C0, "gvd": k2 * 1e27, "tod": k3 * 1e42}


def gauss_out(tau, phi2):
    """Duration of a transform-limited Gaussian after group delay dispersion phi2."""
    return tau * math.sqrt(1 + (4 * math.log(2) * phi2 / (tau * tau)) ** 2)


def _fwhm(x, y):
    m = int(np.argmax(y))
    h = y[m] / 2

    def cross(d):
        i = m
        while 0 <= i + d < len(y):
            if y[i + d] < h:
                return x[i] + (x[i + d] - x[i]) * (y[i] - h) / (y[i] - y[i + d])
            i += d
        return math.nan
    return float(cross(1) - cross(-1))


def pulse_after(shape, tau, phi2):
    """A transform-limited pulse after GDD phi2 (fs^2): {"tau": FWHM (fs), "peak": peak power / input peak power}.
    Gaussian: closed form. sech^2: numerically (FFT, time window doubled until the light stays off its edges); NaN when it
    would need more than 131072 points."""
    x = abs(phi2)
    if not x > 0:
        return {"tau": tau, "peak": 1.0}
    if shape != "sech2":
        t = gauss_out(tau, x)
        return {"tau": t, "peak": tau / t}
    min_n, max_n, span, dt0 = 8192, 131072, 8 * gauss_out(tau, x), tau / 12
    N = min_n
    while N * dt0 < span and N < max_n:
        N *= 2
    T = max(N * dt0, span)
    if T / N > tau / 6:
        return {"tau": math.nan, "peak": math.nan}
    while True:
        dt = T / N
        t = (np.arange(N) - N / 2) * dt
        with np.errstate(over="ignore"):
            F = np.fft.fft(1 / np.cosh(2 * math.acosh(math.sqrt(2)) * (t / tau)))
        w = np.where(np.arange(N) < N / 2, np.arange(N), np.arange(N) - N) * (2 * math.pi / T)
        H = np.where(np.abs(F) ** 2 > 1e-24 * N * N, np.exp(-1j * x * w * w / 2), 0)
        I = np.abs(np.fft.ifft(F * H)) ** 2
        edge = I[:N // 16].sum() + I[N - N // 16:].sum()
        if edge > 1e-3 * I.sum() and N < max_n and 2 * T / (2 * N) <= tau / 6:
            T, N = 2 * T, 2 * N
            continue
        return {"tau": _fwhm(t, I), "peak": float(I.max())}


def el_dispersion(e, n_in, lam_nm):
    """GDD (fs^2), third order (fs^3) and group path (mm; without a glass the optical path n d) of one element in a medium
    n_in. Only slabs, thick lenses (path d) and Brewster plates (path d/cos theta') with e["glass"] in GLASS disperse; the
    beam optics keeps using e["n"]."""
    I = el_info(e, n_in)
    key = e.get("glass") if e.get("t") in ("slab", "thick", "brew") and e.get("glass") in GLASS else None
    d = glass_dispersion(key, lam_nm) if key else None
    return {"gdd": d["gvd"] * I["len"] if d else 0.0, "tod": d["tod"] * I["len"] if d else 0.0,
            "gpath": d["ng"] * I["len"] if d else I["opt"], "len": I["len"], "nOut": I["nOut"]}


def list_dispersion(els, n0, lam_nm):
    n, items = _num(n0, 1), []
    for e in els:
        items.append(el_dispersion(e, n, lam_nm))
        n = items[-1]["nOut"]
    return {"items": items, **{k: sum(x[k] for x in items) for k in ("gdd", "tod", "gpath")}}


def _beam_at(tr, z):
    s = tr["segs"][0]
    for c in tr["segs"]:
        if c["z0"] <= z + 1e-12:
            s = c
        else:
            break
    dz = min(max(z - s["z0"], 0), s["z1"] - s["z0"])
    return {"z": s["z0"] + dz, "el": s["el"], "wt": beam(s["qt"] + dz, tr["lam"], s["n"])["w"], "ws": beam(s["qs"] + dz, tr["lam"], s["n"])["w"]}


def tightest(tr, el=None):
    """Smallest w_t w_s of a trace_bench result, over all free-space pieces or those inside element number el (0-based):
    {"z", "wt", "ws"} or None."""
    best = None
    for s in tr["segs"]:
        if el is not None and s["el"] != el:
            continue
        L = s["z1"] - s["z0"]

        def at(dz):
            wt, ws = beam(s["qt"] + dz, tr["lam"], s["n"])["w"], beam(s["qs"] + dz, tr["lam"], s["n"])["w"]
            return {"dz": dz, "wt": wt, "ws": ws, "a": wt * ws}
        cand = [L * j / 64 for j in range(65)] + [-q.real for q in (s["qt"], s["qs"]) if 0 < -q.real < L]
        b = None
        for dz in cand:
            c = at(dz)
            if b is None or c["a"] < b["a"]:
                b = c
        h = L / 64
        for _ in range(30):
            for dz in (max(0, b["dz"] - h), min(L, b["dz"] + h)):
                c = at(dz)
                if c["a"] < b["a"]:
                    b = c
            h /= 2
        if best is None or b["a"] < best["a"]:
            best = {"z": s["z0"] + b["dz"], "wt": b["wt"], "ws": b["ws"], "a": b["a"]}
    return best


def find_waists(tr):
    """Waists inside the traced range of a trace_bench result: [{"z", "w0", "plane": "t" | "s"}]."""
    out, eps = [], 1e-9 * max(1, tr["z"])
    for s in tr["segs"]:
        for p, q in (("t", s["qt"]), ("s", s["qs"])):
            zw = s["z0"] - q.real
            if zw < s["z0"] - eps or zw > s["z1"] + eps:
                continue
            w0 = beam(q, tr["lam"], s["n"])["w0"]
            if not any(o["plane"] == p and abs(o["z"] - zw) <= eps * 10 and abs(o["w0"] - w0) <= 1e-9 * w0 for o in out):
                out.append({"z": zw, "w0": w0, "plane": p})
    return out


def on_spot(E, tau, shape, phi2, wt, ws):
    """A pulse of energy E (J), input duration tau (fs), after phi2, on a spot with radii wt, ws (mm): duration, peak power P
    (W), peak fluence F = 2E/(pi wt ws) (J/cm^2) and peak intensity I = 2P/(pi wt ws) (W/cm^2), across the beam."""
    a = pulse_after(shape, tau, phi2)
    P = PULSE_SHAPES[shape]["peak"] * E / (tau * 1e-15) * a["peak"]
    A = math.pi * wt * ws * 1e-2          # cm^2
    return {"gdd": phi2, "tau": a["tau"], "P": P, "F": 2 * E / A, "I": 2 * P / A, "wt": wt, "ws": ws}


def _pulse_input(s):
    return {"shape": "sech2" if s.get("pshape") == "sech2" else "gauss", "tau": _num(s.get("ptau"), 100), "rep": _num(s.get("prep"), 80) * 1e6,
            "P": max(0.0, _num(s.get("pavg"), 0.5)), "lam": _num(s.get("lam"), 1064)}


def pulse_beam(b):
    """Beam mode with the pulsed source. b: the beams page's input beam, {"lam" (nm), "n0", "w0" (um), "zw" (mm), "els",
    "pshape": "gauss" | "sech2", "ptau" (fs), "prep" (MHz), "pavg" (W)} (or "inMode": "wr" with "w" (um), "R" (mm)).
    Returns E (J), P0 (W), gdd (fs^2), tauOut (fs), rows (input, every optic, waists, end; sorted by z), top (highest
    fluence on the line) and at(z)."""
    src = _pulse_input(b)
    lam, n0 = src["lam"] * 1e-6, _num(b.get("n0"), 1)
    if b.get("inMode") == "wr":
        q = q_from(_num(b.get("w"), 500) * 1e-3, _num(b.get("R"), INF), lam, n0)
    else:
        w0 = _num(b.get("w0"), 500) * 1e-3
        q = complex(-_num(b.get("zw"), 0), math.pi * n0 * w0 * w0 / lam)
    els = b["els"]
    tr = trace_bench({"lam": lam, "n": n0, "qt": q, "qs": q}, els)
    D = list_dispersion(els, n0, src["lam"])
    cum = [0.0]
    for x in D["items"]:
        cum.append(cum[-1] + x["gdd"])
    E = src["P"] / src["rep"]

    def gdd_in(z, i):
        mk = tr["marks"][i]
        L = mk["z1"] - mk["z0"]
        return cum[i] + (D["items"][i]["gdd"] * min(1, max(0, (z - mk["z0"]) / L)) if L > 0 else 0)

    def gdd_at(z):
        if not tr["segs"] or z >= tr["z"] - 1e-12:
            return D["gdd"]
        return gdd_in(z, _beam_at(tr, z)["el"])

    def put(name, z, phi2, wt, ws):
        return {"name": name, "z": z, **on_spot(E, src["tau"], src["shape"], phi2, wt, ws)}

    def on_q(name, z, phi2, qq, n):
        return put(name, z, phi2, beam(qq[0], lam, n)["w"], beam(qq[1], lam, n)["w"])
    rows = [on_q("input", 0.0, 0.0, (q, q), n0)]
    for i, mk in enumerate(tr["marks"]):
        if mk["t"] == "gap":
            continue
        t = tightest(tr, i) if mk["z1"] > mk["z0"] else None
        rows.append(put(f"element {i + 1}", t["z"], gdd_in(t["z"], i), t["wt"], t["ws"]) if t else on_q(f"element {i + 1}", mk["z0"], cum[i], mk["qin"], mk["nIn"]))
    seen = []
    for w in find_waists(tr):
        if any(abs(z - w["z"]) < 1e-6 for z in seen):
            continue
        seen.append(w["z"])
        at = _beam_at(tr, w["z"])
        rows.append(put("waist", w["z"], gdd_at(w["z"]), at["wt"], at["ws"]))
    if tr["segs"]:
        rows.append(on_q("end", tr["z"], D["gdd"], (tr["qt"], tr["qs"]), tr["n"]))
    rows.sort(key=lambda r: r["z"])
    t = tightest(tr)

    def at(z):
        s = _beam_at(tr, z)
        return put("", s["z"], gdd_at(s["z"]), s["wt"], s["ws"])
    return {"E": E, "P0": PULSE_SHAPES[src["shape"]]["peak"] * E / (src["tau"] * 1e-15), "gdd": D["gdd"], "tod": D["tod"],
            "tauOut": pulse_after(src["shape"], src["tau"], D["gdd"])["tau"], "rows": rows,
            "top": put("highest fluence", t["z"], gdd_at(t["z"]), t["wt"], t["ws"]) if t else None, "at": at}


def pulse_cavity(cav):
    """Cavity mode with the pulsed source (a mode-locked laser). cav: the beams page's cavity plus "pshape", "ptau" (fs),
    "pavg" (average output power through M2, W), "Rp2" (%) and "gddX" (other GDD per round trip: mirrors, compressor).
    rep = c / round-trip group path (a standing wave meets each part twice, a ring once); E = pavg/(rep (1 - R2)) is the
    energy of the pulse circulating inside (None if R2 = 100 %). rows: peak fluence / intensity on every mirror and at the
    tightest point inside every slab, lens or plate of one pass, at the entered duration."""
    an = analyze_cavity(cav)
    if "err" in an:
        return {"err": an["err"]}
    src, C = _pulse_input(cav), an["C"]
    rt = list_dispersion(C["rt"], C["n0"], src["lam"])
    rep = C_MM / rt["gpath"]
    Toc = 1 - min(100, max(0, _num(cav.get("Rp2"), 99))) / 100
    Eout = src["P"] / rep
    E = Eout / Toc if Toc > 1e-12 else None
    gdd = rt["gdd"] + _num(cav.get("gddX"), 0)
    rows, tr = [], an.get("trace")
    if E is not None and tr:
        def put(name, z, wt, ws):
            rows.append({"name": name, "z": z, **on_spot(E, src["tau"], src["shape"], 0, wt, ws)})
        spots = [s for s in an["spots"]]
        zs = ([0.0] if C["M1"] else []) + [mk["z0"] for mk in tr["marks"] if mk["t"] == "mirror"]
        for z, s in zip(zs, spots):
            put("mirror", z, s[1], s[2])
        for i, e in enumerate(C["pass"]):
            if e["t"] in ("slab", "thick", "brew"):
                t = tightest(tr, i)
                if t:
                    put("inside", t["z"], t["wt"], t["ws"])
        rows.sort(key=lambda r: r["z"])
    return {"rep": rep, "gpath": rt["gpath"], "Eout": Eout, "E": E,
            "P0": None if E is None else PULSE_SHAPES[src["shape"]]["peak"] * E / (src["tau"] * 1e-15),
            "gddGlass": rt["gdd"], "gdd": gdd, "tauRt": pulse_after(src["shape"], src["tau"], gdd)["tau"], "rows": rows}


def overlap1(q1, q2, lam, n=1.0):
    """Power overlap of two fundamental Gaussian beams on the same axis at the same plane, ONE transverse axis:
    eta_1 = 2 / sqrt((w1/w2 + w2/w1)^2 + (pi n w1 w2/lam)^2 (1/R1 - 1/R2)^2). 0 if either q is not a confined beam."""
    a, b, k = 1 / q1, 1 / q2, math.pi * n / lam
    u1, u2 = -a.imag * k, -b.imag * k
    if not (u1 > 0 and u2 > 0):
        return 0.0
    w1, w2 = 1 / math.sqrt(u1), 1 / math.sqrt(u2)
    X = (w1 / w2 + w2 / w1) ** 2 + (k * w1 * w2 * (a.real - b.real)) ** 2
    return 2 / math.sqrt(X)


def overlap(q1, q2, lam, n=1.0, q1s=None, q2s=None):
    """Mode-matching efficiency of two beams, eta = eta_1(t) eta_1(s) (pass q1s, q2s for astigmatic beams). For round
    beams eta = 4 / ((w1/w2 + w2/w1)^2 + (pi n w1 w2/lam)^2 (1/R1 - 1/R2)^2) (Kogelnik)."""
    q1s = q1 if q1s is None else q1s
    q2s = q2 if q2s is None else q2s
    return overlap1(q1, q2, lam, n) * overlap1(q1s, q2s, lam, n)


def match_lens(w1, w2, D, lam, n=1.0):
    """One thin lens that turns a waist w1 into a waist w2 a distance D further on (Kogelnik & Li 1966):
    f0 = pi n w1 w2 / lam, d1 = f + (w1/w2) s, d2 = f + (w2/w1) s, s = +-sqrt(f^2 - f0^2), d1 + d2 = D.
    Returns [{"f", "d1", "d2"}] (d1: waist 1 -> lens, d2: lens -> waist 2); lengths in the unit of lam."""
    f0, r = math.pi * n * w1 * w2 / lam, w1 / w2 + w2 / w1
    a, out, roots = r * r - 4, [], []
    if abs(a) < 1e-12:
        if D != 0:
            roots = [(D * D + r * r * f0 * f0) / (4 * D)]
    else:
        disc = 16 * D * D + 4 * a * (D * D + r * r * f0 * f0)
        if disc >= 0:
            s = math.sqrt(disc)
            roots = [(-4 * D + s) / (2 * a), (-4 * D - s) / (2 * a)]
    for f in roots:
        if not math.isfinite(f) or abs(f) < f0 * (1 - 1e-12):
            continue
        s = (D - 2 * f) / r
        out.append({"f": f, "d1": f + (w1 / w2) * s, "d2": f + (w2 / w1) * s})
    return out


# =====================================================================================================
# Fiber coupling (alignment page; micrometres and radians)
# =====================================================================================================
def overlap_1d(q1, q2, k, d, th):
    """1-D power overlap of beam 1 (q1, offset d, tilt th at the plane) with beam 2 (q2, centred), k = 2 pi n / lam.
    u(x) ~ exp(-a x^2), a = j k/(2q): eta = 2 sqrt(Re a1 Re a2)/|A| exp(2 Re[(2 a1 d - j k th)^2/(4A) - a1 d^2]),
    A = a1 + conj(a2) (Gaussian integral)."""
    a1, a2 = 1j * k / 2 / q1, 1j * k / 2 / q2
    A = a1 + a2.conjugate()
    B = complex(2 * a1.real * d, 2 * a1.imag * d - k * th)
    ex = (B * B / (4 * A)).real - a1.real * d * d
    return 2 * math.sqrt(a1.real * a2.real) / abs(A) * math.exp(2 * ex)


def fiber_eta(lam, w1, w2, z=0.0, dx=0.0, dy=0.0, tx=0.0, ty=0.0, n=1.0):
    """Coupling efficiency of a Gaussian beam into a fiber mode (Joyce & DeLoach 1984). lam (um), w1 = incoming waist
    radius, w2 = fiber mode radius = MFD/2 (um), z = distance from the beam's waist to the fiber face (um), dx, dy (um)
    offsets and tx, ty (rad) tilts at the face, n = index of the gap. eta = eta_x eta_y."""
    k = 2 * math.pi * n / lam

    def zr(w):
        return math.pi * n * w * w / lam
    q1, q2 = complex(z, zr(w1)), complex(0, zr(w2))
    return overlap_1d(q1, q2, k, dx, tx) * overlap_1d(q1, q2, k, dy, ty)


def tol_1db(f, lo, hi, N=2001):
    """Scan f on [lo, hi]; returns {"best", "at", "minus", "plus"}: half-widths of the window where f is within 1 dB of its best."""
    xs = np.linspace(lo, hi, N)
    ys = np.array([f(x) for x in xs])
    ib = int(np.argmax(ys))
    lim = ys[ib] * 10 ** -0.1

    def edge(dr):
        i = ib
        while 0 <= i < N:
            if ys[i] < lim:
                j = i - dr
                return abs((xs[j] + (xs[i] - xs[j]) * (ys[j] - lim) / (ys[j] - ys[i])) - xs[ib])
            i += dr
        return None
    return {"best": ys[ib], "at": xs[ib], "minus": edge(-1), "plus": edge(1)}


# =====================================================================================================
# Cavity misalignment: power in the Hermite-Gaussian modes (Anderson 1984)
# =====================================================================================================
def _poisson(b2, nmax):
    p = [math.exp(-b2)]
    for k in range(1, nmax + 1):
        p.append(p[-1] * b2 / k)
    return p


def cavity_modes(lam, w0, zm=0.0, ax=0.0, ay=0.0, tx=0.0, ty=0.0, nmax=12):
    """Power fractions in TEM_mn of a beam with the cavity's own waist w0 but offset and tilted.
    lam (nm), w0 (um), zm (mm: plane after the waist where ax, ay (um) and tx, ty (mrad) are measured).
    Per axis beta = a0/w0 + j alpha/theta0, theta0 = lam/(pi w0), a0 = a - zm alpha; |c_n|^2 = exp(-|beta|^2)|beta|^(2n)/n!.
    Returns th0 (rad), ax0, ay0 (um), b2x, b2y, Px, Py (lists), modes [(m, n, P)] sorted by power, P00."""
    lam_um = lam * 1e-3
    th0 = lam_um / (math.pi * w0)
    ax0, ay0 = ax - zm * 1e3 * tx * 1e-3, ay - zm * 1e3 * ty * 1e-3
    bx, by = (ax0 / w0, tx * 1e-3 / th0), (ay0 / w0, ty * 1e-3 / th0)
    b2x, b2y = bx[0] ** 2 + bx[1] ** 2, by[0] ** 2 + by[1] ** 2
    Px, Py = _poisson(b2x, nmax), _poisson(b2y, nmax)
    modes = sorted(((m, k, Px[m] * Py[k]) for m in range(nmax + 1) for k in range(nmax + 1 - m)), key=lambda t: -t[2])
    return {"th0": th0, "ax0": ax0, "ay0": ay0, "bx": bx, "by": by, "b2x": b2x, "b2y": b2y, "Px": Px, "Py": Py,
            "modes": modes, "P00": Px[0] * Py[0]}


def hermite(n, x):
    """Physicists' Hermite polynomial H_n(x) (H_0 = 1, H_1 = 2x)."""
    if n == 0:
        return 1.0
    h0, h1 = 1.0, 2.0 * x
    for k in range(1, n):
        h0, h1 = h1, 2 * x * h1 - 2 * k * h0
    return h1


def hg_u(n, x, w0):
    """Normalised 1-D Hermite-Gaussian at its waist, integral |u_n|^2 dx = 1."""
    return (2 / math.pi) ** 0.25 / math.sqrt(2 ** n * math.factorial(n) * w0) * hermite(n, math.sqrt(2) * x / w0) \
        * math.exp(-x * x / (w0 * w0))


# =====================================================================================================
# Alignment: response matrix, pseudo-inverse, knob turns (alignment page; mm, turns, rad)
# =====================================================================================================
def svd_sorted(A):
    """A = U diag(S) V^T with S from largest to smallest (U: m x k, V: n x k, k = min(m, n))."""
    U, S, Vt = np.linalg.svd(np.asarray(A, float), full_matrices=False)
    return U, S, Vt.T


def pinv(A, kmax=1e12):
    """Pseudo-inverse X = V diag(1/S) U^T, leaving out directions weaker than S_max/kmax (they only amplify noise).
    Returns {"X", "S", "U", "V", "cond" = S_max/S_min (inf if singular), "rank", "dropped"}."""
    U, S, V = svd_sorted(A)
    cut = S[0] / kmax
    keep = (S > cut) & (S > 0)
    Sinv = np.where(keep, 1 / np.where(S > 0, S, 1), 0.0)
    X = (V * Sinv) @ U.T
    smin = S[-1]
    return {"X": X, "S": S, "U": U, "V": V, "cond": S[0] / smin if smin > 0 else INF, "rank": int(keep.sum()),
            "dropped": int((~keep).sum())}


def solve_turns(R, off, kmax=1e12):
    """Least-squares knob turns t with R t = -off (off = measured - reference spot positions; R in mm per turn)."""
    P = pinv(R, kmax)
    P["t"] = -(P["X"] @ np.asarray(off, float))
    return P


def sv2(M):
    """Closed-form singular values of a 2x2: sigma^2 = (F +- sqrt(F^2 - 4 det^2))/2, F = a^2 + b^2 + c^2 + d^2."""
    (a, b), (c, d) = np.asarray(M, float)
    F, D = a * a + b * b + c * c + d * d, a * d - b * c
    r = math.sqrt(max(0.0, F * F - 4 * D * D))
    return [math.sqrt((F + r) / 2), math.sqrt(max(0.0, (F - r) / 2))]


def default_geo():
    """The alignment page's default two-mirror beam walk: distances mm, AOI deg, screw pitch mm/turn, lever arm mm."""
    return {"on": True, "d12": 150, "d2A": 250, "dAB": 350, "aoi1": 45, "aoi2": 45, "pitch1": 0.254, "lever1": 32,
            "pitch2": 0.254, "lever2": 32, "sense": [1, 1, 1, 1]}


def knob_rad(g, j):
    """Mount tilt per knob turn (rad/turn) of knob j (0: M1 H, 1: M1 V, 2: M2 H, 3: M2 V) = sense * pitch / lever."""
    s = -1 if g.get("sense") and g["sense"][j] == -1 else 1
    return s * (g["pitch1"] / g["lever1"] if j < 2 else g["pitch2"] / g["lever2"])


def walk_chain(g, tilts):
    """Mount tilts [M1H, M1V, M2H, M2V] (rad) -> per axis the 3x3 chain mirror 1, d12, mirror 2, d2A (plane A), dAB
    (plane B), and spots [x_A, y_A, x_B, y_B] (mm) of a ray that was on the axis. Vertical knobs deflect 2 alpha cos(AOI)."""
    out = {}
    for ax in ("x", "y"):
        a1 = tilts[0] if ax == "x" else tilts[1] * math.cos(g["aoi1"] * DEG)
        a2 = tilts[2] if ax == "x" else tilts[3] * math.cos(g["aoi2"] * DEG)
        M1, M2 = mirror_mis(INF, 0, "t", 0, a1), mirror_mis(INF, 0, "t", 0, a2)
        P12, PA, PB = aug(prop(g["d12"])), aug(prop(g["d2A"])), aug(prop(g["dAB"]))
        SA = PA @ M2 @ P12 @ M1
        out[ax] = {"a1": a1, "a2": a2, "SA": SA, "SB": PB @ SA}
    out["spots"] = [out["x"]["SA"][0, 2], out["y"]["SA"][0, 2], out["x"]["SB"][0, 2], out["y"]["SB"][0, 2]]
    return out


def geo_response(g):
    """Response matrix R (4x4, mm per turn; rows x_A, y_A, x_B, y_B; columns the knobs) predicted from the geometry."""
    k = [knob_rad(g, j) for j in range(4)]
    cols = [walk_chain(g, [kj if i == j else 0 for i in range(4)])["spots"] for j, kj in enumerate(k)]
    return {"R": np.array(cols).T, "k": k}


# ---- the table layout: any number of mirrors, lenses and targets (alignment page) ----
# A table is {"els": [element, ...]}; els[0] is the laser and the list order is the order the beam meets the optics.
# An element is {"id", "k": "laser"|"mirror"|"lens"|"iris"|"camera"|"box", "x", "y"} (mm, x right, y up, seen from above),
# a lens also "f" (mm), a mirror "pitch" (mm/turn), "lever" (mm), "sh", "sv" (+1 or -1). All folds lie in the table plane.
# Along the beam x is to the right looking downstream and y is up; a fold turns x into -x. A + turn of a horizontal knob
# (sense +1) turns the mirror counter-clockwise seen from above (slope -2 alpha in the outgoing x); a + turn of a vertical
# knob tips the face up (slope +2 alpha cos(AOI) in y), alpha = pitch/lever.
def mirror_el(id, x, y, pitch=0.254, lever=32, sh=1, sv=1):
    """A flat steering or fold mirror of the table layout."""
    return {"id": id, "k": "mirror", "x": x, "y": y, "pitch": pitch, "lever": lever, "sh": sh, "sv": sv}


def lens_el(id, x, y, f):
    """A thin lens of the table layout (f in mm)."""
    return {"id": id, "k": "lens", "x": x, "y": y, "f": f}


def target_el(id, x, y, k="iris"):
    """A point on the beam without optical power: k = "iris", "camera" or "box" ("laser" for the first element)."""
    return {"id": id, "k": k, "x": x, "y": y}


def table_from_geo(g):
    """The two-mirror geometry (default_geo() form) as a table: M1 at the origin, laser 150 mm before it, M1 turns left,
    M2 right. Its section {"m": ["m1", "m2"], "a": "a", "b": "b"} has the same response matrix as geo_response(g)."""
    def tidy(v):
        q = math.floor(v * 1e6 + 0.5) / 1e6
        return q + 0.0 if abs(q - v) < 1e-11 else v
    h1 = (180 - 2 * g["aoi1"]) * DEG
    h2 = h1 - (180 - 2 * g["aoi2"]) * DEG
    d12 = max(1e-9, g["d12"])
    M2 = [tidy(math.cos(h1) * d12), tidy(math.sin(h1) * d12)]
    d3 = [math.cos(h2), math.sin(h2)]
    A = [tidy(M2[i] + d3[i] * g["d2A"]) for i in range(2)]
    B = [tidy(A[i] + d3[i] * g["dAB"]) for i in range(2)]
    s = g.get("sense") or [1, 1, 1, 1]
    sg = lambda v: -1 if v == -1 else 1
    # These geometries counted both H knobs as moving the spots the same way. M2's reflection flips what M1 does, so that
    # is only true if M2's mount is the mirror image of M1's: its horizontal sense is inverted, and the numbers stay.
    return {"els": [target_el("laser", -150, 0, "laser"), mirror_el("m1", 0, 0, g["pitch1"], g["lever1"], sg(s[0]), sg(s[1])),
                    mirror_el("m2", M2[0], M2[1], g["pitch2"], g["lever2"], -sg(s[2]), sg(s[3])),
                    target_el("a", A[0], A[1]), target_el("b", B[0], B[1], "camera")]}


def default_table():
    """The alignment page's default table: the distances of default_geo() with identical mounts (sh = +1 on both mirrors),
    so the two horizontal knobs move the spots in opposite directions. table_from_geo(default_geo()) instead reproduces
    geo_response (old projects), which counts M2's mount as mirrored."""
    T = table_from_geo(default_geo())
    T["els"][2]["sh"] = 1
    return T


def beam_path(els):
    """The beam path through a list of elements. Returns {"legs": [{"from", "to", "d" (unit vector), "L", "s0", "known"}],
    "at": [{"leg", "s" (distance from the laser, mm), "along", "off" (mm right of the beam)}],
    "mirrors": {index: {"din", "dout", "cos" (of the AOI), "aoi" (deg), "n" (normal), "known"}}}."""
    n = len(els)
    mi = [i for i in range(1, n) if els[i]["k"] == "mirror"]
    nodes = [0] + mi
    last = nodes[-1]
    dist = lambda i, j: math.hypot(els[j]["x"] - els[i]["x"], els[j]["y"] - els[i]["y"])
    end = next((i for i in range(n - 1, last, -1) if dist(last, i) > 1e-12), None)
    legs, s0, prev = [], 0.0, [1.0, 0.0]
    for k, fr in enumerate(nodes):
        to = nodes[k + 1] if k + 1 < len(nodes) else end
        d, L = None, 0.0
        if to is not None:
            dx, dy = els[to]["x"] - els[fr]["x"], els[to]["y"] - els[fr]["y"]
            L = math.hypot(dx, dy)
            if L > 1e-12:
                d = [dx / L, dy / L]
        known = d is not None
        if d is None:                                   # nothing to aim at: assume a 90 degree fold
            d = [-prev[1], prev[0]] if k else [1.0, 0.0]
        legs.append({"from": fr, "to": to, "d": d, "L": L, "s0": s0, "known": known})
        prev, s0 = d, s0 + L
    at, mirrors, k = [], {}, 0
    for i, e in enumerate(els):
        if i == 0:
            at.append({"leg": 0, "s": 0.0, "along": 0.0, "off": 0.0})
            continue
        g = legs[k]
        dx, dy = e["x"] - els[g["from"]]["x"], e["y"] - els[g["from"]]["y"]
        if e["k"] == "mirror":
            at.append({"leg": k, "s": g["s0"] + g["L"], "along": g["L"], "off": 0.0})
            din, dout = g["d"], legs[k + 1]["d"]
            wx, wy = dout[0] - din[0], dout[1] - din[1]
            w = math.hypot(wx, wy)
            mirrors[i] = {"din": din, "dout": dout, "cos": w / 2, "aoi": math.acos(min(1.0, w / 2)) / DEG,
                          "n": [wx / w, wy / w] if w > 1e-12 else [-din[1], din[0]],
                          "known": legs[k + 1]["known"] and g["known"]}
            k += 1
        else:
            along = dx * g["d"][0] + dy * g["d"][1]
            at.append({"leg": k, "s": g["s0"] + along, "along": along, "off": dx * g["d"][1] - dy * g["d"][0]})
    return {"legs": legs, "at": at, "mirrors": mirrors}


def layout_walk(T, tilts=None, path=None):
    """Ray [x, theta, 1] per axis through the table for mount tilts {element index: [alpha_h, alpha_v]} (rad, sense already
    applied). Returns {"x", "y": arrays (elements x 2) of [position, slope] arriving at each element, "path"}."""
    tilts = tilts or {}
    path = path or beam_path(T["els"])
    out = {"path": path}
    for ax in ("x", "y"):
        M, s, states = I3(), 0.0, [[0.0, 0.0]]
        for i in range(1, len(T["els"])):
            e = T["els"][i]
            d = path["at"][i]["s"] - s
            s = path["at"][i]["s"]
            if d != 0:
                M = aug(prop(d)) @ M
            states.append([M[0, 2], M[1, 2]])
            if e["k"] == "mirror":
                t = tilts.get(i, [0.0, 0.0])
                F = -2 * t[0] if ax == "x" else 2 * t[1] * path["mirrors"][i]["cos"]
                sg = -1 if ax == "x" else 1
                M = aug(np.array([[sg, 0], [0, sg]], float), 0, F) @ M
            elif e["k"] == "lens" and e["f"] != 0:
                M = aug(lens(e["f"])) @ M
        out[ax] = np.array(states, float)
    return out


def mirror_knob_rad(m, vertical):
    """Mount tilt per turn (rad) of a mirror element's horizontal (vertical=False) or vertical knob: sense * pitch / lever."""
    return (-1 if m["sv" if vertical else "sh"] == -1 else 1) * m["pitch"] / m["lever"]


# ---- the kinematic mount: which corner holds the pivot (alignment page) ----
# A two-adjuster mount seen from behind (at the knobs, looking the way the mirror faces; the viewer's right is n x z, with n
# the face normal): a pivot in one corner, one adjuster level with it (the horizontal knob H, which turns the mirror about the
# vertical line through the pivot) and one above or below it (the vertical knob V). + = clockwise seen from behind, which
# pushes a right-hand screw and the front plate there towards +n. Then +H turns the mirror counter-clockwise seen from above
# when the pivot is on the left (sh = +1) and clockwise when it is on the right; +V tips the face up when the pivot is at the
# top (sv = +1) and down when it is at the bottom. A mount installed upside down has the opposite corner. A left-hand thread,
# a differential or pulling adjuster reverses one knob. Only "sh" and "sv" enter the physics; the optional "pivot" records
# the corner the user picked.
CORNERS = {"ul": ("upper left", -1, 1), "ur": ("upper right", 1, 1),          # (name, right, up) seen from behind
           "ll": ("lower left", -1, -1), "lr": ("lower right", 1, -1)}


def corner_signs(corner):
    """Knob senses {"sh", "sv"} of a standard mount (right-hand pushing adjusters) with its pivot in this corner
    ("ul", "ur", "ll", "lr", seen from behind)."""
    _, u, w = CORNERS[corner]
    return {"sh": -u, "sv": w}


def corner_from_signs(sh, sv):
    """The pivot corner that gives these knob senses when neither knob is reversed."""
    return ("l" if sv == -1 else "u") + ("r" if sh == -1 else "l")


def pivot_of(m):
    """A mirror element's pivot corner: the stored m["pivot"], else the one its senses imply."""
    c = m.get("pivot")
    return c if isinstance(c, str) and c in CORNERS else corner_from_signs(m["sh"], m["sv"])


def mount_reversed(m):
    """{"sh", "sv"}: True where a knob works opposite to what the pivot corner implies."""
    g = corner_signs(pivot_of(m))
    return {f: (-1 if m[f] == -1 else 1) != g[f] for f in ("sh", "sv")}


def _checked(m):
    """The mirror's "chk" record ({"sh": True, ...}); anything else stored there counts as nothing checked."""
    return m["chk"] if isinstance(m.get("chk"), dict) else {}


def set_pivot(m, corner):
    """Put the pivot of mirror element m in another corner (in place). A knob already checked (m["chk"]) keeps its direction;
    otherwise a reversed knob stays reversed. An unknown corner changes nothing."""
    if not (isinstance(corner, str) and corner in CORNERS):
        return
    r, g = mount_reversed(m), corner_signs(corner)
    m["pivot"] = corner
    for f in ("sh", "sv"):
        if not _checked(m).get(f):
            m[f] = -g[f] if r[f] else g[f]


def set_reversed(m, f, on):
    """Mark knob f ("sh" or "sv") of mirror element m as reversed or not (in place); the corner stays."""
    m["pivot"] = pivot_of(m)
    g = corner_signs(m["pivot"])[f]
    m[f] = -g if on else g
    _checked(m).pop(f, None)


MOUNT_SEEN, MOUNT_Q = 0.02, 3.0          # mm on the target; smallest ratio of the angular term to the pivot shift


def mirror_to_target(T, i, t, path=None):
    """(A, B) of the ray matrix from just after the mirror with element index i to element t (folds left out)."""
    path = path or beam_path(T["els"])
    M, s = I2(), path["at"][i]["s"]
    for j in range(i + 1, t + 1):
        M = prop(path["at"][j]["s"] - s) @ M
        s = path["at"][j]["s"]
        e = T["els"][j]
        if j < t and e["k"] == "lens" and e["f"] != 0:
            M = lens(e["f"]) @ M
    return float(M[0, 0]), float(M[0, 1])


def mount_check_plan(T, sec, p, v, turns=0.25):
    """"Check this mount": which way the spot should go when knob v (0: H, 1: V) of steering mirror p (0 or 1) of a section is
    turned by +turns. The expected move 2 alpha B comes from a mirror tilted about the beam spot; a corner pivot lever/2 beside
    the spot also moves the mirror along its normal, shifting the beam at a target by |A| sin(AOI) alpha lever (H knob only;
    for V that shift is along x). A plane is used only if |expect| > MOUNT_SEEN mm, and for H only if angular / shift >=
    MOUNT_Q (the plane with the larger ratio); V uses plane A unless it hardly moves the spot there.
    Returns {"plane": 0 or 1, "expect" (mm, signed: x for H, y for V), "atA", "q"} or None (cannot be judged)."""
    R = section_response(T, sec)["R"]
    j = 2 * p + v
    ix = _sec_index(T, sec)
    i, path = ix[p], beam_path(T["els"])
    m, at_a = T["els"][i], float(R[v, j]) * turns
    seen = []
    for plane in (0, 1):
        expect = float(R[2 * plane + v, j]) * turns
        q = INF
        if not v:
            shift = abs(mirror_to_target(T, i, ix[2 + plane], path)[0] * math.sin(path["mirrors"][i]["aoi"] * DEG) * m["pitch"] * turns)
            if shift > 0:
                q = abs(expect) / shift
        if abs(expect) > MOUNT_SEEN:
            seen.append({"plane": plane, "expect": expect, "atA": at_a, "q": q})
    if not seen:
        return None
    if v:
        best = seen[0] if seen[0]["plane"] == 0 and abs(at_a) >= 0.1 * abs(float(R[3, j]) * turns) else seen[-1]
    else:
        best = max(seen, key=lambda c: c["q"])
    return best if best["q"] >= MOUNT_Q else None


def mount_check_apply(m, v, expect, observed):
    """Set the sense of knob v of mirror element m so that the layout agrees with the observed direction (> 0: right or up,
    looking along the beam; < 0: left or down; 0: nothing seen, so nothing is set or confirmed). Changes m in place; returns
    True if the sense was flipped."""
    if not observed:
        return False
    f = "sv" if v else "sh"
    changed = (expect > 0) != (observed > 0)
    if changed:
        m[f] = 1 if m[f] == -1 else -1
    m["chk"] = {**_checked(m), f: True}
    return changed


def _plate(n, corner, v, d, flip=False):
    """Independent check of corner_signs: the front plate through the pivot, the H adjuster (level with it) and the V adjuster
    (above or below it), with adjuster v pushed by d along the face normal n. Vectors only. Returns the new normal."""
    z = np.array([0.0, 0.0, 1.0])
    right = np.cross(n, z)
    at = {"ul": (-1, 1), "ur": (1, 1), "ll": (-1, -1), "lr": (1, -1)}[corner]
    s = -1 if flip else 1                                   # flip: the whole mount turned 180 degrees about n
    pt = lambda u, w: s * 16 * (u * right + w * z)
    P, H, V = pt(*at), pt(-at[0], at[1]), pt(at[0], -at[1])
    o = np.sign(np.dot(np.cross(H - P, V - P), n))
    H2, V2 = (H, V + d * n) if v else (H + d * n, V)
    m = o * np.cross(H2 - P, V2 - P)
    return m / np.linalg.norm(m)


def _sec_index(T, sec):
    ix = {e["id"]: i for i, e in enumerate(T["els"])}
    return ix[sec["m"][0]], ix[sec["m"][1]], ix[sec["a"]], ix[sec["b"]]


def section_tilts(T, sec, t):
    """Mount tilts for knob turns t = [mirror 1 H, V, mirror 2 H, V] of a section."""
    m1, m2, _, _ = _sec_index(T, sec)
    tilts = {}
    for p, i in enumerate((m1, m2)):
        v = tilts.setdefault(i, [0.0, 0.0])
        v[0] += mirror_knob_rad(T["els"][i], False) * t[2 * p]
        v[1] += mirror_knob_rad(T["els"][i], True) * t[2 * p + 1]
    return tilts


def section_response(T, sec):
    """Response matrix of one alignment section (steering mirrors sec["m"], targets sec["a"], sec["b"], element ids):
    {"R": 4x4, mm per turn, rows x_A, y_A, x_B, y_B, columns mirror 1 H, V, mirror 2 H, V; "k": rad per turn}."""
    m1, m2, a, b = _sec_index(T, sec)
    path = beam_path(T["els"])
    cols = []
    for j in range(4):
        w = layout_walk(T, section_tilts(T, sec, [1.0 if i == j else 0.0 for i in range(4)]), path)
        cols.append([w["x"][a, 0], w["y"][a, 0], w["x"][b, 0], w["y"][b, 0]])
    return {"R": np.array(cols).T, "k": [mirror_knob_rad(T["els"][m1 if j < 2 else m2], j % 2 == 1) for j in range(4)]}


def _trace3d(T, sec, turns, pivots=None):
    """Independent check of section_response: a 3-D vector ray trace (r' = r - 2 (r.n) n with tilted normals, ideal thin
    lenses) built from the positions alone. pivots {mirror id: (u, w)}: the pivot in that corner (right, up, seen from behind),
    lever/2 from the beam spot each way, so a tilted mirror also moves along its normal. Returns {element index: [x, y]}
    relative to the nominal beam."""
    E = T["els"]
    P = [np.array([e["x"], e["y"], 0.0]) for e in E]
    is_m = [e["k"] == "mirror" for e in E]
    unit = lambda v: v / np.linalg.norm(v)
    nxt = lambda i: next((j for j in range(i + 1, len(E)) if is_m[j]), len(E) - 1)
    prv = lambda i: next((j for j in range(i - 1, 0, -1) if is_m[j]), 0)
    r, D, hits = P[0].copy(), unit(P[nxt(0)] - P[0]), {}
    for i in range(1, len(E)):
        e = E[i]
        a = unit((P[i] if is_m[i] else P[nxt(i - 1)]) - P[prv(i)])
        n, shift = a, np.zeros(3)
        if is_m[i]:
            n = unit(unit(P[nxt(i)] - P[i]) - a)
            h = v = 0.0
            for p, mid in enumerate(sec["m"]):
                if mid == e["id"]:
                    h += e["sh"] * e["pitch"] / e["lever"] * turns[2 * p]
                    v += e["sv"] * e["pitch"] / e["lever"] * turns[2 * p + 1]
            n = np.array([n[0] * math.cos(h) - n[1] * math.sin(h), n[0] * math.sin(h) + n[1] * math.cos(h), 0.0])
            n = np.array([n[0] * math.cos(v), n[1] * math.cos(v), math.sin(v)])
            if pivots and e["id"] in pivots:                # rotation about the corner, not about the spot
                u, w = pivots[e["id"]]
                shift = n * (v * w - h * u) * e["lever"] / 2
        r = r + D * (np.dot(P[i] + shift - r, n) / np.dot(D, n))
        rel = r - P[i]
        hits[i] = [np.dot(rel, np.array([a[1], -a[0], 0.0])), rel[2]]
        if is_m[i]:
            D = D - 2 * np.dot(D, n) * n
        elif e["k"] == "lens":
            slope = D / np.dot(D, a) - a
            D = unit(a + slope - (rel - a * np.dot(rel, a)) / e["f"])
    return hits


def _random_table(rg):
    """A random zigzag table (3-7 mirrors, lenses and irises on the legs) and a random section on it."""
    U = lambda lo, hi: float(rg.uniform(lo, hi))
    E = [target_el("laser", 0.0, 0.0, "laser")]
    th, pos = U(0, 2 * math.pi), [0.0, 0.0]

    def go(L):
        pos[0] += L * math.cos(th)
        pos[1] += L * math.sin(th)

    def optics(leg):
        used = 0.0
        for _ in range(int(rg.integers(0, 3))):
            L = leg * U(0.15, 0.35)
            go(L)
            used += L
            nm = f"e{len(E)}"
            if rg.random() < 0.5:
                E.append(lens_el(nm, pos[0], pos[1], U(150, 750) * (-1 if rg.random() < 0.3 else 1)))
            else:
                E.append(target_el(nm, pos[0], pos[1]))
        go(leg - used)

    for _ in range(int(rg.integers(3, 8))):
        optics(U(120, 420))
        E.append(mirror_el(f"e{len(E)}", pos[0], pos[1], U(0.1, 0.5), U(15, 45), int(rg.choice([-1, 1])), int(rg.choice([-1, 1]))))
        th += int(rg.choice([-1, 1])) * (math.pi - 2 * U(5, 75) * DEG)
    optics(U(100, 300))
    for j in range(2):
        go(U(80, 380))
        E.append(target_el(f"e{len(E)}", pos[0], pos[1], "camera" if j else "iris"))
    mir = [i for i, e in enumerate(E) if e["k"] == "mirror"]
    tg = [i for i in range(mir[1] + 1, len(E)) if E[i]["k"] != "mirror"]
    a = int(rg.integers(0, len(tg) - 1))
    A, B = tg[a], tg[int(rg.integers(a + 1, len(tg)))]
    before = [i for i in mir if i < A]
    j = int(rg.integers(0, len(before) - 1))
    m1, m2 = before[j], before[int(rg.integers(j + 1, len(before)))]
    return {"els": E}, {"m": [E[m1]["id"], E[m2]["id"]], "a": E[A]["id"], "b": E[B]["id"]}


def frac_turn(t, den):
    """t turns rounded to 1/den turn -> {"r" (rounded turns, signed), "n" (number of 1/den steps), "text", "deg"}."""
    n = int(math.floor(abs(t) * den + 0.5))
    whole, rem = divmod(n, den)
    g = math.gcd(rem, den) if rem else 1
    f = f"{rem // g}/{den // g}" if rem else ""
    text = "" if n == 0 else f"{whole} {f} turns" if whole and f else (f"{whole} turn" + ("s" if whole > 1 else "")) if whole else f"{f} turn"
    return {"r": math.copysign(1, t) * n / den if t else 0.0, "n": n, "text": text, "deg": n / den * 360}


# =====================================================================================================
# Self-test
# =====================================================================================================
_JS = r"""
const fs = require("fs"), path = require("path");
const [root] = process.argv.slice(2);
const between = (s, a, b) => { const i = s.search(a); if (i < 0) return null; const j = s.indexOf(b, i); return j < 0 ? null : s.slice(i, j + b.length); };
const mainOf = f => { const h = fs.readFileSync(path.join(root, f), "utf8"), m = h.match(/<script id="obx-main">([\s\S]*?)<\/script>/); return m ? m[1] : ""; };
const B = mainOf("beams.html"), Al = mainOf("align.html");
const coreFile = path.join(root, "shell", "obx-optics.js");
const core = fs.existsSync(coreFile) ? fs.readFileSync(coreFile, "utf8") : between(B, /^\/\/ ---------- OBX optics core:.*$/m, "// ---------- end of OBX optics core ----------");
const phys = s => between(s, /^\/\/ ---------- physics \(no DOM\) ----------/m, "// ---------- end of physics ----------");
const OPT = new Function(core + "\nreturn OPT;")();
const pulse = s => between(s, /^\/\/ ---------- OBX pulse core:.*$/m, "// ---------- end of OBX pulse core ----------") || "";
const BE = new Function(pulse(B) + "\n" + core + "\n" + phys(B) + "\nreturn {pulseBeam, pulseCavity, traceBench, beamStart, glass: k => PULSE.dispersion(PULSE.GLASS[k], 800), analyzeCavity, modeSpectrum, cavityLine, airyAt, lineHz, lineOf, degTolerance, cavityTilt, stabScan};")();
const AL = new Function(pulse(Al) + "\n" + core + "\n" + phys(Al) + "\nreturn {pinv, solveTurns, sv2, walkChain, geoResponse, overlap1D, fiberEta, cavityModes, fracTurn, beamPath, layoutWalk, secTilts, secResponse, tableFromGeo, setPivot, setReversed, pivotOf, mountReversed, mountCheckPlan, mountCheckApply};")();
const rev = (k, v) => v === "inf" ? Infinity : v === "-inf" ? -Infinity : v;
const text = fs.readFileSync(0, "utf8"), cases = JSON.parse(text, rev), raw = JSON.parse(text);
cases.forEach((c, i) => { if (c.f === "analyze" || c.f === "tilt" || c.f === "scan" || c.f === "pulse") c.a = raw[i].a; });     // page element lists keep "inf" as text, as the page stores them
const run = c => {
  const a = c.a;
  switch (c.f) {
    case "elements": return {prop: OPT.prop(a.d), lens: OPT.lens(a.f), iflat: OPT.interfaceFlat(a.n1, a.n2), icurv: OPT.interfaceCurved(a.n1, a.n2, a.R),
      slab: OPT.slab(a.d, a.n, a.n0), thick: OPT.thickLens(a.R1, a.R2, a.d, a.n, a.n0), mt: OPT.mirror(a.R, a.aoi, "t"), ms: OPT.mirror(a.R, a.aoi, "s"),
      mis: OPT.misaligned(OPT.lens(a.f), a.dx, a.tilt), mmis: OPT.mirrorMis(a.R, a.aoi, "s", a.dx, a.tilt), mout: OPT.mirrorMis(a.R, a.aoi, "s", a.dx, a.tilt, true), mlen: OPT.misalignedLen(OPT.slab(a.d, a.n, a.n0), a.dx, a.tilt, a.d)};
    case "q": { const q0 = OPT.qFrom(a.w, a.R, a.lam, a.n), q1 = OPT.qApply(a.M, q0); return {q0, qw: OPT.qWaist(a.w, a.lam, a.n), q1, beam: OPT.beam(q1, a.lam, a.n), gouy: OPT.gouy(a.M, q0)}; }
    case "cavity": { const q = OPT.cavityMode(a.M, 1); return {m: OPT.stability(a.M), q}; }
    case "two": return OPT.twoMirror(a.L, a.R1, a.R2, a.lam, a.n);
    case "overlap": return {e1: OPT.overlap1(a.q1, a.q2, a.lam, a.n), e: OPT.overlap(a.q1, a.q2, a.lam, a.n, a.q1s, a.q2s), match: OPT.matchLens(a.w1, a.w2, a.D, a.lam, a.n)};
    case "analyze": { const r = BE.analyzeCavity(a); return {mt: r.mt, ms: r.ms, FSR: r.FSR, Lopt: r.Lopt, psiT: r.psiT, psiS: r.psiS, dT: r.dT, dS: r.dS, qt: r.pt.q, qs: r.ps.q,
      spots: (r.spots || []).map(s => [s.wt, s.ws]), Mt: r.Mt, Ms: r.Ms, spec: BE.modeSpectrum(r.psiT, r.psiS, 0.01, 6).map(s => [s.m, s.n, s.f, s.dq])}; }
    case "line": { const l = BE.cavityLine(a.R1, a.R2, a.loss), t = BE.airyAt(l, a.x), d = BE.degTolerance(a.cav, BE.lineOf(a.cav));
      return {...l, ...BE.lineHz(l, a.FSR, a.lam), atCirc: t.circ, atT: t.T, atR: t.R, degTol: d.tol, degBy: d.by, degFall: d.fallback}; }
    case "tilt": { const T = BE.cavityTilt(a); const P = p => { const D = T.plane[p]; return D ? {x: D.m.map(r => r.map(o => o.x)), th: D.m.map(r => r.map(o => o.th)), xb: D.m.map(r => r.map(o => o.xb == null ? "none" : o.xb)), w: D.w, rel: D.rel, worst: D.worst, sign: D.sign} : "unstable"; };
      return {flip: T.flip, names: T.mirrors.map(m => m.name), t: P("t"), s: P("s")}; }
    case "scan": { const R = BE.stabScan(a.cav, a.key, a.lo, a.hi, 40), P = p => R.planes[p]; return {t: P("t"), s: P("s")}; }
    case "pulse": { const col = (rows, k) => rows.map(r => r[k]);
      const cols = R => ({z: col(R.rows, "z"), wt: col(R.rows, "wt"), ws: col(R.rows, "ws"), tau: col(R.rows, "tau"), P: col(R.rows, "P"), F: col(R.rows, "F"), I: col(R.rows, "I")});
      if (a.b) { const R = BE.pulseBeam(a.b, BE.traceBench(BE.beamStart(a.b), a.b.els)), m = R.at(a.z);
        return {E: R.E, P0: R.P0, gdd: R.gdd, tauOut: R.tauOut, gddRows: col(R.rows, "gdd"), ...cols(R), topF: R.top.F, atF: m.F, atI: m.I, atGdd: m.gdd}; }
      const R = BE.pulseCavity(a.cav, BE.analyzeCavity(a.cav));
      return {rep: R.rep, gpath: R.gpath, E: R.E, Eout: R.Eout, P0: R.P0, gddGlass: R.gddGlass, gdd: R.gdd, tauRt: R.tauRt, ...cols(R)}; }
    case "pinv": { const p = AL.pinv(a.R, a.kmax), s = AL.solveTurns(a.R, a.off, a.kmax); return {S: p.S, X: p.X, cond: p.cond, rank: p.rank, t: s.t}; }
    case "sv2": return AL.sv2(a.M);
    case "geo": return {R: AL.geoResponse(a.g).R, spots: AL.walkChain(a.g, a.tilts).spots};
    case "chain": { const P = AL.beamPath(a.T.els), w = AL.layoutWalk(a.T, AL.secTilts(a.T, a.sec, a.turns), P), G = AL.secResponse(a.T, a.sec);
      return {R: G.R, k: G.k, x: w.x, y: w.y, dist: P.at.map(q => [q.s, q.off]), aoi: Object.keys(P.mirrors).sort((p, q) => p - q).map(i => P.mirrors[i].aoi)}; }
    case "fromgeo": { const T = AL.tableFromGeo(a.g); return {pos: T.els.map(e => [e.x, e.y]), sense: T.els.slice(1, 3).map(e => [e.sh, e.sv]), R: AL.secResponse(T, {m: ["m1", "m2"], a: "a", b: "b"}).R}; }
    case "mount": { const T = a.T, m = id => T.els.find(e => e.id === id), out = [];
      a.ops.forEach(o => { const e = m(a.sec.m[o.p]); if (o.k === "piv") AL.setPivot(e, o.c); else if (o.k === "rev") AL.setReversed(e, o.f, o.on); else { const q = AL.mountCheckPlan(T, a.sec, o.p, o.v); if (q) { out.push(q.plane, q.expect, AL.mountCheckApply(e, o.v, q.expect, o.obs)); } else out.push("none"); }
        const r = AL.mountReversed(e); out.push(e.sh, e.sv, AL.pivotOf(e), r.sh, r.sv); });
      return {out}; }
    case "fiber": return {o1: AL.overlap1D(a.q1, a.q2, a.k, a.d, a.th), eta: AL.fiberEta(a.p)};
    case "modes": { const r = AL.cavityModes(a.p, a.nmax); return {Px: r.Px, Py: r.Py, P00: r.P00, th0: r.th0, ax0: r.ax0, ay0: r.ay0}; }
    case "frac": { const r = AL.fracTurn(a.t, a.den); return {r: r.r, n: r.n, text: r.text, deg: r.deg}; }
  }
  return null;
};
const out = cases.map(c => { try { return run(c); } catch (e) { return {error: String(e && e.message)}; } });
process.stdout.write(JSON.stringify(out, (k, v) => v === Infinity ? "inf" : v === -Infinity ? "-inf" : (typeof v === "number" && isNaN(v)) ? "nan" : v));
"""


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for r in (here, os.path.dirname(here)):
        if os.path.exists(os.path.join(r, "beams.html")) and os.path.exists(os.path.join(r, "align.html")):
            return r
    return None


def _jsonable(x):
    """Python value -> JSON-safe (complex -> [re, im], arrays -> lists, inf -> "inf")."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, complex):
        return [_jsonable(x.real), _jsonable(x.imag)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return "inf" if x == INF else "-inf" if x == -INF else "nan" if x != x else x
    return x


def _leaves(x, out):
    if isinstance(x, dict):
        for k in sorted(x):
            _leaves(x[k], out)
    elif isinstance(x, list):
        for v in x:
            _leaves(v, out)
    else:
        out.append(x)
    return out


def _compare(py, js):
    """Normwise relative difference of two JSON-able results, key by key (only the keys the JS result has).
    Returns (worst, problem text or None)."""
    worst = 0.0
    if isinstance(js, dict):
        if "error" in js:
            return INF, "JS threw " + js["error"]
        groups = [(k, py.get(k) if isinstance(py, dict) else None, js[k]) for k in js]
    else:
        groups = [("value", py, js)]
    for k, a, b in groups:
        la, lb = _leaves(_jsonable(a), []), _leaves(b, [])
        if len(la) != len(lb):
            return INF, f"{k}: {len(la)} vs {len(lb)} numbers"
        nums = [abs(v) for v in la + lb if isinstance(v, (int, float)) and not isinstance(v, bool)]
        scale = max(nums) if nums else 1.0
        for u, v in zip(la, lb):
            if isinstance(u, (int, float)) and not isinstance(u, bool) and isinstance(v, (int, float)) and not isinstance(v, bool):
                worst = max(worst, abs(u - v) / max(scale, 1e-300))
            elif u != v:
                return INF, f"{k}: {u!r} vs {v!r}"
    return worst, None


def _py_case(c):
    """The Python side of one cross-check case (same outputs as the JS dispatcher in _JS)."""
    a, f = c["a"], c["f"]
    if f == "elements":
        return {"prop": prop(a["d"]), "lens": lens(a["f"]), "iflat": interface_flat(a["n1"], a["n2"]),
                "icurv": interface_curved(a["n1"], a["n2"], a["R"]), "slab": slab(a["d"], a["n"], a["n0"]),
                "thick": thick_lens(a["R1"], a["R2"], a["d"], a["n"], a["n0"]), "mt": mirror(a["R"], a["aoi"], "t"),
                "ms": mirror(a["R"], a["aoi"], "s"), "mis": misaligned(lens(a["f"]), a["dx"], a["tilt"]),
                "mmis": mirror_mis(a["R"], a["aoi"], "s", a["dx"], a["tilt"]),
                "mout": mirror_mis(a["R"], a["aoi"], "s", a["dx"], a["tilt"], True),
                "mlen": misaligned_len(slab(a["d"], a["n"], a["n0"]), a["dx"], a["tilt"], a["d"])}
    if f == "q":
        q0 = q_from(a["w"], a["R"], a["lam"], a["n"])
        q1 = q_apply(np.array(a["M"]), q0)
        return {"q0": q0, "qw": q_waist(a["w"], a["lam"], a["n"]), "q1": q1, "beam": beam(q1, a["lam"], a["n"]),
                "gouy": gouy(np.array(a["M"]), q0)}
    if f == "cavity":
        return {"m": stability(a["M"]), "q": cavity_mode(a["M"])}
    if f == "two":
        return two_mirror(a["L"], a["R1"], a["R2"], a["lam"], a["n"])
    if f == "overlap":
        q1, q2, q1s, q2s = (complex(*a[k]) for k in ("q1", "q2", "q1s", "q2s"))
        return {"e1": overlap1(q1, q2, a["lam"], a["n"]), "e": overlap(q1, q2, a["lam"], a["n"], q1s, q2s),
                "match": match_lens(a["w1"], a["w2"], a["D"], a["lam"], a["n"])}
    if f == "analyze":
        r = analyze_cavity(a)
        if r.get("psiT") is None:
            return {"error": "Python: no stable mode"}
        return {"mt": r["mt"], "ms": r["ms"], "FSR": r["FSR"], "Lopt": r["Lopt"], "psiT": r.get("psiT"), "psiS": r.get("psiS"),
                "dT": r.get("dT"), "dS": r.get("dS"), "qt": r["qt"], "qs": r["qs"], "spots": [[s[1], s[2]] for s in r.get("spots", [])],
                "Mt": r["Mt"], "Ms": r["Ms"],
                "spec": [[s["m"], s["n"], s["f"], s["dq"]] for s in mode_spectrum(r["psiT"], r["psiS"], 0.01, 6)]}
    if f == "tilt":
        T = cavity_tilt(a)

        def P(p):
            D = T["plane"][p]
            if not D:
                return "unstable"
            return {"x": [[o["x"] for o in r] for r in D["m"]], "th": [[o["th"] for o in r] for r in D["m"]],
                    "xb": [["none" if o["xb"] is None else o["xb"] for o in r] for r in D["m"]],
                    "w": D["w"], "rel": D["rel"], "worst": D["worst"], "sign": D["sign"]}
        return {"flip": T["flip"], "names": [m["name"] for m in T["mirrors"]], "t": P("t"), "s": P("s")}
    if f == "scan":
        return stability_scan(a["cav"], a["key"], a["lo"], a["hi"])
    if f == "line":
        ln = cavity_line(a["R1"], a["R2"], a["loss"])
        t = airy_at(ln, a["x"])
        c = a["cav"]
        d = deg_tolerance(c, cavity_line(c["Rp1"] / 100, c["Rp2"] / 100, c["loss"] / 100))
        return {**ln, **line_hz(ln, a["FSR"], a["lam"]), "atCirc": t["circ"], "atT": t["T"], "atR": t["R"],
                "degTol": d["tol"], "degBy": d["by"], "degFall": d["fallback"]}
    if f == "pulse":
        def cols(R):
            return {k: [r[k] for r in R["rows"]] for k in ("z", "wt", "ws", "tau", "P", "F", "I")}
        if "b" in a:
            R = pulse_beam(a["b"])
            m = R["at"](a["z"])
            return {"E": R["E"], "P0": R["P0"], "gdd": R["gdd"], "tauOut": R["tauOut"], "gddRows": [r["gdd"] for r in R["rows"]], **cols(R),
                    "topF": R["top"]["F"], "atF": m["F"], "atI": m["I"], "atGdd": m["gdd"]}
        R = pulse_cavity(a["cav"])
        return {**{k: R[k] for k in ("rep", "gpath", "E", "Eout", "P0", "gddGlass", "gdd", "tauRt")}, **cols(R)}
    if f == "pinv":
        p, s = pinv(a["R"], a["kmax"]), solve_turns(a["R"], a["off"], a["kmax"])
        return {"S": p["S"], "X": p["X"], "cond": p["cond"], "rank": p["rank"], "t": s["t"]}
    if f == "sv2":
        return sv2(a["M"])
    if f == "geo":
        return {"R": geo_response(a["g"])["R"], "spots": walk_chain(a["g"], a["tilts"])["spots"]}
    if f == "chain":
        P = beam_path(a["T"]["els"])
        w = layout_walk(a["T"], section_tilts(a["T"], a["sec"], a["turns"]), P)
        G = section_response(a["T"], a["sec"])
        return {"R": G["R"], "k": G["k"], "x": w["x"], "y": w["y"], "dist": [[q["s"], q["off"]] for q in P["at"]],
                "aoi": [P["mirrors"][i]["aoi"] for i in sorted(P["mirrors"])]}
    if f == "fromgeo":
        T = table_from_geo(a["g"])
        return {"pos": [[e["x"], e["y"]] for e in T["els"]], "sense": [[e["sh"], e["sv"]] for e in T["els"][1:3]],
                "R": section_response(T, {"m": ["m1", "m2"], "a": "a", "b": "b"})["R"]}
    if f == "mount":
        T = json.loads(json.dumps(_jsonable(a["T"])))
        out = []
        for o in a["ops"]:
            m = next(e for e in T["els"] if e["id"] == a["sec"]["m"][o["p"]])
            if o["k"] == "piv":
                set_pivot(m, o["c"])
            elif o["k"] == "rev":
                set_reversed(m, o["f"], o["on"])
            else:
                q = mount_check_plan(T, a["sec"], o["p"], o["v"])
                out += [q["plane"], q["expect"], mount_check_apply(m, o["v"], q["expect"], o["obs"])] if q else ["none"]
            r = mount_reversed(m)
            out += [m["sh"], m["sv"], pivot_of(m), r["sh"], r["sv"]]
        return {"out": out}
    if f == "fiber":
        p = a["p"]
        return {"o1": overlap_1d(complex(*a["q1"]), complex(*a["q2"]), a["k"], a["d"], a["th"]),
                "eta": fiber_eta(p["lam"], p["w1"], p["w2"], p.get("z", 0), p.get("dx", 0), p.get("dy", 0), p.get("tx", 0), p.get("ty", 0), p.get("n", 1))}
    if f == "modes":
        p = a["p"]
        r = cavity_modes(p["lam"], p["w0"], p["zm"], p["ax"], p["ay"], p["tx"], p["ty"], a["nmax"])
        return {k: r[k] for k in ("Px", "Py", "P00", "th0", "ax0", "ay0")}
    if f == "frac":
        r = frac_turn(a["t"], a["den"])
        return {"r": r["r"], "n": r["n"], "text": r["text"], "deg": r["deg"]}
    raise ValueError(f)


def _random_cases(seed=20261124, n_each=40):
    """Random inputs for the JS cross-check, kept away from stability edges and near-singular matrices."""
    rg = np.random.default_rng(seed)
    U = lambda lo, hi: float(rg.uniform(lo, hi))
    cases = []
    for _ in range(n_each):
        cases.append({"f": "elements", "a": {"d": U(1, 300), "f": U(20, 500) * rg.choice([-1, 1]), "n1": U(1, 2), "n2": U(1, 2.5),
                      "R": U(30, 800) * rg.choice([-1, 1]), "n": U(1.3, 3.5), "n0": U(1, 1.5), "R1": U(30, 300), "R2": -U(30, 300),
                      "aoi": U(0, 1.2), "dx": U(-1, 1), "tilt": U(-0.01, 0.01)}})
        # q: random system of 3 elements, beam given by w, R
        M = system(prop(U(10, 300)), lens(U(30, 400)), prop(U(10, 300)))
        cases.append({"f": "q", "a": {"w": U(0.05, 2), "R": U(-2000, 2000) if rg.random() < 0.8 else INF, "lam": U(4e-4, 1.6e-3), "n": U(1, 1.8), "M": M}})
        # cavity round trip from a random stable two-mirror cavity
        L = U(20, 300)
        g1, g2 = U(-0.95, 0.95), U(0.1, 0.9)
        g2 = g2 if g1 > 0 else -g2
        while not (0.05 < g1 * g2 < 0.95):
            g1, g2 = U(-0.95, 0.95), U(0.1, 0.9) * (1 if g1 > 0 else -1)
        R1, R2 = L / (1 - g1), L / (1 - g2)
        RT = system(prop(L), mirror(R2), prop(L), mirror(R1))
        cases.append({"f": "cavity", "a": {"M": RT}})
        cases.append({"f": "two", "a": {"L": L, "R1": R1, "R2": R2 if rg.random() < 0.85 else INF, "lam": U(4e-4, 1.6e-3), "n": U(1, 1.5)}})
        lam = U(4e-4, 1.6e-3)
        q = lambda: [U(-200, 200), U(5, 400)]
        cases.append({"f": "overlap", "a": {"q1": q(), "q2": q(), "q1s": q(), "q2s": q(), "lam": lam, "n": U(1, 1.5),
                      "w1": U(0.02, 0.5), "w2": U(0.02, 0.5), "D": U(100, 2000)}})
        # analyzeCavity: a folded linear cavity M1 - gap - curved mirror at an angle - gap - M2, with a slab inside
        while True:
            Rf, aoi = U(80, 300), U(2, 12)
            ft = Rf * math.cos(aoi * DEG) / 2
            Lc1, Lc2 = ft * U(1.3, 3), ft * U(1.05, 1.4)
            cav = {"kind": "linear", "lam": U(500, 1600), "n": 1,
               "els": [{"t": "mirror", "R": "inf", "aoi": 0}, {"t": "gap", "d": Lc1}, {"t": "mirror", "R": Rf, "aoi": aoi},
                       {"t": "gap", "d": Lc2 * 0.5}, {"t": "slab", "d": U(1, 5), "n": U(1.4, 1.8)}, {"t": "gap", "d": Lc2 * 0.5},
                       {"t": "mirror", "R": "inf", "aoi": 0}]}
            r = analyze_cavity(cav)
            if abs(r["mt"]) < 0.95 and abs(r["ms"]) < 0.95:
                break
        cases.append({"f": "analyze", "a": cav})
        while True:
            Rf, aoi = U(80, 150), U(5, 20)
            cz = {"kind": "linear", "lam": U(700, 1000), "n": 1,
                  "els": [{"t": "mirror", "R": "inf", "aoi": 0}, {"t": "gap", "d": U(300, 800)}, {"t": "mirror", "R": Rf, "aoi": aoi},
                          {"t": "gap", "d": Rf / 2 * U(0.97, 1.03)}, {"t": "brew", "d": U(2, 8), "n": U(1.5, 1.8), "ang": "B" if rg.random() < 0.7 else U(30, 70)},
                          {"t": "gap", "d": Rf / 2 * U(0.97, 1.03)}, {"t": "mirror", "R": Rf, "aoi": aoi}, {"t": "gap", "d": U(300, 800)},
                          {"t": "mirror", "R": "inf", "aoi": 0}]}
            r = analyze_cavity(cz)
            if abs(r["mt"]) < 0.95 and abs(r["ms"]) < 0.95:
                break
        cases.append({"f": "analyze", "a": cz})
        cases.append({"f": "analyze", "a": {"kind": "two", "lam": U(500, 1600), "n": U(1, 1.5), "L": L, "R1": R1, "R2": R2}})
        A = rg.normal(size=(4, 4)) + 3 * np.eye(4)
        cases.append({"f": "pinv", "a": {"R": A, "off": rg.normal(size=4), "kmax": 1e12}})
        cases.append({"f": "pinv", "a": {"R": A[:, :3], "off": rg.normal(size=4), "kmax": 1e12}})
        cases.append({"f": "sv2", "a": {"M": rg.normal(size=(2, 2))}})
        g = default_geo()
        g.update(d12=U(50, 400), d2A=U(50, 400), dAB=U(50, 600), aoi1=U(0, 60), aoi2=U(0, 60), pitch1=U(0.1, 0.5), lever1=U(10, 50),
                 pitch2=U(0.1, 0.5), lever2=U(10, 50), sense=[int(rg.choice([-1, 1])) for _ in range(4)])
        cases.append({"f": "geo", "a": {"g": g, "tilts": rg.normal(size=4) * 1e-3}})
        cases.append({"f": "fromgeo", "a": {"g": g}})
        T, sec = _random_table(rg)
        cases.append({"f": "chain", "a": {"T": T, "sec": sec, "turns": rg.normal(size=4) * 0.2}})
        ops = []
        for _ in range(10):
            k, p = str(rg.choice(["piv", "rev", "check"])), int(rg.integers(0, 2))
            ops.append({"k": k, "p": p, "c": str(rg.choice(list(CORNERS))), "f": str(rg.choice(["sh", "sv"])), "on": bool(rg.integers(0, 2)),
                        "v": int(rg.integers(0, 2)), "obs": int(rg.choice([-1, 0, 1]))})
        cases.append({"f": "mount", "a": {"T": T, "sec": sec, "ops": ops}})
        lam_um = U(0.5, 1.6)
        cases.append({"f": "fiber", "a": {"q1": [U(-50, 50), U(5, 100)], "q2": [U(-20, 20), U(5, 100)], "k": 2 * math.pi / lam_um,
                      "d": U(-3, 3), "th": U(-0.05, 0.05),
                      "p": {"lam": lam_um, "w1": U(2, 8), "w2": U(2, 8), "z": U(-60, 60), "dx": U(-3, 3), "dy": U(-3, 3), "tx": U(-0.03, 0.03), "ty": U(-0.03, 0.03), "n": U(1, 1.5)}}})
        cases.append({"f": "modes", "a": {"p": {"lam": U(500, 1600), "w0": U(50, 500), "zm": U(0, 200), "ax": U(-100, 100), "ay": U(-100, 100),
                      "tx": U(-1, 1), "ty": U(-1, 1)}, "nmax": 12}})
        cases.append({"f": "frac", "a": {"t": U(-3, 3), "den": int(rg.choice([8, 16, 32, 64, 128]))}})
    return cases + _line_cases(seed + 7, n_each) + _stab_cases(seed + 11, n_each)


def _line_cases(seed, n_each):
    """Resonator cases from their own generator (so the other cases keep their inputs): high and low finesse, critical
    coupling and the limits R = 0, R = 1."""
    rg = np.random.default_rng(seed)
    U = lambda lo, hi: float(rg.uniform(lo, hi))
    fixed = [(1 - 1e-10, 1 - 5e-10, 0.0), (0.25, 0.25, 0.0), (0.9, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.9, 0.0), (1.0, 0.9, 0.0), (0.0, 0.0, 0.0), (0.98 * 0.99, 0.98, 0.01), (0.17, 0.17, 0.0), (0.18, 0.18, 0.0)]
    out = []
    for i in range(n_each + len(fixed)):
        if i < len(fixed):
            R1, R2, loss = fixed[i]
        elif i % 2:
            R1, R2, loss = U(0.9, 0.99999), U(0.9, 0.99999), U(0, 0.05)
        else:
            R1, R2, loss = U(0, 1), U(0, 1), U(0, 0.9)
        cav = {"tol": U(0.005, 0.1), "deg": "line" if i < len(fixed) else str(rg.choice(["line", "tol"])), "Rp1": 100 * R1, "Rp2": 100 * R2, "loss": 100 * loss}
        out.append({"f": "line", "a": {"R1": R1, "R2": R2, "loss": loss, "x": U(-0.5, 0.5), "FSR": U(1e7, 2e10), "lam": U(4e-4, 1.6e-3), "cav": cav}})
    return out


def _stab_cases(seed, n_each):
    """Mirror-tilt and stability-scan cases (own generator): two-mirror, folded (with a Brewster plate) and ring cavities with
    3 to 5 mirrors, kept away from the stability edges."""
    rg = np.random.default_rng(seed)
    U = lambda lo, hi: float(rg.uniform(lo, hi))
    M = lambda R, aoi=0: {"t": "mirror", "R": R, "aoi": aoi}
    G = lambda d: {"t": "gap", "d": d}

    def stable(c):
        mt, ms = scan_m(c)
        return abs(mt) < 0.9 and abs(ms) < 0.9
    out = []
    for i in range(n_each):
        while True:
            kind = ("two", "linear", "ring")[i % 3]
            if kind == "two":
                c = {"kind": "two", "lam": U(500, 1600), "n": U(1, 1.5), "L": U(20, 400), "R1": U(40, 600) * (-1 if rg.random() < 0.2 else 1), "R2": U(40, 600)}
            elif kind == "linear":
                R = U(80, 200)
                c = {"kind": "linear", "lam": U(600, 1100), "n": 1, "els": [M("inf" if rg.random() < 0.5 else U(500, 2000)), G(U(100, 600)), M(R, U(2, 15)), G(R / 2 * U(0.98, 1.1)),
                     {"t": "brew", "d": U(2, 6), "n": U(1.5, 1.8), "ang": "B"}, G(R / 2 * U(0.98, 1.1)), M(R, U(2, 15)), G(U(100, 600)), M("inf" if rg.random() < 0.5 else U(500, 2000))]}
            else:
                nm = int(rg.integers(3, 6))
                aoi = 90 - 180 / nm
                els = []
                for k in range(nm):
                    els += [M(U(300, 1500) if k == 0 or rg.random() < 0.3 else "inf", aoi), G(U(60, 250))]
                c = {"kind": "ring", "lam": U(500, 1600), "n": 1, "ringEls": els, "els": []}
            if stable(c):
                break
        out.append({"f": "tilt", "a": c})
        if i % 4 == 0:
            key = {"two": "L", "linear": "e3.d", "ring": "e1.d"}[kind]
            v = scan_get(c, key)
            out.append({"f": "scan", "a": {"cav": c, "key": key, "lo": v * U(0.5, 0.8), "hi": v * U(1.3, 2.2)}})
            out.append({"f": "scan", "a": {"cav": c, "key": key, "lo": 0, "hi": U(1e3, 1e5)}})          # long ranges
            key = {"two": "R1", "linear": "folds", "ring": "e0.R"}[kind]
            lo, hi = (0, U(30, 80)) if key == "folds" else (-U(500, 2000), U(500, 2000))
            out.append({"f": "scan", "a": {"cav": c, "key": key, "lo": lo, "hi": hi}})
    return out


def _pulse_cases(seed, n_each):
    """Pulsed-source cases (own generator): beam lines with dispersive slabs, thick lenses and Brewster plates, and cavities
    (two-mirror, folded with a Brewster crystal, ring)."""
    rg = np.random.default_rng(seed)
    U = lambda lo, hi: float(rg.uniform(lo, hi))
    G = lambda d: {"t": "gap", "d": d}
    key = lambda: str(rg.choice(["fs", "bk7", "sapphire", "sf11"]))
    out = []
    for i in range(n_each):
        src = {"lam": U(450, 1550), "pshape": "sech2" if i % 3 == 0 else "gauss", "ptau": U(10, 300), "prep": U(1, 1000), "pavg": U(0.01, 5)}
        els = [G(U(10, 200)), {"t": "lens", "f": U(50, 300)}, G(U(20, 200)), {"t": "slab", "d": U(1, 30), "n": U(1.4, 1.8), "glass": key()},
               G(U(10, 100)), {"t": "thick", "R1": U(50, 300), "R2": -U(50, 300), "d": U(2, 15), "n": U(1.4, 1.8), "glass": key()},
               G(U(10, 100)), {"t": "brew", "d": U(1, 8), "n": U(1.4, 1.8), "ang": "B", "glass": key()},
               {"t": "mirror", "R": U(100, 900), "aoi": U(0, 20)}, G(U(50, 600))]
        b = {**src, "n0": 1, "inMode": "waist", "w0": U(100, 1500), "zw": U(-100, 200), "els": els}
        out.append({"f": "pulse", "a": {"b": b, "z": U(0, 400)}})
        extra = {**src, "Rp2": U(50, 99.5), "gddX": U(-2000, 2000), "n": 1}
        kind = i % 3
        while True:
            if kind == 0:
                cav = {**extra, "kind": "two", "R1": U(200, 3000), "R2": U(200, 3000), "L": U(100, 1500)}
            elif kind == 1:
                R, aoi = U(80, 150), U(2, 10)
                gap = R / 2 * U(1.0, 1.04)
                cav = {**extra, "kind": "linear", "els": [{"t": "mirror", "R": "inf"}, G(U(300, 700)), {"t": "mirror", "R": R, "aoi": aoi}, G(gap),
                       {"t": "brew", "d": U(2, 6), "n": 1.76, "ang": "B", "glass": "sapphire"}, G(gap), {"t": "mirror", "R": R, "aoi": aoi}, G(U(500, 900)), {"t": "mirror", "R": "inf"}]}
            else:
                cav = {**extra, "kind": "ring", "ringEls": [{"t": "mirror", "R": U(500, 2000), "aoi": U(2, 12)}, G(U(100, 300)),
                       {"t": "slab", "d": U(2, 20), "n": 1.5, "glass": key()}, G(U(100, 300)), {"t": "mirror", "R": "inf", "aoi": 10}, G(U(100, 300))]}
            r = analyze_cavity(cav)
            if r.get("psiT") is not None and max(abs(r["mt"]), abs(r["ms"])) < 0.97:
                break
        out.append({"f": "pulse", "a": {"cav": cav}})
    return out


def _js_crosscheck(report):
    root, node = _find_root(), shutil.which("node")
    if not node or not root:
        print("note  JS cross-check skipped: " + ("Node.js not found" if not node else "beams.html / align.html not found next to this file"))
        return
    cases = _random_cases() + _pulse_cases(20261203, 18)
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, "xcheck.js")
        with open(js, "w", encoding="utf-8", newline="") as fh:
            fh.write(_JS)
        r = subprocess.run([node, js, root], input=json.dumps(_jsonable(cases)), capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        report("JS cross-check runs", False, r.stderr.strip()[:400])
        return
    res = json.loads(r.stdout)
    groups = {}
    for c, j in zip(cases, res):
        w, prob = _compare(_py_case(c), j)
        g = groups.setdefault(c["f"], [0, 0.0, None])
        g[0] += 1
        g[1] = max(g[1], w)
        g[2] = g[2] or prob
    names = {"elements": "element matrices + augmented misalignment", "q": "q law, beam(), Gouy", "cavity": "round-trip stability and mode",
             "two": "two-mirror cavity formulas", "overlap": "overlap and Kogelnik-Li lens", "analyze": "beams page analyzeCavity (folded + slab, Z-fold + Brewster plate, two-mirror): m, q, Gouy, FSR, spacing, spots",
             "pinv": "align page SVD pseudo-inverse: S, X, cond, turns", "sv2": "2x2 closed-form singular values", "geo": "two-mirror beam walk and response matrix",
             "chain": "table layout: distances, AOI, ray at every optic, section response (many mirrors, lenses)",
             "fromgeo": "older two-mirror geometry converted to a table",
             "mount": "mount pivot corner, reversed knobs and the mount check",
             "line": "beams page resonator: finesses, linewidth, lifetime, Q, Airy T / R / circulating, coupling, degeneracy criterion",
             "tilt": "beams page mirror-tilt sensitivity (two-mirror, folded, ring): axis shift and slope at every mirror, spots",
             "scan": "beams page stability scan: edges and stable bands",
             "pulse": "beams page pulsed source: GDD, durations, spots, fluence and intensity along a line and in cavities",
             "fiber": "fiber coupling overlap", "modes": "HG misalignment power fractions", "frac": "knob turn fractions"}
    for f, (cnt, w, prob) in groups.items():
        report(f"JS = Python: {names.get(f, f)} ({cnt} random cases)", prob is None and w < (1e-9 if f in ("pulse", "tilt", "scan") else 1e-12), prob or f"worst relative difference {w:.1e}")


def _selftest():
    results = []

    def report(name, ok, detail=""):
        results.append(bool(ok))
        print(("ok    " if ok else "FAIL  ") + name + (f"  -- {detail}" if detail else ""))

    def close(a, b, tol=1e-9):
        return abs(a - b) <= tol * max(1, abs(a), abs(b))

    def rel(a, b):
        return abs(a - b) / max(1e-300, abs(b))

    # ---- 1. ABCD and Gaussian beams (Saleh & Teich ch. 3; Siegman ch. 15, 17, 20) ----
    lam, w0, f = 1.064e-3, 1.0, 100.0          # mm
    zR = math.pi * w0 * w0 / lam
    b = beam(q_apply(lens(f), q_waist(w0, lam)), lam)
    zx, wx = f / (1 + (f / zR) ** 2), w0 * (f / zR) / math.sqrt(1 + (f / zR) ** 2)
    report("collimated beam focused by f: waist at f/(1 + (f/zR)^2), w0' = w0 (f/zR)/sqrt(1 + (f/zR)^2)",
           close(-b["z"], zx, 1e-12) and close(b["w0"], wx, 1e-12), f"{-b['z']:.6f} mm, {b['w0'] * 1e3:.4f} um")
    w0b, fb, z = 0.3, 200.0, 500.0
    zRb = math.pi * w0b ** 2 / lam
    q = q_apply(system(prop(z), lens(fb)), q_waist(w0b, lam))
    zp, wp = fb + (z - fb) * fb * fb / ((z - fb) ** 2 + zRb ** 2), w0b * fb / math.sqrt((z - fb) ** 2 + zRb ** 2)
    bb = beam(q, lam)
    report("waist after a lens: z' = f + (z - f) f^2/((z - f)^2 + zR^2), w0' = w0 f/sqrt((z - f)^2 + zR^2)",
           close(-bb["z"], zp, 1e-10) and close(bb["w0"], wp, 1e-10), f"z' = {-bb['z']:.6f} mm, w0' = {bb['w0'] * 1e3:.5f} um")
    s = 150.0
    sp = 1 / (1 / f - 1 / s)
    M = system(prop(s), lens(f), prop(sp))
    report("imaging 1/s + 1/s' = 1/f: B = 0, A = -s'/s, D = -s/s'", abs(M[0, 1]) < 1e-9 and close(M[0, 0], -sp / s, 1e-12) and close(M[1, 1], -s / sp, 1e-12),
           f"B = {M[0, 1]:.1e}, A = {M[0, 0]:.6f}")
    Ms = slab(10, 1.5)
    report("slab acts as free space d/n (focus shift d(1 - 1/n)); interface det = n1/n2", close(Ms[0, 1], 10 / 1.5) and close(det2(interface_flat(1, 1.5)), 1 / 1.5))
    R1, R2, d, n = 100.0, -80.0, 8.0, 1.5
    Mt = thick_lens(R1, R2, d, n)
    inv = (n - 1) * (1 / R1 - 1 / R2 + (n - 1) * d / (n * R1 * R2))
    report("thick lens: -C = (n - 1)[1/R1 - 1/R2 + (n - 1)d/(n R1 R2)] (lensmaker), det = 1", close(-Mt[1, 0], inv, 1e-12) and close(det2(Mt), 1, 1e-12),
           f"f = {-1 / Mt[1, 0]:.6f} mm")
    Mtel = system(lens(50), prop(250), lens(200))
    report("telescope f1 + f2 apart: C = 0, A = -f2/f1", abs(Mtel[1, 0]) < 1e-15 and close(Mtel[0, 0], -4, 1e-12))
    report("Gouy phase over L from a waist = atan(L/zR)", close(gouy(prop(0.7 * zR), q_waist(w0, lam)), math.atan(0.7)))
    lam2, w02 = 1e-3, 0.05
    zR2 = math.pi * w02 ** 2 / lam2
    _, psi = trace(complex(-10 * zR2, zR2), prop(10 * zR2), prop(10 * zR2))
    report("Gouy phase from -10 zR to +10 zR = 2 atan(10)", close(psi, 2 * math.atan(10), 1e-12), f"{psi:.9f} rad")
    th, R = 0.3, 200.0
    report("mirror at incidence theta: f = R cos(theta)/2 tangential, R/(2 cos(theta)) sagittal",
           close(-1 / mirror(R, th, "t")[1, 0], R * math.cos(th) / 2) and close(-1 / mirror(R, th, "s")[1, 0], R / (2 * math.cos(th))))
    report("q_from(w, R) round trip through beam()", (lambda bq: close(bq["w"], 0.4) and close(bq["R"], -350.0))(beam(q_from(0.4, -350.0, lam), lam)))
    # Brewster plate (not in the pages): closed forms d sqrt(n^2+1)/n^4 (t) and /n^2 (s); d = 1, n = 1.6 -> 0.288 / 0.737
    Bt, Bs = brewster_plate(1.0, 1.6)
    et, es = math.sqrt(1.6 ** 2 + 1) / 1.6 ** 4, math.sqrt(1.6 ** 2 + 1) / 1.6 ** 2
    report("Brewster plate from tilted-interface matrices: B_t = d sqrt(n^2+1)/n^4, B_s = d sqrt(n^2+1)/n^2 (Kogelnik et al. 1972)",
           close(Bt[0, 1], et, 1e-12) and close(Bs[0, 1], es, 1e-12) and close(Bt[0, 0], 1, 1e-12) and abs(Bt[1, 0]) < 1e-15,
           f"d = 1 mm, n = 1.6: {Bt[0, 1]:.4f} / {Bs[0, 1]:.4f} mm")
    Mw = thick_lens(R1, R2, d, n, 1.33)
    report("thick lens in a medium n0: -C = ((n - n0)/n0)[1/R1 - 1/R2 + (n - n0)d/(n R1 R2)]",
           close(-Mw[1, 0], (n - 1.33) / 1.33 * (1 / R1 - 1 / R2 + (n - 1.33) * d / (n * R1 * R2)), 1e-12))
    # fold compensation with a Brewster plate: the g = 0 edges of both planes coincide when d_s - d_t = sum(f_s - f_t)
    Nb, db, nb, Rm = None, 4.0, 1.76, 100.0
    Nb = math.sqrt(nb * nb + 1) * (nb * nb - 1) / nb ** 4
    worst = 0.0
    for folds in (1, 2):
        sk = (2 if folds == 1 else 1) * Nb * db / Rm          # sin(th) tan(th) = 2Nd/R (one fold) or Nd/R (two folds)
        thk = math.acos((-sk + math.sqrt(sk * sk + 4)) / 2)
        ftk = Rm * math.cos(thk) / 2
        dtk = db * math.sqrt(nb * nb + 1) / nb ** 4
        gap = (folds * ftk - dtk) / 2                         # air on each side of the plate: effective arm = folds * f_t
        mid = [{"t": "gap", "d": gap}, {"t": "brew", "d": db, "n": nb, "ang": "B"}, {"t": "gap", "d": gap}]
        fold = {"t": "mirror", "R": Rm, "aoi": thk / DEG}
        els = [{"t": "mirror", "R": "inf"}, {"t": "gap", "d": 500}, fold] + mid + \
              ([{"t": "mirror", "R": "inf"}] if folds == 1 else [fold, {"t": "gap", "d": 300}, {"t": "mirror", "R": "inf"}])
        rk = analyze_cavity({"kind": "linear", "lam": 800, "n": 1, "els": els})
        target = -1.0 if folds == 1 else 1.0
        worst = max(worst, abs(rk["mt"] - target), abs(rk["ms"] - target))
    report("Brewster fold compensation: one fold 2Nd = R sin(th) tan(th), two folds Nd = R sin(th) tan(th) put both planes on the same "
           "stability edge (N = sqrt(n^2+1)(n^2-1)/n^4)", worst < 1e-12, f"worst |m - edge| = {worst:.1e}")
    Pt, Ps = tilted_plate(10, 1.5, 0.0)
    report("tilted plate at normal incidence = slab", np.allclose(Pt, slab(10, 1.5), atol=1e-14) and np.allclose(Ps, slab(10, 1.5), atol=1e-14))

    # ---- 2. misalignment (Siegman 15.4) ----
    report("decentred lens deflects a centred ray by dx/f", close((misaligned(lens(f), 0.5, 0) @ [0, 0, 1])[1], 0.5 / f))
    report("tilted mirror deflects by 2 alpha; out-of-plane knob by 2 alpha cos(AOI)",
           close(mirror_mis(INF, 0, "t", 0, 0.001)[1, 2], 0.002) and close(mirror_tilt_deflection(0.001, math.pi / 4, "out"), 0.002 * math.cos(math.pi / 4)))
    X = misaligned_len(slab(10, 1.5), 0, 1e-3, 10) @ [0, 0, 1]
    report("tilted slab shifts the beam by d delta (1 - 1/n), direction unchanged", close(X[0], 10e-3 * (1 - 1 / 1.5), 1e-12) and abs(X[1]) < 1e-15,
           f"{X[0] * 1e3:.6f} um")

    # ---- 3. cavities (Siegman ch. 19, 21; Kogelnik & Li 1966) ----
    Lc = 100.0
    cf = two_mirror(Lc, Lc, Lc, lam)
    report("confocal: w0 = sqrt(lam L/2 pi) at L/2, mirror spots sqrt(lam L/pi)",
           cf["stable"] and close(cf["w0"], math.sqrt(lam * Lc / (2 * math.pi))) and close(cf["z1"], Lc / 2) and close(cf["w1"], math.sqrt(lam * Lc / math.pi)))
    Rn = 1.02 * Lc
    RT = system(prop(Lc / 2), mirror(Rn), prop(Lc), mirror(Rn), prop(Lc / 2))
    bc, cn = beam(cavity_mode(RT), lam), two_mirror(Lc, Rn, Rn, lam)
    report("round-trip mode = two-mirror formula (near-confocal, reference at the centre)", close(bc["w"], cn["w0"], 1e-9) and abs(bc["z"]) < 1e-9)
    sym = two_mirror(100, 102, 102, lam)
    gS = 1 - 100 / 102
    report("symmetric: w0^2 = (lam/2pi) sqrt(L(2R - L)), w_mirror^2 = (lam L/pi)/sqrt(1 - g^2)",
           close(sym["w0"], math.sqrt(lam / (2 * math.pi) * math.sqrt(100 * (204 - 100))), 1e-10) and close(sym["w1"], math.sqrt(lam * 100 / math.pi / math.sqrt(1 - gS * gS)), 1e-10))
    hs = two_mirror(99, INF, 100, lam)
    report("hemispherical: waist on the flat mirror, w0^2 = (lam/pi) sqrt(L(R - L))",
           hs["stable"] and abs(hs["z1"]) < 1e-9 and close(hs["w0"], math.sqrt(lam / math.pi * math.sqrt(99 * 1)), 1e-10))
    report("stability edges g1 g2 = 0 and 1 flagged", two_mirror(100, INF, 100, lam)["edge"] and two_mirror(100, INF, INF, lam)["edge"]
           and not two_mirror(100, INF, 100, lam)["stable"])
    g1, g2 = 1 - Lc / 300, 1 - Lc / 150
    RT2 = system(prop(Lc), mirror(150), prop(Lc), mirror(300))
    report("(A + D)/2 = 2 g1 g2 - 1", close(stability(RT2), 2 * g1 * g2 - 1, 1e-12))
    _, psi_rt = trace(cavity_mode(RT2), prop(Lc), mirror(150), prop(Lc), mirror(300))
    report("round-trip Gouy summed along the path = 2 acos(sqrt(g1 g2)) = two_mirror gouyRT",
           close(psi_rt, 2 * math.acos(math.sqrt(g1 * g2)), 1e-9) and close(two_mirror(Lc, 300, 150, lam)["gouyRT"], psi_rt, 1e-9), f"{psi_rt:.6f} rad")
    report("cos(round-trip Gouy) = m = (A + D)/2", close(math.cos(psi_rt), stability(RT2), 1e-12))
    rc = analyze_cavity({"kind": "two", "R1": Lc, "R2": Lc, "L": Lc, "lam": 1064, "n": 1})
    report("confocal: transverse spacing = FSR/2, FSR = c/2L", close(rc["dT"], rc["FSR"] / 2, 1e-10) and close(rc["FSR"], C_MM / (2 * Lc), 1e-12),
           f"FSR = {rc['FSR'] / 1e9:.6f} GHz")
    rp = analyze_cavity({"kind": "linear", "lam": 1064, "n": 1, "els": [{"t": "mirror", "R": "inf"}, {"t": "gap", "d": 100}, {"t": "mirror", "R": 500}]})
    report("planar-concave: spacing/FSR = acos(sqrt(g1 g2))/pi", close(rp["dT"] / rp["FSR"], math.acos(math.sqrt(1 - 100 / 500)) / math.pi, 1e-10))
    L1, L2, Rf, tf = 400.0, 55.0, 100.0, 12 * DEG
    rf = analyze_cavity({"kind": "linear", "lam": 800, "n": 1, "els": [{"t": "mirror", "R": "inf"}, {"t": "gap", "d": L1},
                         {"t": "mirror", "R": Rf, "aoi": 12}, {"t": "gap", "d": L2}, {"t": "mirror", "R": "inf"}]})
    mf = lambda ff: 2 * (1 - L2 / ff) * (1 - L1 / ff) - 1
    report("folded cavity: m = 2 g1 g2 - 1 with f = R cos(theta)/2 (t) and R/(2 cos(theta)) (s)",
           close(rf["mt"], mf(Rf * math.cos(tf) / 2), 1e-12) and close(rf["ms"], mf(Rf / (2 * math.cos(tf))), 1e-12))

    # ---- 4. mode matching (Kogelnik & Li 1966) ----
    lw, w = 1e-3, 0.2
    zw = math.pi * w * w / lw
    e1, e2 = overlap(q_waist(w, lw), q_waist(2 * w, lw), lw), overlap(q_waist(w, lw), complex(0.7 * zw, zw), lw)
    report("overlap: w2 = 2 w1 -> 0.64; waists dz apart -> 1/(1 + (dz/2zR)^2)", close(e1, 0.64, 1e-12) and close(e2, 1 / (1 + 0.35 ** 2), 1e-12))
    q1, q2, k = complex(0.3 * zw, zw), complex(-0.2 * zw, 0.6 * zw), 2 * math.pi / lw
    x = np.linspace(-3, 3, 40001)
    fld = lambda qq: np.exp(-1j * k * x * x / (2 * qq))
    num = abs(np.trapezoid(fld(q1) * np.conj(fld(q2)), x)) ** 2 / (np.trapezoid(abs(fld(q1)) ** 2, x) * np.trapezoid(abs(fld(q2)) ** 2, x)) \
        if hasattr(np, "trapezoid") else abs(np.trapz(fld(q1) * np.conj(fld(q2)), x)) ** 2 / (np.trapz(abs(fld(q1)) ** 2, x) * np.trapz(abs(fld(q2)) ** 2, x))
    report("overlap formula = numerical overlap integral", close(num, overlap1(q1, q2, lw), 1e-8), f"{num:.9f} vs {overlap1(q1, q2, lw):.9f}")
    worst = 0.0
    for (wa, wb, D) in [(0.3, 0.1, 800.0), (0.05, 0.2, 400.0), (0.1, 0.1, 600.0)]:
        sols = match_lens(wa, wb, D, lam)
        for sl in sols:
            qo = q_apply(system(prop(sl["d1"]), lens(sl["f"]), prop(sl["d2"])), q_waist(wa, lam))
            worst = max(worst, abs(overlap(qo, q_waist(wb, lam), lam) - 1), abs(sl["d1"] + sl["d2"] - D) / D)
    report("Kogelnik-Li one-lens match gives eta = 1 and d1 + d2 = D (unequal and equal waists)", worst < 1e-9, f"worst {worst:.1e}")

    # ---- 5. fiber coupling (Joyce & DeLoach 1984; Saleh & Teich) ----
    lf, wf = 1.55, 5.2
    a = fiber_eta(lf, wf, wf, dx=2.3)
    bq = fiber_eta(lf, wf, wf, tx=0.04)
    cq = fiber_eta(lf, wf, wf, z=70)
    report("equal waists: offset exp(-d^2/w^2), tilt exp(-(pi w theta/lam)^2), defocus 4/(4 + (lam z/pi w^2)^2)",
           rel(a, math.exp(-2.3 ** 2 / wf ** 2)) < 1e-12 and rel(bq, math.exp(-(math.pi * wf * 0.04 / lf) ** 2)) < 1e-12
           and rel(cq, 4 / (4 + (lf * 70 / (math.pi * wf * wf)) ** 2)) < 1e-12)
    e = fiber_eta(lf, 4, 5.2, dx=3)
    report("w1 != w2 with offset: (2 w1 w2/(w1^2 + w2^2))^2 exp(-2 d^2/(w1^2 + w2^2))", rel(e, (2 * 4 * 5.2 / (16 + 5.2 ** 2)) ** 2 * math.exp(-18 / (16 + 5.2 ** 2))) < 1e-12)
    wa_, wb_, tq, zq = 3.1, 5.2, 0.02, 60.0
    et = fiber_eta(lf, wa_, wb_, tx=tq)
    ez = fiber_eta(lf, wa_, wb_, z=zq)
    report("w1 != w2: tilt (2w1w2/(w1^2+w2^2))^2 exp(-2 (pi w1 w2 theta/lam)^2/(w1^2+w2^2)); "
           "defocus 4/((w1/w2 + w2/w1)^2 + (lam z/(pi w1 w2))^2)",
           rel(et, (2 * wa_ * wb_ / (wa_ ** 2 + wb_ ** 2)) ** 2 * math.exp(-2 * (math.pi * wa_ * wb_ * tq / lf) ** 2 / (wa_ ** 2 + wb_ ** 2))) < 1e-12
           and rel(ez, 4 / ((wa_ / wb_ + wb_ / wa_) ** 2 + (lf * zq / (math.pi * wa_ * wb_)) ** 2)) < 1e-12, f"{et:.6f}, {ez:.6f}")
    kf = 2 * math.pi / lf
    zr = lambda ww: math.pi * ww * ww / lf
    qa, qb = complex(45, zr(4.1)), complex(0, zr(5.2))
    xs = np.linspace(-80, 80, 64001)
    u1 = np.exp(-1j * kf * (xs - 1.7) ** 2 / (2 * qa) - 1j * kf * 0.03 * xs)
    u2 = np.exp(-1j * kf * xs ** 2 / (2 * qb))
    tz = getattr(np, "trapezoid", None) or np.trapz
    numf = abs(tz(u1 * np.conj(u2), xs)) ** 2 / (tz(abs(u1) ** 2, xs) * tz(abs(u2) ** 2, xs))
    report("fiber closed form = numerical overlap (offset + tilt + defocus + unequal waists)", rel(overlap_1d(qa, qb, kf, 1.7, 0.03), numf) < 1e-6)
    t1 = tol_1db(lambda dd: fiber_eta(lf, wf, wf, dx=dd), -15, 15, 4001)
    report("1 dB lateral tolerance = w sqrt(0.1 ln 10) = 0.480 w", rel(t1["plus"], wf * math.sqrt(0.1 * math.log(10))) < 1e-3, f"+-{t1['plus']:.4f} um")

    # ---- 6. cavity misalignment, HG modes (Anderson 1984) ----
    cm = cavity_modes(1064, 200, 0, 90, -50, 0.8, 0.3, nmax=40)
    th0 = 1.064 / (math.pi * 200)
    report("HG powers sum to 1; TEM00 = exp(-(a/w0)^2 - (alpha/theta0)^2)", abs(sum(m[2] for m in cm["modes"]) - 1) < 1e-12
           and rel(cm["P00"], math.exp(-(90 / 200) ** 2 - (0.8e-3 / th0) ** 2 - (50 / 200) ** 2 - (0.3e-3 / th0) ** 2)) < 1e-12)
    worst = 0.0
    cmx = cavity_modes(1064, 200, 0, 130, 0, 0.9, 0)
    xs = np.linspace(-1600, 1600, 16001)
    kk = 2 * math.pi / 1.064
    u0 = np.array([hg_u(0, xx - 130, 200) for xx in xs]) * np.exp(1j * kk * 0.9e-3 * xs)
    for nn in range(6):
        un = np.array([hg_u(nn, xx, 200) for xx in xs])
        worst = max(worst, abs(abs(tz(u0 * un, xs)) ** 2 - cmx["Px"][nn]))
    report("Poisson weights = numerical overlap with normalised HG_n (n = 0..5)", worst < 1e-9, f"max difference {worst:.1e}")
    report("cavity TEM00 = fiber coupling for equal waists", rel(cavity_modes(1550, 5.2, 0, 1.5, 0, 30, 0)["P00"], fiber_eta(1.55, 5.2, 5.2, dx=1.5, tx=0.03)) < 1e-12)

    # ---- 7. alignment correction ----
    A = np.array([[3, 1, -2, 0.5], [0.2, 4, 1, -1], [1, -1, 2.5, 0.3], [0.7, 0.1, -0.4, 1.9]])
    Uu, S, V = svd_sorted(A)
    report("SVD rebuilds A and pinv = numpy.linalg.pinv", np.allclose(Uu * S @ V.T, A, atol=1e-12) and np.allclose(pinv(A)["X"], np.linalg.pinv(A), atol=1e-12))
    Rm = np.array([[6.4, 0.3, 4.1, -0.2], [0.4, 4.5, 0.1, 2.9], [11.9, 0.6, 9.6, -0.3], [0.8, 8.4, 0.2, 6.8]])
    tt = np.array([0.21, -0.13, -0.32, 0.17])
    sol = solve_turns(Rm, -(Rm @ tt))
    report("least squares recovers known knob turns", np.max(abs(sol["t"] - tt)) < 1e-12)
    g = {**default_geo(), "aoi1": 45, "aoi2": 30}
    tl = [0.002, -0.001, 0.0015, 0.003]
    c1, c2 = math.cos(45 * DEG), math.cos(30 * DEG)
    d12, d2A, dAB = g["d12"], g["d2A"], g["dAB"]
    ex = [2 * tl[0] * (d12 + d2A) + 2 * tl[2] * d2A, 2 * c1 * tl[1] * (d12 + d2A) + 2 * c2 * tl[3] * d2A,
          2 * tl[0] * (d12 + d2A + dAB) + 2 * tl[2] * (d2A + dAB), 2 * c1 * tl[1] * (d12 + d2A + dAB) + 2 * c2 * tl[3] * (d2A + dAB)]
    report("beam walk from 3x3 matrices = hand formula x_A = 2 a1 (d12 + d2A) + 2 a2 d2A", np.max(abs(np.array(walk_chain(g, tl)["spots"]) - ex)) < 1e-12)
    gr = geo_response(default_geo())
    Rg, kg = gr["R"], gr["k"]
    Dx = Rg[0, 0] * Rg[2, 2] - Rg[0, 2] * Rg[2, 0]
    report("det of the x block = 4 k1 k2 d12 dAB", rel(Dx, 4 * kg[0] * kg[2] * 150 * 350) < 1e-12)
    Rc = geo_response({**default_geo(), "dAB": 2})["R"]
    kap = pinv(Rc)["cond"]
    sx, sy = sv2(Rc[np.ix_([0, 2], [0, 2])]), sv2(Rc[np.ix_([1, 3], [1, 3])])
    report("condition number: targets 2 mm apart -> large (= 2x2 closed form); 350 mm -> small",
           rel(kap, max(sx + sy) / min(sx + sy)) < 1e-9 and kap > 300 and pinv(Rg)["cond"] < 50, f"kappa = {kap:.1f}")
    report("knob tilt per turn = pitch/lever (0.254 mm / 32 mm = 7.94 mrad)", close(knob_rad(default_geo(), 0), 0.254 / 32, 1e-15))
    report("turn fractions: 0.375 -> 3/8, 1.25 -> 1 1/4", frac_turn(0.375, 64)["text"] == "3/8 turn" and frac_turn(1.25, 16)["text"] == "1 1/4 turns")

    # ---- 7b. the table layout: many mirrors and lenses ----
    sec0 = {"m": ["m1", "m2"], "a": "a", "b": "b"}
    Rd, H = section_response(default_table(), sec0)["R"], geo_response(default_geo())["R"]
    flip = np.array([1, 1, -1, 1])          # identical mounts: the M2 H column has the opposite sign
    kd = 0.254 / 32
    report("default table (identical mounts) = the two-mirror formula with the M2 H column reversed; det of x block = -4 k^2 d12 dAB",
           np.max(abs(Rd - H * flip)) < 1e-12 and rel(Rd[0, 0] * Rd[2, 2] - Rd[0, 2] * Rd[2, 0], -4 * kd * kd * 150 * 350) < 1e-12)
    report("converted two-mirror default geometry keeps the old response matrix",
           np.max(abs(section_response(table_from_geo(default_geo()), sec0)["R"] - H)) < 1e-12)
    rg = np.random.default_rng(5)
    worst = 0.0
    for _ in range(60):
        gg = {**default_geo(), "d12": float(rg.uniform(20, 500)), "d2A": float(rg.uniform(0, 400)), "dAB": float(rg.uniform(2, 900)),
              "aoi1": float(rg.uniform(0, 89)), "aoi2": float(rg.uniform(0, 89)), "pitch1": float(rg.uniform(0.1, 0.6)),
              "lever2": float(rg.uniform(10, 50)), "sense": [int(v) for v in rg.choice([-1, 1], 4)]}
        H = geo_response(gg)["R"]
        worst = max(worst, np.max(abs(section_response(table_from_geo(gg), sec0)["R"] - H)) / np.max(abs(H)))
    report("two-mirror geometries converted to tables keep their response matrix", worst < 1e-10, f"worst relative difference {worst:.1e}")
    rg = np.random.default_rng(11)
    worst, h = 0.0, 1e-4
    for _ in range(25):
        T, sec = _random_table(rg)
        R = section_response(T, sec)["R"]
        ix = {e["id"]: i for i, e in enumerate(T["els"])}
        A, B = ix[sec["a"]], ix[sec["b"]]
        for c in range(4):
            p = _trace3d(T, sec, [h if i == c else 0 for i in range(4)])
            q = _trace3d(T, sec, [-h if i == c else 0 for i in range(4)])
            col = np.array([(p[i][ax] - q[i][ax]) / (2 * h) for i, ax in ((A, 0), (A, 1), (B, 0), (B, 1))])
            worst = max(worst, np.max(abs(col - R[:, c])) / max(np.max(abs(R[:, c])), 1e-9))
    report("ABCD chain = 3-D ray trace with tilted normals on random tables (3-7 mirrors, lenses)", worst < 1e-5,
           f"worst relative difference {worst:.1e}")

    # ---- 7c. the mount: pivot corner and the check ----
    rg = np.random.default_rng(23)
    bad, worst = 0, 0.0
    opposite = {"ul": "lr", "lr": "ul", "ur": "ll", "ll": "ur"}
    for _ in range(40):
        th, d = float(rg.uniform(0, 2 * math.pi)), float(rg.uniform(0.005, 0.05))
        n = np.array([math.cos(th), math.sin(th), 0.0])
        for c in CORNERS:
            worst = max(worst, np.linalg.norm(_plate(n, c, 0, 0.0) - n))
            for flip, want in ((False, corner_signs(c)), (True, corner_signs(opposite[c]))):
                h, v = _plate(n, c, 0, d, flip), _plate(n, c, 1, d, flip)
                bad += (np.sign(np.cross(n, h)[2]) != want["sh"]) + (np.sign(v[2]) != want["sv"])
                worst = max(worst, abs(math.asin(abs(v[2])) - math.atan(d / 32)), abs(math.asin(abs(np.cross(n, h)[2])) - math.atan(d / 32)))
    report("mount pivot corner -> knob senses = plate normal through the pivot and the two adjuster tips (upper left: +1, +1)",
           bad == 0 and worst < 1e-12 and corner_signs("ul") == {"sh": 1, "sv": 1}, f"40 normals x 4 corners, also upside down; largest error {worst:.1e}")
    bad = 0
    for sh in (1, -1):
        for sv in (1, -1):
            m = mirror_el("m", 0, 0, sh=sh, sv=sv)
            c = pivot_of(m)
            bad += corner_signs(c) != {"sh": sh, "sv": sv} or any(mount_reversed(m).values())
            set_reversed(m, "sh", True)
            bad += pivot_of(m) != c or m["sh"] != -sh
            for other in CORNERS:
                set_pivot(m, other)
                bad += m["sh"] != -corner_signs(other)["sh"] or m["sv"] != corner_signs(other)["sv"]
    report("pivot corner and reversed knobs are a lossless view of sh, sv; another corner keeps the reversal", bad == 0)
    AT = {"ul": (-1, 1), "ur": (1, 1), "ll": (-1, -1), "lr": (1, -1)}
    rg = np.random.default_rng(31)
    bad = n_checks = refused = 0

    def run(T, sec):
        nonlocal bad, n_checks, refused
        truth = json.loads(json.dumps(_jsonable(T)))
        piv = {}
        for e, f in zip(T["els"], truth["els"]):
            if e["k"] == "mirror":
                f["sh"], f["sv"] = int(rg.choice([-1, 1])), int(rg.choice([-1, 1]))
                piv[e["id"]] = AT[str(rg.choice(list(AT)))]
        ix = {e["id"]: i for i, e in enumerate(T["els"])}
        for p in range(2):
            for v in range(2):
                q = mount_check_plan(T, sec, p, v)
                if q is None:
                    refused += 1
                    continue
                t = [0.0] * 4
                t[2 * p + v] = 0.25
                i = ix[sec["b" if q["plane"] else "a"]]
                moved = _trace3d(truth, sec, t, piv)[i][v] - _trace3d(truth, sec, [0.0] * 4, piv)[i][v]
                m = T["els"][ix[sec["m"][p]]]
                mount_check_apply(m, v, q["expect"], moved)
                n_checks += 1
                bad += m["sv" if v else "sh"] != truth["els"][ix[sec["m"][p]]]["sv" if v else "sh"]

    def lens_table(f, x, a, b):
        T = default_table()
        T["els"].insert(3, lens_el("l", x, 150, f))
        T["els"][4]["x"], T["els"][5]["x"] = x + a, x + b
        return T

    for _ in range(600):
        x, f = float(rg.uniform(20, 400)), float(rg.uniform(30, 330) * (-1 if rg.random() < 0.25 else 1))
        img = 1 / (1 / f - 1 / x) if abs(x - f) > 1e-6 else 0.0
        a = max(1.0, img + float(rg.uniform(-60, 60))) if 5 < img < 900 and rg.random() < 0.6 else float(rg.uniform(5, 500))
        run(lens_table(f, x, a, a + float(rg.uniform(1, 500))), {"m": ["m1", "m2"], "a": "a", "b": "b"})
    for _ in range(25):
        run(*_random_table(rg))
    report("mount check: the senses are recovered from a 3-D ray trace with real corner pivots (lenses, near images, random tables)",
           bad == 0 and n_checks > 1200 and refused > 15, f"{n_checks} knob checks, {bad} wrong, {refused} refused")
    s0 = {"m": ["m1", "m2"], "a": "a", "b": "b"}
    T1, T2 = lens_table(100, 200, 200.001, 200.002), lens_table(50, 75, 184, 484)
    ul = {"m2": AT["ul"]}
    mv = lambda T: _trace3d(T, s0, [0, 0, 0.25, 0], ul)[4][0] - _trace3d(T, s0, [0] * 4, ul)[4][0]
    e2, r2 = section_response(T2, s0)["R"][0, 2] / 4, mv(T2)
    report("mount check refuses both targets at the mirror's image, and a point past it where the pivot shift reverses the move",
           mount_check_plan(T1, s0, 1, 0) is None and abs(mv(T1)) > 0.04 and e2 * r2 < 0 and mount_check_plan(T2, s0, 1, 0) is None,
           f"expected {e2 * 1e3:.1f} um, corner pivot {r2 * 1e3:.1f} um")
    bad = n_checks = 0
    for real in CORNERS:
        for first in CORNERS:
            for knobs in ((0,), (1,), (0, 1)):
                m, g = mirror_el("m", 0, 0), corner_signs(real)
                set_pivot(m, first)
                for v in knobs:
                    f = "sv" if v else "sh"
                    mount_check_apply(m, v, m[f], g[f])
                set_pivot(m, real)
                n_checks += 1
                bad += (m["sh"], m["sv"]) != (g["sh"], g["sv"]) or any(mount_reversed(m).values())
    junk = {**mirror_el("m", 0, 0), "pivot": ["x"], "chk": "yes"}
    set_pivot(junk, "nowhere")
    set_pivot(junk, "lr")
    report("checking, then choosing the true corner, ends at the true mount (checked knobs keep their direction); junk pivot/chk ignored",
           bad == 0 and (junk["sh"], junk["sv"]) == (-1, -1), f"{n_checks} cases")

    # ---- 7b. linewidth, finesse, coupling (summed round trips; Ismail et al. 2016) ----
    worst = bal = 0.0
    for R1, R2, loss in ((0.99, 0.99, 0.0), (0.97, 0.995, 0.01), (0.5, 0.8, 0.1), (0.9, 0.6, 0.3), (0.2, 0.1, 0.0)):
        ln, V = cavity_line(R1, R2, loss), 1 - loss
        k = np.arange(6000)
        for x in (0.0, 0.001, 0.01, 0.13, 0.5, -0.27):
            z = ln["g"] * cmath.exp(-2j * math.pi * x)
            S = np.sum(z ** k)
            h = math.sqrt(R2 * V)
            circ = (1 - R1) * abs(S) ** 2
            Tn = abs(math.sqrt(1 - R1) * V ** 0.25 * math.sqrt(1 - R2) * S) ** 2
            Rn = abs(-math.sqrt(R1) + (1 - R1) * h * cmath.exp(-2j * math.pi * x) * S) ** 2
            a = airy_at(ln, x)
            worst = max(worst, rel(a["circ"], circ), abs(a["T"] - Tn), abs(a["R"] - Rn))
            bal = max(bal, abs(a["R"] + a["T"] + a["circ"] * (1 - math.sqrt(V)) * (1 + math.sqrt(V) * R2) - 1))
            if x == 0.0:
                worst = max(worst, abs(ln["Rres"] - Rn), abs(ln["Tres"] - Tn))
    report("Airy resonator = summed round trips; transmitted + reflected + lost in the loop = 1", worst < 1e-8 and bal < 1e-10,
           f"series {worst:.1e}, energy balance {bal:.1e}")
    worst = 0.0
    for g in (0.999, 0.9, 0.5, 0.25, 0.18):
        ln = cavity_line(g, g)
        half, a, b_ = airy_at(ln, 0)["circ"] / 2, 0.0, 0.5
        for _ in range(100):
            m = (a + b_) / 2
            a, b_ = (m, b_) if airy_at(ln, m)["circ"] > half else (a, m)
        worst = max(worst, rel(ln["F"], 1 / (2 * a)))
    edge, below, one = cavity_line(G_HALF, G_HALF), cavity_line(0.17, 0.17), cavity_line(math.exp(-math.pi), math.exp(-math.pi))
    report("Airy FWHM by bisection = asin formula; ends at R1 = R2 = 3 - 2 sqrt 2 = 17.2 % (F = 1); Lorentzian F = 1 at 4.32 %",
           worst < 1e-9 and close(edge["F"], 1, 1e-6) and below["F"] is None and close(G_HALF, 0.1716, 1e-4) and close(one["Florentz"], 1)
           and abs(one["R1"] - 0.0432) < 5e-5, f"worst {worst:.1e}")
    worst = 0.0
    for g in (0.98, 0.7, 0.3, 0.05):
        ln = cavity_line(g, g)
        H = line_hz(ln, 1.0, 1e-3)
        w, N = H["dnuL"] / 2, 20000
        k = np.arange(-N, N + 1)
        for x in (0.0, 0.02, 0.25, 0.5):
            tot = np.sum(w / math.pi / ((x - k) ** 2 + w * w)) + 2 * w / math.pi / (N + 0.5)
            worst = max(worst, rel(tot * (1 - g) / (1 - g * g), airy_at(ln, x)["circ"]))
    report("circulating Airy curve = sum of Lorentzians of FWHM 1/(2 pi tau), tau = t_rt/(-2 ln g)", worst < 1e-8, f"worst {worst:.1e}")
    ln = cavity_line(0.99, 0.99)
    H = line_hz(ln, C_MM / 200, 1.064e-3)
    F = math.pi * math.sqrt(0.99) / 0.01
    report("R = 99 % twice: F = pi sqrt(R)/(1 - R) = 312.6, three finesses agree, Q = nu/dnu = 2 pi nu tau at high finesse",
           abs(F - 312.6) < 0.05 and rel(ln["F"], F) < 1e-5 and rel(ln["Florentz"], F) < 5e-5 and rel(H["Q"], H["Qtau"]) < 5e-5,
           f"F = {ln['F']:.4f}, dnu = {H['dnu'] / 1e6:.4f} MHz, tau = {H['tau'] * 1e9:.2f} ns, Q = {H['Q']:.4e}")
    c, u, o = cavity_line(0.98 * 0.99, 0.98, 0.01), cavity_line(0.995, 0.98, 0.01), cavity_line(0.9, 0.98, 0.01)
    sym, shut, none, clo = cavity_line(0.95, 0.95), cavity_line(1, 0.9), cavity_line(0, 0.9), cavity_line(1, 1)
    report("coupling: critical at R1 = R2 (1 - loss) (R = 0, build-up 1/(1 - R1)), under / over; lossless symmetric T = 1; limits",
           c["coupling"] == "critical" and c["Rres"] < 1e-20 and close(c["buildup"], 1 / (1 - c["R1"])) and u["coupling"] == "under"
           and o["coupling"] == "over" and close(sym["Tres"], 1) and shut["coupling"] == "none" and close(shut["Rres"], 1)
           and none["F"] is None and close(none["Rres"], 0.9) and none["gain"] == INF and clo["F"] == INF and clo["Rres"] is None
           and line_hz(clo, 1e9, 1e-3)["tau"] == INF)

    z = [cavity_line(*a)["coupling"] for a in ((0, 0, 0), (0, 0.9, 0), (0.9, 0, 0), (0.9, 0.9, 1), (1, 0, 0))]
    u2 = cavity_line(1 - 1e-10, 1 - 5e-10)
    report("g = 0 is 'nocavity'; critical is relative to 1 - g; below F = 2 the degeneracy rule reports overlap",
           all(v == "nocavity" for v in z) and u2["coupling"] == "under" and cavity_line(1 - 3e-10, 1 - 3e-10)["coupling"] == "critical"
           and cavity_line(0.9801, 0.99, 0.01)["coupling"] == "critical"
           and deg_tolerance({"deg": "line"}, cavity_line(0.25, 0.25)) == {"tol": 0, "by": "overlap", "fallback": False}
           and deg_tolerance({"deg": "line"}, cavity_line(0.8, 0.8))["by"] == "line", f"nearly closed: {u2['coupling']}")
    R1, R2, Rf, tp = 0.98, 0.95, 0.9, 0.97
    fwd = math.sqrt(Rf) * math.sqrt(tp)                      # M1 -> fold -> plate -> M2, and the same back
    g = fwd * math.sqrt(R2) * fwd * math.sqrt(R1)
    lin = cavity_line(R1, R2, 1 - Rf ** 2 * tp ** 2)
    ring = cavity_line(R1, R2, 1 - Rf * tp)
    report("fold mirrors exactly: Rf^2 per standing-wave round trip, Rf in a ring, 1 - loss = product(1 - l_i)",
           close(lin["g"], g, 1e-12) and close(lin["Tres"], (1 - R1) * fwd ** 2 * (1 - R2) / (1 - g) ** 2, 1e-12)
           and close(ring["g"], math.sqrt(R1 * R2 * Rf * tp), 1e-12)
           and abs(cavity_line(R1, R2, 2 * (1 - Rf) + 2 * (1 - tp))["g"] / g - 1) > 0.01, f"g = {g:.6f}")

    # ---- 7c. stability zones and mirror tilt ----
    base = {"kind": "two", "lam": 1064, "R1": 100, "R2": 150, "L": 60}
    P = stability_scan(base, "L", 0, 300)["t"]
    report("two mirrors R 100 / 150: stable for 0 < L < R1 and R2 < L < R1 + R2",
           len(P["edges"]) == 3 and all(abs(e - v) < 1e-7 for e, v in zip(P["edges"], (100, 150, 250))) and len(P["bands"]) == 2, f"edges {P['edges']}")
    P = stability_scan({**base, "R2": 100}, "L", 0, 300)["t"]
    report("symmetric R = 100: one band 0 < L < 200, |m| only touches 1 at the confocal point", len(P["edges"]) == 1 and abs(P["edges"][0] - 200) < 1e-7
           and len(P["touch"]) == 1 and abs(P["touch"][0] - 100) < 1e-4 and len(P["bands"]) == 1)
    f, L1, L2 = 50.0, 500.0, 700.0
    zf = {"kind": "linear", "lam": 800, "els": [{"t": "mirror", "R": "inf"}, {"t": "gap", "d": L1}, {"t": "mirror", "R": 2 * f}, {"t": "gap", "d": 100},
          {"t": "mirror", "R": 2 * f}, {"t": "gap", "d": L2}, {"t": "mirror", "R": "inf"}]}
    e = [x - 2 * f for x in stability_scan(zf, "e3.d", 95, 115)["t"]["edges"]]
    d1, d2 = f * f / (L1 - f), f * f / (L2 - f)
    report("Z fold: stable for 0 < delta < f^2/(L2 - f) and f^2/(L1 - f) < delta < their sum", len(e) == 4 and all(abs(a - b) < 1e-8 for a, b in zip(e, (0, d2, d1, d1 + d2))), f"{e}")
    bad = []
    for L1, R, L2, hi in ((1000, 100, 1500, 2000), (2000, 20, 3000, 20000), (500, 100, 700, 1e6)):
        c = {"kind": "linear", "lam": 800, "els": [{"t": "mirror", "R": "inf"}, {"t": "gap", "d": L1}, {"t": "mirror", "R": R}, {"t": "gap", "d": R + 0.02},
             {"t": "mirror", "R": R}, {"t": "gap", "d": L2}, {"t": "mirror", "R": "inf"}]}
        d1, d2 = (R / 2) ** 2 / (L1 - R / 2), (R / 2) ** 2 / (L2 - R / 2)
        for p, P in stability_scan(c, "e3.d", 0, hi).items():
            want = [(R, R + d2), (R + d1, R + d1 + d2)]
            if len(P["bands"]) != 2 or any(abs(a - x) > 1e-6 or abs(b - y) > 1e-6 for (a, b), (x, y) in zip(P["bands"], want)):
                bad.append((L1, hi, p, P["bands"]))
    far, at = stability_scan({**base, "R2": 100}, "L", 0, 1e5)["t"], stability_scan({**base, "R2": 100}, "L", 100, 300)["t"]
    report("narrow Z-fold windows on long ranges; the confocal touching point on a long range and at the start of a range",
           not bad and len(far["touch"]) == 1 and abs(far["touch"][0] - 100) < 1e-3 and len(far["edges"]) == 1 and at["touch"] == [100]
           and len(at["edges"]) == 1 and abs(at["edges"][0] - 200) < 1e-6, f"{bad[:2]}")
    worst = 0.0
    for L, R1, R2 in ((60, 100, 150), (200, 100, 150), (150, -300, 400), (99, 100, 100)):
        T = cavity_tilt({"kind": "two", "lam": 1064, "L": L, "R1": R1, "R2": R2})
        for j, (a1, a2) in enumerate(((1e-3, 0), (0, 1e-3))):
            z1, x1c, z2, x2c = R1, R1 * a1, L - R2, R2 * a2          # centres of curvature, moved by R * tilt
            line = lambda z: x1c + (x2c - x1c) * (z - z1) / (z2 - z1)
            F = two_mirror_tilt(L, R1, R2, a1, a2)
            big = max(abs(line(0)), abs(line(L)))
            for p in "ts":
                got = T["plane"][p]["m"][j]
                worst = max(worst, abs(got[0]["x"] - line(0)) / big, abs(got[1]["x"] - line(L)) / big, abs(F["x1"] - line(0)) / big, abs(F["x2"] - line(L)) / big)
    report("tilted mirrors: axis = line through the centres of curvature = L (g2 a1 + a2)/(1 - g1 g2)", worst < 1e-9, f"worst {worst:.1e}")
    ring = [{"t": "mirror", "R": 1000, "aoi": 30}, {"t": "gap", "d": 200}, {"t": "mirror", "R": "inf", "aoi": 30}, {"t": "gap", "d": 200},
            {"t": "mirror", "R": "inf", "aoi": 30}, {"t": "gap", "d": 200}]
    T = cavity_tilt({"kind": "ring", "lam": 1064, "ringEls": ring})
    ft = 1000 * math.cos(30 * DEG) / 2
    xt, xs = T["plane"]["t"]["m"][0][0]["x"], T["plane"]["s"]["m"][0][0]["x"]
    report("3-mirror ring: out of plane x = R a; in plane (odd count flips x) x = -2a/(4/P - 1/f_t)", T["flip"] and close(xs, 1.0, 1e-9) and close(xt, -2e-3 / (4 / 600 - 1 / ft), 1e-9), f"t {xt:.7f}, s {xs:.7f} mm/mrad")

    # ---- 7d. pulsed source ----
    gv = [glass_dispersion(k, 800)["gvd"] for k in ("fs", "bk7", "sf11", "sapphire")]
    report("GVD at 800 nm: fused silica 36.16, N-BK7 44.65 fs^2/mm (Newport table); regression values of the Sellmeier fits: N-SF11 187.5, sapphire 58, silica at 1550 nm -28",
           abs(gv[0] - 36.16) < 0.1 and abs(gv[1] - 44.65) < 0.2 and abs(gv[2] - 187.5) < 1 and abs(gv[3] - 58) < 0.6
           and abs(glass_dispersion("fs", 1550)["gvd"] + 28) < 0.5 and glass_dispersion("bk7", 5000) is None, ", ".join(f"{v:.2f}" for v in gv))
    plate = {"t": "slab", "d": 10, "n": 1.4533, "glass": "fs"}
    M = lambda R: {"t": "mirror", "R": R}
    G = lambda d: {"t": "gap", "d": d}
    lin = pulse_cavity({"kind": "linear", "lam": 800, "els": [M("inf"), G(100), plate, G(100), M(1000)]})
    ring = pulse_cavity({"kind": "ring", "lam": 800, "ringEls": [M(1000), G(100), plate, G(100), M(1000), G(210)]})
    report("10 mm fused silica: 723 fs^2 per standing-wave round trip (passed twice), 362 fs^2 in a ring; group paths with n_g = 1.4671",
           abs(lin["gddGlass"] - 723.2) < 2 and abs(ring["gddGlass"] - 361.6) < 1 and abs(lin["gpath"] - 429.342) < 0.01 and abs(ring["gpath"] - 424.671) < 0.005,
           f"{lin['gddGlass']:.2f}, {ring['gddGlass']:.2f} fs^2")
    two = {"kind": "two", "lam": 800, "R1": 3000, "R2": 3000, "L": 1500, "pavg": 1, "Rp2": 95}
    a, none = pulse_cavity(two), pulse_cavity({**two, "Rp2": 100})
    report("repetition rate c/2L = 99.93 MHz at L = 1.5 m; 1 W out through R2 = 95 % is 200.1 nJ circulating; R2 = 100 % gives none",
           close(a["rep"], C_MM / 3000, 1e-12) and abs(a["E"] * 1e9 - 200.14) < 0.01 and none["E"] is None and not none["rows"], f"{a['rep'] / 1e6:.3f} MHz, {a['E'] * 1e9:.2f} nJ")
    R = pulse_beam({"lam": 1064, "w0": 100, "ptau": 100, "prep": 80, "pavg": 0.8, "els": [G(300)]})
    report("80 MHz, 0.8 W, 100 fs: 10 nJ, 93.9 kW; on w = 100 um F = 63.7 uJ/cm^2, I = 0.598 GW/cm^2",
           close(R["E"], 1e-8, 1e-12) and abs(R["P0"] - 93944) < 5 and abs(R["rows"][0]["F"] - 63.662e-6) < 1e-8 and abs(R["rows"][0]["I"] - 5.981e8) < 2e5,
           f"{R['E'] * 1e9:.3f} nJ, {R['P0'] / 1e3:.2f} kW")
    s_, g_ = pulse_after("sech2", 10, 2000), pulse_after("gauss", 20, 723.24)
    dW = 4 * math.acosh(math.sqrt(2)) / (math.pi * 10 / (2 * math.acosh(math.sqrt(2))))
    report("20 fs Gaussian after 723 fs^2: 102.2 fs; sech^2 far field tau -> phi2 x spectral FWHM",
           abs(g_["tau"] - 102.24) < 0.01 and abs(s_["tau"] / (2000 * dW) - 1) < 0.005 and abs(s_["peak"] * s_["tau"] / 10 - 1) < 0.01, f"{g_['tau']:.2f} fs, {s_['tau']:.1f} fs")

    # ---- 8. the page code itself ----
    _js_crosscheck(report)

    print(f"\n{sum(results)} of {len(results)} passed")
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
