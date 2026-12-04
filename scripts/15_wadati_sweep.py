"""Fine frequency sweep on the non-PT Wadati branch, for the figure of the revised paper.

Branch: g = x exp(-x^2/2), V = -g^2, G = g', N(s) = -s (the branch of scripts 02, 07, 08).
For each omega the script records P, P', Q = (1/2)<chi_0, Phi>, kappa, the largest
imaginary part among the enclosed eigenvalues, and the unstable count n_u.  chi_0 is
normalised by ||chi_0|| = ||Phi|| and its sign is transported by continuity from the
anchor omega = -0.5.  Q'(omega) is obtained afterwards by centred differences, and its
zero by a parabolic fit.

Outputs (in --outdir): wadati_sweep.csv, wadati_sweep_summary.csv
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("NHVK_SRC", str(Path(__file__).resolve().parents[1] / "src")))
from nhvk.core import make_grid
from nhvk.kappa import (build_wadati, chi0_at, enclosed_modes, kappa_at, move_omega,
                        n_unstable)
from nhvk.profiles import wadati_gaussian

LX, NGRID = 22.0, 320
OM_ANCHOR = -0.5
STEP = 0.01
OM_MIN, OM_MAX = -1.60, -0.15


def run(outdir: Path) -> None:
    t0 = time.time()
    x, D2, dx = make_grid(LX, NGRID)
    M, phi = build_wadati(wadati_gaussian, 1.0, OM_ANCHOR, x, D2, dx, -1.0, report=False)
    res = {}
    for direction in (-1, +1):
        ph, om, chi_prev = phi.copy(), OM_ANCHOR, None
        targets = (np.arange(OM_ANCHOR, OM_MIN - 1e-9, -STEP) if direction < 0
                   else np.arange(OM_ANCHOR + STEP, OM_MAX + 1e-9, STEP))
        for tgt in targets:
            tgt = round(float(tgt), 6)
            if abs(tgt - om) > 1e-12:
                p, o = move_omega(M, ph, om, tgt, dom=STEP)
                if p is None:
                    raise RuntimeError(f"continuation stopped at {o}")
                ph, om = p, o
            chi, Q, s1, s2, _, Lm = chi0_at(M, ph, om, dx, chi_prev=chi_prev)
            chi_prev = chi
            kap, Pp, _ = kappa_at(M, ph, om, dx, chi)
            enc, in_disk = enclosed_modes(Lm, om, x, LX)
            res[tgt] = (om, float(np.sum(np.abs(ph)**2)*dx), float(Pp), float(Q.real),
                        float(kap.real), float(np.max(enc.imag)), n_unstable(enc, 1e-4),
                        float(s2), float(np.sum(M.g*np.abs(ph)**2)*dx))
    keys = sorted(res)
    rows = [res[k] for k in keys]
    om = np.array([r[0] for r in rows])
    Q = np.array([r[3] for r in rows])
    Qp = np.gradient(Q, om)
    i = int(np.argmax(Q))
    a, b, c = np.polyfit(om[i-1:i+2], Q[i-1:i+2], 2)
    om_Qmax = -b/(2*a)
    Pp = np.array([r[2] for r in rows])
    with open(outdir/"wadati_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["omega", "P", "P_prime", "Q", "Q_prime", "kappa", "max_Im_lambda",
                    "n_unstable", "s_prev", "power_balance"])
        for r, q in zip(rows, Qp):
            w.writerow([r[0], r[1], r[2], r[3], float(q), r[4], r[5], r[6], r[7], r[8]])
    with open(outdir/"wadati_sweep_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["omega_of_Q_maximum", "max_P_prime", "min_P_prime", "max_abs_power_balance",
                    "min_s_prev"])
        w.writerow([om_Qmax, float(Pp.max()), float(Pp.min()),
                    float(max(abs(r[8]) for r in rows)), float(min(r[7] for r in rows))])
    print(f"{len(rows)} frequencies; Q has its maximum at omega = {om_Qmax:.5f}; "
          f"P' in [{Pp.min():.4f}, {Pp.max():.4f}]; min second singular value "
          f"{min(r[7] for r in rows):.3e}  [{time.time()-t0:.0f}s]")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    run(out)
