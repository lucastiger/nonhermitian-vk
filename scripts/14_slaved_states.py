"""Isolated ("slaved") states under a symmetry-breaking gain-loss perturbation.

Base family (PT-symmetric):  V = -2 sech^2 x,  G_0 = 0.3 sech x tanh x,  N(s) = -s.
Perturbation:                G = G_0 + eps h,  h(x) = (1 - 4x^2 + x) exp(-x^2/2)
(neither even nor odd, so the perturbed profile is not PT-symmetric).

On the base family the solvability function
        mu(omega) = <chi_0(omega), h Phi(omega)>
has a simple zero omega_bar.  Theorem 4 of the revised paper gives, for small
eps != 0, a unique stationary state near phi_{omega_bar}, at the single frequency
omega*(eps).  Theorem 5 says that lambda = 0 is then an algebraically simple
eigenvalue of the linearisation and that the second eigenvalue of the former
Jordan block leaves the origin along the imaginary axis,

        lambda_1(eps) = i eps mu'(omega_bar)/kappa(omega_bar) + O(eps^2).

The script computes omega_bar, mu'(omega_bar), kappa(omega_bar) on the base
family, solves for the slaved state on a ladder of eps of both signs, and
compares lambda_1 with the prediction on three grids.

Outputs (in --outdir): slaved_base.csv, slaved_mu_sweep.csv, slaved_eigenvalue.csv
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
from numpy.linalg import norm

sys.path.insert(0, os.environ.get("NHVK_SRC", str(Path(__file__).resolve().parents[1] / "src")))
from nhvk.core import adj_kernel, ip, make_grid, pt_gauge
from nhvk.kappa import (QuinticModel, chi0_at, kappa_at, move_omega, newton_robust, secant)

V0, A0, SIGMA = 2.0, 0.3, -1.0
GRIDS = ((20.0, 256), (30.0, 384), (40.0, 512))
EPS_LADDER = (1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)
OM_SWEEP = np.round(np.arange(-1.6, -4.001, -0.1), 3)


def h_profile(x):
    return (1 - 4*x**2 + x)*np.exp(-x**2/2)


def base_state(M, x, dx, om_target):
    """PT-symmetric base state: Hermitian anchor near the linear limit, continuation in
    omega at G = 0, then continuation of the gain-loss amplitude from 0 to 1."""
    om = -1.05
    seed = np.sqrt(2*(abs(om) - 1))/np.cosh(np.sqrt(abs(om))*x) + 0j
    ph = newton_robust(M, seed, om, 0.0)
    ph, om = move_omega(M, ph, om, om_target, dom=0.05, eps=0.0)
    for e in np.linspace(0, 1, 16)[1:]:
        ph = newton_robust(M, ph, om_target, e)
    if ph is None:
        raise RuntimeError("base construction failed")
    return pt_gauge(ph, dx)


class Base:
    def __init__(self, M, ph, om, dx, h):
        self.M, self.ph, self.om, self.dx, self.h = M, ph.copy(), om, dx, h
        self.chi = chi0_at(M, ph, om, dx)[0]

    def at(self, om):
        # steps smaller than 1e-12 are below the resolution of move_omega; the final
        # Newton solve puts the state exactly at the requested frequency
        while abs(om - self.om) > 1e-12:
            st = np.sign(om - self.om)*min(0.02, abs(om - self.om))
            p, o = move_omega(self.M, self.ph, self.om, self.om + st, dom=0.02)
            if p is None:
                raise RuntimeError("base continuation failed")
            self.ph, self.om = pt_gauge(p, self.dx), o
            self.chi = chi0_at(self.M, self.ph, self.om, self.dx, chi_prev=self.chi)[0]
        if om != self.om:
            p = newton_robust(self.M, self.ph, om, 1.0)
            if p is None:
                raise RuntimeError(f"Newton failed at omega = {om}")
            self.ph, self.om = pt_gauge(p, self.dx), om
        return self.ph

    def scalars(self, om):
        ph = self.at(om)
        chi, Q, s1, s2, _, Lm = chi0_at(self.M, ph, om, self.dx, chi_prev=self.chi)
        kap, Pp, _ = kappa_at(self.M, ph, om, self.dx, chi)
        Phi = np.concatenate([ph, np.conj(ph)])
        hh = np.concatenate([self.h, self.h])
        w0 = np.concatenate([1j*ph, -1j*np.conj(ph)])
        mu = ip(chi, hh*Phi, self.dx)
        brk = ip(chi, 1j*hh*w0, self.dx)
        return dict(mu=float(mu.real), immu=float(mu.imag), kappa=float(kap.real), Pp=float(Pp),
                    Q=float(Q.real), P=float(np.sum(np.abs(ph)**2)*self.dx), brk=brk,
                    s1=float(s1), s2=float(s2), L=Lm)

    def mu(self, om):
        return self.scalars(om)["mu"]


def slaved_state(x, D2, dx, V, G0, h, eps, ph_guess, om_guess, tol=1e-13, itmax=40):
    """Newton iteration for (phi, omega) with G = G0 + eps*h; the phase is fixed by
    requiring the update to be orthogonal to the U(1) orbit tangent."""
    M = QuinticModel(V, G0 + eps*h, SIGMA, x, D2, dx, 0.0)
    n = M.n
    u, v, om = ph_guess.real.copy(), ph_guess.imag.copy(), float(om_guess)
    for _ in range(itmax):
        r = M.res(u, v, om, 1.0)
        if norm(r)*np.sqrt(dx) < tol:
            break
        w = np.concatenate([-v, u])
        w /= norm(w)
        A = np.zeros((2*n + 1, 2*n + 1))
        A[:2*n, :2*n] = M.jac(u, v, om, 1.0)
        A[:2*n, 2*n] = -np.concatenate([u, v])
        A[2*n, :2*n] = w
        d = np.linalg.lstsq(A, np.concatenate([-r, [0.0]]), rcond=None)[0]
        u += d[:n]
        v += d[n:2*n]
        om += d[2*n]
    res = norm(M.res(u, v, om, 1.0))*np.sqrt(dx)
    return M, u + 1j*v, om, res


def run(outdir: Path) -> None:
    t0 = time.time()
    base_rows, eig_rows, mu_rows = [], [], []
    for (Lx, N) in GRIDS:
        x, D2, dx = make_grid(Lx, N)
        V = -V0/np.cosh(x)**2
        G0 = A0*np.tanh(x)/np.cosh(x)
        h = h_profile(x)
        M0 = QuinticModel(V, G0, SIGMA, x, D2, dx, 0.0)
        fam = Base(M0, base_state(M0, x, dx, -2.6), -2.6, dx, h)
        om_bar, mu_res = secant(fam.mu, -2.62, -2.56, tol=1e-13)
        d = 1e-3
        mup = (fam.mu(om_bar + d) - fam.mu(om_bar - d))/(2*d)
        mup2 = (fam.mu(om_bar + 2*d) - fam.mu(om_bar - 2*d))/(4*d)
        s0 = fam.scalars(om_bar)
        ph_bar = fam.at(om_bar).copy()
        slope = mup/s0["kappa"]
        gam_old = (-1j*s0["brk"]/s0["kappa"]).real      # the bracket of the withdrawn square-root claim
        base_rows.append((Lx, N, om_bar, mu_res, mup, mup2, s0["kappa"], s0["Pp"], s0["P"], s0["Q"],
                          slope, gam_old, s0["s1"], s0["s2"]))
        print(f"(Lx,N)=({Lx:g},{N}): omega_bar = {om_bar:.10f}  mu' = {mup:.8f} ({mup2:.8f} at 2x step)  "
              f"kappa = {s0['kappa']:.8f}  P' = {s0['Pp']:.6f}  mu'/kappa = {slope:.8f}  "
              f"(-i/kappa)<chi0, i h w0> = {gam_old:.6f}   [{time.time()-t0:.0f}s]")
        if (Lx, N) == GRIDS[1]:
            for o in OM_SWEEP:
                s = fam.scalars(o)
                mu_rows.append((o, s["mu"], s["kappa"], s["Pp"], s["P"]))
            fam.at(om_bar)
        for sgn in (+1, -1):
            phg, omg = ph_bar.copy(), om_bar
            for e in EPS_LADDER:
                eps = sgn*e
                M, phs, oms, res = slaved_state(x, D2, dx, V, G0, h, eps, phg, omg)
                phg, omg = phs, oms
                Lm = M.Lop(phs, oms, 1.0)
                ev = np.linalg.eigvals(Lm)
                order = np.argsort(np.abs(ev))
                lam_phase, lam1 = ev[order[0]], ev[order[1]]
                gap = ev[np.abs(ev) < 0.999*abs(oms)]
                internal = gap[np.argmax(gap.real)]
                chi, s1, s2 = adj_kernel(Lm, dx)
                w0 = np.concatenate([1j*phs, -1j*np.conj(phs)])
                ang = abs(ip(chi, w0, dx))/np.sqrt(np.sum(np.abs(w0)**2)*dx)
                pred = slope*eps
                eig_rows.append((Lx, N, eps, oms, res, abs(lam_phase), lam1.real, lam1.imag, pred,
                                 lam1.imag/pred, ang, s1, s2, internal.real, internal.imag,
                                 float(np.max(gap.imag))))
                print(f"   eps = {eps:+.0e}  omega* = {oms:.9f}  resid {res:.0e}  |lam_phase| = {abs(lam_phase):.0e}  "
                      f"lambda_1 = {lam1.real:+.1e}{lam1.imag:+.9f}i  predicted {pred:+.9f}i  ratio {lam1.imag/pred:.5f}  "
                      f"internal mode {internal.real:+.5f}{internal.imag:+.5f}i")
    for name, header, rows in (
        ("slaved_base.csv",
         ["Lx", "N", "omega_bar", "mu_at_root", "mu_prime", "mu_prime_double_step", "kappa", "P_prime",
          "P", "Q", "mu_prime_over_kappa", "old_bracket_over_kappa", "s_last", "s_prev"], base_rows),
        ("slaved_mu_sweep.csv", ["omega", "mu", "kappa", "P_prime", "P"], mu_rows),
        ("slaved_eigenvalue.csv",
         ["Lx", "N", "eps", "omega_star", "residual", "abs_lambda_phase", "Re_lambda1", "Im_lambda1",
          "Im_lambda1_predicted", "ratio", "abs_chi0_w0_normalised", "s_last", "s_prev",
          "Re_internal_mode", "Im_internal_mode", "max_Im_lambda_gap"], eig_rows)):
        with open(outdir/name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
    print(f"wrote 3 csv files to {outdir}  [{time.time()-t0:.0f}s]")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    run(out)
