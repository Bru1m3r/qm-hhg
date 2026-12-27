#!/usr/bin/env python3
"""
QM_HHG.py -- quantum cutoff of high harmonic generation in argon

Computation only. QM_HHG_plots.py imports this file and draws the figure.

  Part 1  constants and the laser pulse
  Part 2  cutoff laws: classical, and Lewenstein et al. (1994)
  Part 3  the model atom: 1D soft-core potential tuned to argon
  Part 4  SFA: Lewenstein's dipole integral, evaluated numerically
  Part 5  TDSE: the full numerical solution, used as the reference
  Part 6  from the dipole to the spectrum to the cutoff
  Part 7  one case and the two sweeps

Run on its own, it prints a benchmark check:  python3 QM_HHG.py

References
  [Lewenstein1994]  Phys. Rev. A 49, 2117 (1994)
  [Javanainen1988]  Phys. Rev. A 38, 3430 (1988)      soft-core atom
  [Feit1982]        J. Comput. Phys. 47, 412 (1982)   split-operator method
  [Krause1992b]     Phys. Rev. A 45, 4998 (1992)      absorbing mask
  [Burnett1992]     Phys. Rev. A 45, 3347 (1992)      dipole acceleration
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

# ===========================================================================
# PART 1 -- CONSTANTS AND LASER PULSE
# ===========================================================================

HARTREE_eV = 27.211386245988          # 1 Hartree in eV
AU_INTENSITY_Wcm2 = 3.50944758e16     # intensity of a field of 1 a.u. (W/cm^2)
IP_EV = 15.78                         # argon, same value as Lucas's OL_HHG.py
CLASSICAL = 3.1731                    # max return energy / U_p, from Lucas's scan
E0 = 2.0                              # Part 2 only: field giving U_p = 1 at omega = 1


def omega_from_nm(lam_nm: float) -> float:
    """Photon energy (a.u.) of wavelength lam_nm: omega = 2 pi c / lambda."""
    return 45.56335 / lam_nm


def E0_from_Wcm2(I_Wcm2: float) -> float:
    """Peak field (a.u.) of a linearly polarised field of peak intensity I."""
    return np.sqrt(I_Wcm2 / AU_INTENSITY_Wcm2)


def ponderomotive(E0: float, omega: float) -> float:
    """U_p = E0^2 / (4 omega^2)  (a.u.).  In practical units
    U_p[eV] = 9.337e-14 I[W/cm^2] lambda^2[um^2]."""
    return E0**2 / (4.0 * omega**2)


@dataclass
class Pulse:
    """sin^2-envelope pulse defined through its vector potential.

    A(t) = (E0/omega) f(t) sin(omega (t - T/2)),  f(t) = sin^2(pi t / T),
    E(t) = -dA/dt,  0 <= t <= T = n_cycles * 2 pi / omega.

    Defining A first guarantees that the field has no DC component
    (integral of E over the pulse is zero), which a field written directly
    as E = E0 f cos(...) does not.  At t = T/2, E = -E0 (a field crest).
    """
    I_Wcm2: float
    lam_nm: float = 800.0
    n_cycles: int = 10

    def __post_init__(self):
        self.omega = omega_from_nm(self.lam_nm)
        self.E0 = E0_from_Wcm2(self.I_Wcm2)
        self.period = 2 * np.pi / self.omega
        self.T = self.n_cycles * self.period
        self.Up = ponderomotive(self.E0, self.omega)

    def A(self, t):
        t = np.asarray(t, float)
        f = np.where((t >= 0) & (t <= self.T), np.sin(np.pi * t / self.T) ** 2, 0.0)
        return self.E0 / self.omega * f * np.sin(self.omega * (t - self.T / 2))

    def E(self, t):
        t = np.asarray(t, float)
        inside = (t >= 0) & (t <= self.T)
        s = np.pi / self.T
        f = np.sin(s * t) ** 2
        df = 2 * s * np.sin(s * t) * np.cos(s * t)
        ph = self.omega * (t - self.T / 2)
        dA = self.E0 / self.omega * (df * np.sin(ph) + f * self.omega * np.cos(ph))
        return np.where(inside, -dA, 0.0)


# ===========================================================================
# PART 2 -- CUTOFF LAWS  [Lewenstein1994], Sec. IV
# ===========================================================================
# F(I_p/U_p) from the stationarity conditions, Eqs. (27)-(28), for E = E0 cos t.
# The photon energy is made stationary in the complex return time tau, and its
# real part is the cutoff.

def photon_energy(tau, x):
    s = np.sin(tau / 2)
    al = 2 * s / tau - np.cos(tau / 2)
    theta = -np.arctan(s / al) + np.arcsin(1j * np.sqrt(2 * x) / (E0 * al * np.sqrt(1 + (s / al) ** 2)))
    v_birth = E0 * (al * np.sin(theta) + s * np.cos(theta))
    assert abs(v_birth - 1j * np.sqrt(2 * x)) < 1e-8
    v_return = v_birth - 2 * E0 * np.cos(theta) * s
    return v_return ** 2 / 2 + x


def F(x, steps=100, h=1e-4):
    """F(I_p/U_p), followed by continuation from small x."""
    tau = 4.0856 + 0j
    for xx in np.linspace(x / steps, x, steps):
        for _ in range(50):
            a, b, c = (photon_energy(tau + d, xx) for d in (h, 0, -h))
            step = -(a - c) / (2 * h) / ((a - 2 * b + c) / h ** 2)
            tau += step
            if abs(step) < 1e-9:
                break
        else:
            raise RuntimeError("saddle point did not converge")
    return (photon_energy(tau, x).real - CLASSICAL) / x


def classical(Up):
    return IP_EV + CLASSICAL * Up


def quantum(Up):
    return np.array([CLASSICAL * u + F(IP_EV / u) * IP_EV for u in np.atleast_1d(Up)])


# ===========================================================================
# PART 3 -- MODEL ATOM  [Javanainen1988]
# ===========================================================================

def softcore_V(x, a2):
    """V(x) = -1/sqrt(x^2 + a^2)   [Javanainen1988]."""
    return -1.0 / np.sqrt(x**2 + a2)


def ground_energy_fd(a2, dx=0.05, L=100.0):
    """Ground-state energy with a 2nd-order finite-difference Hamiltonian."""
    x = np.arange(-L, L + dx / 2, dx)
    diag = 1.0 / dx**2 + softcore_V(x, a2)
    off = -0.5 / dx**2 * np.ones(x.size - 1)
    w = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0), eigvals_only=True)
    return w[0]


def tune_softcore(Ip_au):
    """Find a^2 so that the ground-state energy equals -I_p."""
    return brentq(lambda a2: ground_energy_fd(a2) + Ip_au, 0.3, 5.0, xtol=1e-8)


@dataclass
class Grid:
    dx: float = 0.2
    L: float = 300.0            # half-width of the box (a.u.)
    absorb_frac: float = 0.2    # fraction of each side covered by the mask

    def __post_init__(self):
        n = int(round(2 * self.L / self.dx))
        n += n % 2
        self.n = n
        self.x = (np.arange(n) - n // 2) * self.dx
        self.k = 2 * np.pi * np.fft.fftfreq(n, d=self.dx)
        # cos^(1/8) mask [Krause1992b]: 1 in the interior, -> 0 at the edges
        x_abs = self.L * (1 - self.absorb_frac)
        r = np.clip((np.abs(self.x) - x_abs) / (self.L - x_abs), 0, 1)
        self.mask = np.cos(0.5 * np.pi * r) ** 0.125


def ground_state(grid: Grid, a2: float, dt=0.05, n_steps=20000, tol=1e-13):
    """Ground state by imaginary-time split-operator propagation ON THE
    PROPAGATION GRID, so the TDSE starts from an exact eigenstate of its own
    discretised Hamiltonian.  Returns (psi, energy)."""
    V = softcore_V(grid.x, a2)
    eV = np.exp(-0.5 * V * dt)
    eT = np.exp(-0.5 * grid.k**2 * dt)
    psi = np.exp(-np.abs(grid.x)).astype(complex)
    psi /= np.sqrt(np.sum(abs(psi) ** 2) * grid.dx)
    E_old = 0.0
    for i in range(n_steps):
        psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
        psi /= np.sqrt(np.sum(abs(psi) ** 2) * grid.dx)
        if i % 100 == 0:
            Tpsi = np.fft.ifft(0.5 * grid.k**2 * np.fft.fft(psi))
            E = np.real(np.sum(np.conj(psi) * (Tpsi + V * psi)) * grid.dx)
            if abs(E - E_old) < tol:
                break
            E_old = E
    return psi, E


# ===========================================================================
# PART 4 -- STRONG-FIELD APPROXIMATION  [Lewenstein1994]
# ===========================================================================

def dipole_matrix_element(psi0, grid: Grid):
    """d(v) = <v| x |psi0> with plane waves <x|v> = exp(i v x)/sqrt(2 pi),
    computed numerically from the SAME 1D ground state used by the TDSE.
    Returns a function v -> d(v) (complex, by interpolation)."""
    n = grid.n
    # continuous Fourier transform: (1/sqrt(2pi)) int x psi0(x) e^{-ivx} dx
    f = grid.x * psi0
    ft = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(f))) * grid.dx / np.sqrt(2 * np.pi)
    v = np.fft.fftshift(grid.k)
    re = lambda q: np.interp(q, v, ft.real, left=0, right=0)
    im = lambda q: np.interp(q, v, ft.imag, left=0, right=0)
    return lambda q: re(q) + 1j * im(q)


def sfa_dipole(pulse: Pulse, Ip, dmat, dt=0.1, tau_max_cycles=1.0,
               dim=1, eps=1e-3, ramp_frac=0.1):
    """Lewenstein dipole with the momentum integral done by saddle point.

    Convention: kinetic momentum v(t) = p + A(t), E = -dA/dt (charge -1).
        p_s(t,tau)  = -(1/tau) int_{t-tau}^{t} A dt'          (stationary p)
        S(t,tau)    = I_p tau + 1/2 [ int A^2 - (int A)^2 / tau ]
        x(t) = i int_0^{tau_max} dtau  (pi / (eps + i tau/2))^{dim/2}
                 * conj(d(p_s + A(t)))  E(t-tau) d(p_s + A(t-tau))
                 * exp(-i S) + c.c.
    The prefactor (pi/(eps + i tau/2))^{dim/2} is the Gaussian momentum
    integral (wave-packet spreading).  [Lewenstein1994] has dim = 3; here
    dim = 1 by default for consistency with the 1D TDSE: the 3D factor
    decays as tau^-3/2, the 1D one as tau^-1/2, which changes the weight of
    long and multiply-returning trajectories but not the cutoff position.
    Ground-state depletion is NOT included (pure SFA).
    tau is cut smoothly to zero over the last ramp_frac of the window.
    Returns time grid and dipole x(t).
    """
    t = np.arange(0, pulse.T + dt / 2, dt)
    A = pulse.A(t); E = pulse.E(t)
    # cumulative integrals of A and A^2 (trapezoid)
    CA = np.concatenate([[0], np.cumsum(0.5 * (A[1:] + A[:-1]) * dt)])
    CA2 = np.concatenate([[0], np.cumsum(0.5 * (A[1:] ** 2 + A[:-1] ** 2) * dt)])
    n_tau = int(round(tau_max_cycles * pulse.period / dt))
    n_ramp = max(1, int(ramp_frac * n_tau))
    win = np.ones(n_tau + 1)
    win[-n_ramp:] = np.cos(0.5 * np.pi * np.linspace(0, 1, n_ramp)) ** 2
    d_rec = None
    x = np.zeros(t.size, complex)
    for j in range(1, n_tau + 1):
        tau = j * dt
        i = np.arange(j, t.size)                 # t_i - tau >= 0
        intA = CA[i] - CA[i - j]
        intA2 = CA2[i] - CA2[i - j]
        ps = -intA / tau
        S = Ip * tau + 0.5 * (intA2 - intA**2 / tau)
        pref = (np.pi / (eps + 0.5j * tau)) ** (dim / 2)
        integrand = (pref * np.conj(dmat(ps + A[i])) * E[i - j]
                     * dmat(ps + A[i - j]) * np.exp(-1j * S))
        wj = 0.5 if j == n_tau else 1.0           # trapezoid end weight
        x[i] += wj * win[j] * integrand * dt
    x = 1j * x
    return t, 2 * x.real                          # + c.c.


# ===========================================================================
# PART 5 -- TIME-DEPENDENT SCHROEDINGER EQUATION  [Feit1982]
# ===========================================================================

def tdse(pulse: Pulse, grid: Grid, a2, psi0, dt=0.05):
    """Propagate H = p^2/2 + V(x) + x E(t) with Strang splitting
        psi <- e^{-iV(t+dt/2) dt/2} F^-1 e^{-ik^2 dt/2} F e^{-iV(t+dt/2) dt/2} psi
    (field evaluated at mid-step), then multiply by the absorbing mask.
    The dipole acceleration follows from Ehrenfest's theorem
        a(t) = < -dV/dx > - E(t)                    [Burnett1992]
    Returns t, a(t), norm(t), ground-state population(t).
    """
    V0 = softcore_V(grid.x, a2)
    dVdx = grid.x / (grid.x**2 + a2) ** 1.5
    eT = np.exp(-0.5j * grid.k**2 * dt)
    n_steps = int(np.ceil(pulse.T / dt))
    t = np.arange(n_steps + 1) * dt
    acc = np.zeros(n_steps + 1); norm = np.zeros(n_steps + 1); pop = np.zeros(n_steps + 1)
    psi = psi0.astype(complex).copy()
    psi0c = np.conj(psi0)

    def observe(k, psi):
        rho = np.abs(psi) ** 2
        acc[k] = -np.sum(rho * dVdx) * grid.dx - pulse.E(t[k])
        norm[k] = np.sum(rho) * grid.dx
        pop[k] = abs(np.sum(psi0c * psi) * grid.dx) ** 2

    observe(0, psi)
    for k in range(n_steps):
        Emid = pulse.E(t[k] + 0.5 * dt)
        eV = np.exp(-0.5j * dt * (V0 + grid.x * Emid))
        psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
        psi *= grid.mask
        observe(k + 1, psi)
    return t, acc, norm, pop


# ===========================================================================
# PART 6 -- SPECTRUM AND CUTOFF
# ===========================================================================

def spectrum(t, signal, kind, pad=4):
    """Power spectrum in acceleration form, |a(w)|^2.
    kind = 'dipole' (SFA x(t): a(w) = -w^2 x(w)) or 'acceleration' (TDSE).
    A Hann window over the pulse is applied to both, identically."""
    dt = t[1] - t[0]
    w = np.hanning(t.size)
    n = pad * t.size
    F = np.fft.rfft(signal * w, n=n) * dt
    om = 2 * np.pi * np.fft.rfftfreq(n, d=dt)
    if kind == "dipole":
        F = -(om**2) * F
    return om, np.abs(F) ** 2


def harmonic_yields(om, S, omega0, q_max):
    """Integrate S over [q-1, q+1] omega0 around each odd harmonic q.
    Returns q (odd), photon energy (a.u.), yield."""
    qs = np.arange(1, q_max + 1, 2)
    Y = np.array([np.trapezoid(S[(om >= (q - 1) * omega0) & (om < (q + 1) * omega0)],
                               om[(om >= (q - 1) * omega0) & (om < (q + 1) * omega0)])
                  for q in qs])
    return qs, qs * omega0, Y


def cutoff_threshold(E_q, Y, Ip, Up, decades=2.0):
    """Cutoff criterion used for EVERY model and intensity:
    the photon energy at which the harmonic yield (integrated over each
    odd harmonic) last falls to 10^-decades of the median plateau level.
    The plateau is taken as the harmonics between I_p + 0.5 U_p and
    I_p + 2 U_p, which lie inside the plateau for every model here.
    log10(yield) is interpolated linearly between harmonics.
    decades = 1 is the main criterion; decades = 2 shows how much the
    number depends on the choice.  (A single-atom spectrum has no sharp
    edge, so any cutoff number is criterion-dependent; what must be
    identical is the criterion, not its value.)"""
    plat = (E_q > Ip + 0.5 * Up) & (E_q < Ip + 2.0 * Up)
    level = np.log10(np.median(Y[plat])) - decades
    ly = np.log10(np.maximum(Y, 1e-300))
    above = np.where((ly >= level) & (E_q > Ip))[0]
    k = above[-1]
    if k + 1 >= E_q.size:
        return E_q[k]
    return E_q[k] + (level - ly[k]) * (E_q[k + 1] - E_q[k]) / (ly[k + 1] - ly[k])


# ===========================================================================
# PART 7 -- ONE CASE AND THE TWO SWEEPS
# ===========================================================================
INTENSITIES = np.array([1.0, 1.25, 1.5, 1.75, 2.0]) * 1e14            # at 800 nm
WAVELENGTHS_NM = [800, 1000, 1200, 1400, 1600, 1800, 2000]            # at 2e14
BOX = {800: 300, 1000: 400, 1200: 500, 1400: 700, 1600: 800, 1800: 1000, 2000: 1100}


def run_case(I, lam_nm, a2, Ip, dt_tdse=0.05, dt_sfa=0.1):
    """SFA and TDSE cutoffs (eV) for one intensity and wavelength."""
    grid = Grid(L=float(BOX[lam_nm]))
    psi0, _ = ground_state(grid, a2)
    p = Pulse(I, float(lam_nm), 10)
    ts, xs = sfa_dipole(p, Ip, dipole_matrix_element(psi0, grid), dt=dt_sfa)
    tt, at, _, pop = tdse(p, grid, a2, psi0, dt=dt_tdse)
    q_max = int((Ip + 8 * p.Up) / p.omega)
    r = dict(I=float(I), lam_nm=float(lam_nm), Up_eV=p.Up * HARTREE_eV,
             gamma=float(np.sqrt(Ip / (2 * p.Up))), pop_end=float(pop[-1]), cut={})
    for name, t, s, kind in (("SFA", ts, xs, "dipole"), ("TDSE", tt, at, "acceleration")):
        q, Eq, Y = harmonic_yields(*spectrum(t, s, kind), p.omega, q_max)
        r["cut"][name] = [float(cutoff_threshold(Eq, Y, Ip, p.Up, decades=d) * HARTREE_eV)
                          for d in (1.0, 2.0)]
    return r


def sweeps():
    """The 11 cases of the report: intensity at 800 nm, wavelength at 2e14 W/cm^2."""
    Ip = IP_EV / HARTREE_eV
    a2 = tune_softcore(Ip)
    rI = [run_case(I, 800, a2, Ip) for I in INTENSITIES]
    rL = [rI[-1]]
    for lam in WAVELENGTHS_NM[1:]:
        rL.append(run_case(2e14, lam, a2, Ip))
        print(f"  {lam} nm done", flush=True)
    return rI, rL


def benchmark():
    """Print each computed value next to the value it should match."""
    Ip = IP_EV / HARTREE_eV
    a2 = tune_softcore(Ip)
    _, E0_grid = ground_state(Grid(), a2)
    r = run_case(2e14, 800, a2, Ip)
    h = run_case(2e14, 800, a2, Ip, dt_tdse=0.025, dt_sfa=0.05)
    U = r["Up_eV"]
    rows = [
        ("Cutoff law", "", ""),
        ("  F for I_p << U_p (x = 0.05)", f"{F(0.05):.3f}", "1.32 (paper, Eq. 47)"),
        ("  Cutoff order, I_p = 30, U_p = 20", f"{CLASSICAL * 20 + F(1.5) * 30:.1f}", "101 (paper, Fig. 6)"),
        ("  Cutoff order, I_p = 30, U_p = 10", f"{CLASSICAL * 10 + F(3.0) * 30:.1f}", "69 (paper, Fig. 6)"),
        ("Argon, 800 nm, 2e14 W/cm^2", "", ""),
        ("  U_p (eV)", f"{U:.2f}", "11.95 (OL_HHG.py)"),
        ("  Classical cutoff (eV)", f"{classical(U):.1f}", "53.7 (OL_HHG.py)"),
        ("  Lewenstein cutoff (eV)", f"{quantum(U)[0]:.1f}", "-"),
        ("  Ionisation energy on the grid (eV)", f"{-E0_grid * HARTREE_eV:.3f}", f"{IP_EV:.3f}"),
        ("Time steps: used, then halved", "", ""),
    ]
    for m in ("SFA", "TDSE"):
        for k, tag in enumerate(("1e-1", "1e-2")):
            rows.append((f"  {m} cutoff, {tag} (eV)", f"{r['cut'][m][k]:.1f}", f"{h['cut'][m][k]:.1f}"))
    rows.append(("  Ground-state population left", f"{r['pop_end']:.3f}", f"{h['pop_end']:.3f}"))
    print(f"{'Quantity':<40}{'Code':>10}   Should match")
    for q, c, ref in rows:
        print(f"{q:<40}{c:>10}   {ref}")


if __name__ == "__main__":
    benchmark()
