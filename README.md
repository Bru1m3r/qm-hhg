# Quantum cutoff of HHG

Code for the quantum simulation in "High Harmonic Generation and Attosecond Pulses", a group report for Optics and Lasers at Instituto Superior Técnico (IST), 2026/27. It calculates how the harmonic cutoff of argon changes when the electron is treated quantum mechanically, and continues the classical simulation of [ol-hhg](https://github.com/EgoAlt/ol-hhg). The model and the cutoff law come from Lewenstein *et al.*, "Theory of high-harmonic generation by low-frequency laser fields", Phys. Rev. A 49, 2117 (1994).

## Files

| File | What it does |
|---|---|
| `QM_HHG.py` | The computation: laser pulse, cutoff laws, model atom, strong-field approximation (SFA), time-dependent Schrödinger equation (TDSE), and the intensity and wavelength sweeps. Run on its own, it prints a benchmark check. |
| `QM_HHG_plots.py` | Imports `QM_HHG.py`, runs the 11 cases, writes the table and draws the figure into `QM_HHG_figures/`. |
| `QM_HHG_figures/` | The figure as PDF (vector, for the report) and PNG (for slides), and every number behind it in `cutoffs.txt` and `cutoffs.json`. |

## Requirements

Python 3 with NumPy (2.0 or later), SciPy and Matplotlib. Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.

## How to run

Keep the two `.py` files in the same folder, because the plotting script imports the other one. Then run them from that folder:

```bash
python3 QM_HHG.py
python3 QM_HHG_plots.py
```

The first prints each computed value next to the value it should match, in under a minute. The second repeats all the simulations, which takes a few minutes, and redraws the figure. To redraw the figure from the saved results in seconds, use `python3 QM_HHG_plots.py --reuse`.

## The model

The code uses atomic units. The electron has charge -1, so its velocity in the field is v = p + A(t), with E = -dA/dt. This is the sign convention of the report, m z'' = -e E(t).

1. **Cutoff law.** In Lewenstein's theory the emission is dominated by trajectories that obey three conditions: the electron returns to its point of release, its kinetic energy at the release is -Ip, and the photon carries the return energy plus Ip. The code solves them for complex times, makes the photon energy stationary and takes its real part. The result is written as 3.17 Up + F(Ip/Up) Ip.
2. **Model atom.** One electron in one dimension, in the soft-core potential V(x) = -1/sqrt(x² + a²). The value a² = 1.41012 gives argon's ionisation energy, Ip = 15.78 eV, the same value as in `OL_HHG.py`.
3. **SFA.** Lewenstein's dipole integral, evaluated in time with the momentum at its stationary value and return times of up to one laser period. The loss of ground-state population is not included.
4. **TDSE.** The full equation, solved with the split-operator method on a grid of step 0.2 a.u., with a time step of 0.05 a.u. and an absorbing boundary.
5. **Cutoff of a spectrum.** A computed spectrum has no sharp edge. The cutoff is the photon energy at which the harmonic yield last falls to 10^-1 of the median plateau level. The value for 10^-2 is also given, to show how much the result depends on this choice.

The pulse has ten cycles and a sin² envelope, applied to the vector potential.

## What the benchmark check tests

| Quantity | Code | Should match |
|---|---|---|
| F at Ip/Up = 0.05 | 1.323 | 1.32 in the limit Ip << Up (paper, Eq. 47) |
| Cutoff order for Ip = 30, Up = 20 photon energies | 101.9 | 101 (paper, Fig. 6) |
| Cutoff order for Ip = 30, Up = 10 photon energies | 69.3 | 69 (paper, Fig. 6) |
| Up at 800 nm, 2 × 10^14 W/cm^2 | 11.95 eV | 11.95 eV (`OL_HHG.py`) |
| Classical cutoff, same case | 53.7 eV | 53.7 eV (`OL_HHG.py`) |
| Ionisation energy on the grid | 15.780 eV | 15.78 eV |
| SFA cutoff with half the time step | 60.6 eV | 60.6 eV |
| TDSE cutoff with half the time step | 59.6 eV | 59.6 eV |

The paper's orders are odd integers, so agreement to within one order is expected.

## Results

Cutoffs in eV. The ranges go from the 10^-1 to the 10^-2 criterion. All 11 cases are in `QM_HHG_figures/cutoffs.txt`.

| Intensity (W/cm^2), wavelength | Classical | Lewenstein | SFA | TDSE |
|---|---|---|---|---|
| 1 × 10^14, 800 nm | 34.7 | 38.8 | 41.8 to 44.5 | 41.4 to 44.3 |
| 2 × 10^14, 800 nm (case of the report) | 53.7 | 58.2 | 60.6 to 64.1 | 59.6 to 63.6 |
| 2 × 10^14, 1400 nm | 131.9 | 136.8 | 136.5 to 140.7 | 133.5 to 139.2 |
| 2 × 10^14, 2000 nm | 252.8 | 257.8 | 254.2 to 259.3 | 243.8 to 257.8 |

## The figure

`fig1_quantum_cutoff`: (a) cutoff photon energy against intensity at 800 nm, and (b) its difference from the classical law against wavelength at 2 × 10^14 W/cm^2. The solid line is the classical law, the dashed line Lewenstein's, the triangles the SFA and the diamonds the TDSE. Filled and open symbols are the 10^-1 and 10^-2 criteria. The open squares mark the case of the report, and the Keldysh parameter γ = sqrt(Ip / 2Up) is above 1 in the shaded region. The report prints this figure.

![Quantum cutoff](QM_HHG_figures/fig1_quantum_cutoff.png)

## Limits

- One atom in one dimension: the code locates the cutoff and does not predict the strength of the harmonics.
- The theory is not expected to apply where γ > 1, below about 1.3 × 10^14 W/cm^2 at 800 nm.
- At 2 × 10^14 W/cm^2 and 800 nm only 58% of the ground-state population is left after the pulse, so the sweep stops there.
- At 1.8 and 2 µm the end of the TDSE plateau is gradual and the two criteria differ by 13 to 14 eV.

## Using the functions in your own script

```python
from QM_HHG import HARTREE_eV, IP_EV, classical, quantum, run_case, tune_softcore

Up = 11.95                                        # eV
print(classical(Up), quantum(Up)[0])              # the two cutoff laws, in eV

Ip = IP_EV / HARTREE_eV
case = run_case(1.5e14, 800, tune_softcore(Ip), Ip)   # W/cm^2, nm
print(case["cut"]["TDSE"])                        # cutoffs in eV, 10^-1 and 10^-2
```

`run_case` accepts the wavelengths listed in `BOX`. For another one, add the half-width of the grid it needs.

## AI use

Claude (Anthropic) wrote the computation code and the plotting code at Rodrigo Silva's request. Rodrigo retyped the computation code.
