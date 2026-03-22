# ecuasPy

A collection of solved Ordinary Differential Equations (ODEs) problems, combining symbolic computation with numerical verification and visualization.

Problems are organized by exam set (three partials), each covering different ODE techniques applied to real-world physics and engineering scenarios.

## Topics Covered

| Category | Methods |
|---|---|
| First-order ODEs | Separable, exact, integrating factor, logistic growth |
| Second-order ODEs | Characteristic equation, undetermined coefficients, variation of parameters |
| Systems of ODEs | Elimination method, eigenvalue approach |
| Cauchy-Euler equations | Substitution, repeated roots, mixed forcing |
| Special methods | Power series, Laplace transforms |
| Applications | Tank mixing, population dynamics, mass-spring systems, projectile motion, Newton's cooling |

## Project Structure

```
ecuasPy/
├── a/          # First exam — 6 problems (159256)
├── b/          # Second exam — 5 problems (159256)
├── c/          # Third exam — 6 problems (161238)
└── figures/    # Auto-generated plots
```

### Section A — First Exam

| File | Points | Problem |
|---|---|---|
| `problema_1_tanque.py` | 20 | Two-phase tank mixing with variable volume |
| `problema_2_exacta.py` | 15 | Non-exact ODE solved with integrating factor μ(y) = y³ |
| `problema_3a_logistica.py` | 15 | Logistic population growth and maximum sustainable harvest |
| `problema_3b_cono.py` | 15 | Conical tank drainage via Torricelli's law |
| `problema_3c_bala.py` | 15 | Projectile motion with linear air resistance |
| `problema_4_enfriamiento.py` | 15 | Newton's cooling with two different surface areas |

### Section B — Second Exam

| File | Points | Problem |
|---|---|---|
| `problema_1_nolineal.py` | 10 | Non-linear ODE solved via order reduction |
| `problema_2_coef_ind.py` | 15 | Method of undetermined coefficients (resonance case) |
| `problema_3_cauchy_euler.py` | 20 | Cauchy-Euler + variation of parameters with sec forcing |
| `problema_4_sistema.py` | 20 | 2nd-order ODE system decoupled by addition/subtraction |
| `problema_5_resorte.py` | 15 | Critically damped mass-spring system |

### Section C — Third Exam

| File | Points | Problem |
|---|---|---|
| `problema_1_tanque.py` | 20 | Inverse tank problem — find initial condition from final state |
| `problema_2_logistica.py` | 20 | Logistic model with carrying capacity K = 100,000 |
| `problema_3_cauchy_euler.py` | 20 | Cauchy-Euler with polynomial + logarithmic forcing |
| `problema_4_sistema.py` | 20 | Mixed first/second-order system via elimination |
| `problema_5_series.py` | 20 | Power series solution for variable-coefficient ODE |
| `problema_6_laplace.py` | 20 | Laplace transform with piecewise (Heaviside) forcing |

## Tech Stack

- **[SymPy](https://www.sympy.org/)** — symbolic ODE solving (`dsolve`, `pprint`)
- **[SciPy](https://scipy.org/)** — numerical verification (`solve_ivp`)
- **[Matplotlib](https://matplotlib.org/)** — solution plots and direction fields
- **[NumPy](https://numpy.org/)** — array operations

Each script follows the same pattern: derive the exact symbolic solution, verify it numerically, and generate a comparative plot saved to `figures/`.

## Setup

```bash
git clone https://github.com/your-username/ecuasPy.git
cd ecuasPy
pip install numpy scipy sympy matplotlib
```

Then run any problem directly:

```bash
python a/problema_1_tanque.py
```

Plots are saved to the `figures/` directory.

## Requirements

- Python 3.8+
- numpy
- scipy
- sympy
- matplotlib
