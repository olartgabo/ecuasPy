"""
SEGUNDO PARCIAL 159256 — Problema 2 (15 puntos)
y'' - 3y' - 10y = (-14x + 26)*e^(5x)   — Coeficientes Indeterminados

Ecuacion caracteristica: r^2 - 3r - 10 = 0 -> (r-5)(r+2) = 0
  r1 = 5, r2 = -2
  yh = C1*e^(5x) + C2*e^(-2x)

g(x) = (-14x+26)*e^(5x): como r=5 es raiz simple, multiplicar por x
  yp = x*(Ax + B)*e^(5x) = (Ax^2 + Bx)*e^(5x)

Derivadas:
  yp'  = (2Ax + B)*e^(5x) + 5*(Ax^2+Bx)*e^(5x) = [5Ax^2 + (2A+5B)x + B]*e^5x
  yp'' = [25Ax^2 + (20A+25B)x + (2A+10B)]*e^5x  (simplificado)

Sustituir en EDO (dividiendo por e^5x):
  yp'' - 3yp' - 10yp coeff de e^5x:
  [25A-15A-10A]x^2 + [(20A+25B)-(6A+15B)-10B]x + [(2A+10B)-3B] = -14x+26
  0*x^2 + [14A]x + [2A+7B] = -14x+26
  14A = -14 -> A = -1
  2(-1) + 7B = 26 -> 7B = 28 -> B = 4

  yp = (-x^2 + 4x)*e^(5x)

Solucion general: y = C1*e^(5x) + C2*e^(-2x) + (-x^2+4x)*e^(5x)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 55)
print("SOLUCION SIMBOLICA (SymPy)")
print("=" * 55)

x = sp.Symbol('x')
y = sp.Function('y')

ode = sp.Eq(y(x).diff(x,2) - 3*y(x).diff(x) - 10*y(x), (-14*x+26)*sp.exp(5*x))
sol = sp.dsolve(ode, y(x))
print("Solucion general:")
sp.pprint(sol)

print("\nManual (verificado):")
print("y = C1*e^(5x) + C2*e^(-2x) + (-x^2 + 4x)*e^(5x)")
print("  = [C1 - x^2 + 4x]*e^(5x) + C2*e^(-2x)")

# Verificacion numerica (sin CI especificas, tomar C1=1,C2=1)
def ode_num(x, Y):
    y_v, yp = Y
    ypp = 3*yp + 10*y_v + (-14*x+26)*np.exp(5*x)
    return [yp, ypp]

# Comparar: sol analitica con C1=1, C2=1
def y_anal(x):
    return (1 - x**2 + 4*x)*np.exp(5*x) + np.exp(-2*x)
def yp_anal(x):
    return ((- 2*x + 4) + 5*(1-x**2+4*x))*np.exp(5*x) - 2*np.exp(-2*x)

x0 = 0.0
y_ic  = [y_anal(x0), yp_anal(x0)]
sol_n = solve_ivp(ode_num, [0, 0.5], y_ic, max_step=0.001, dense_output=True)
x_vals = np.linspace(0, 0.5, 200)
y_ref  = y_anal(x_vals)
y_num  = sol_n.sol(x_vals)[0]
print(f"\nError maximo numerico vs analitico: {np.max(np.abs(y_ref-y_num)):.2e}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x_vals, y_ref, 'b-',  lw=2.5, label=r'Analitica: $y=(C_1-x^2+4x)e^{5x}+C_2e^{-2x}$')
ax.plot(x_vals, y_num, 'r--', lw=1.8, label='SciPy (numerica)', alpha=0.85)
ax.set_xlabel('x'); ax.set_ylabel('y(x)')
ax.set_title("Problema 2 — Coeficientes Indeterminados\n"
             r"$y''-3y'-10y=(-14x+26)e^{5x}$")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p2_coef_ind.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p2_coef_ind.png")
print("\n>>> RESPUESTA: y = (C1 - x^2 + 4x)*e^(5x) + C2*e^(-2x)")
