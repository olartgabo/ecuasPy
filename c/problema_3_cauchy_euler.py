"""
PARCIAL 161238 — Problema 3 (20 puntos)
x^2*y'' - x*y' + y = x^5 + 2*ln(x)

Cauchy-Euler. Sustitucion t=ln(x):
  x^2*y'' - x*y' = D(D-1)y - Dy = D^2*y - 2*D*y
  EDO: y'' - 2y' + y = e^(5t) + 2t    [d/dt]

Ec. caracteristica: r^2 - 2r + 1 = 0 -> (r-1)^2=0 -> r=1 doble
  yh = (C1 + C2*t)*e^t

Particular 1: e^(5t) -> yp1 = A*e^(5t)
  25A - 10A + A = 1 -> 16A=1 -> A=1/16
  yp1 = e^(5t)/16

Particular 2: 2t -> yp2 = at+b
  0 - 2a + at+b = 2t -> a=2, b-2a=0 -> b=4
  yp2 = 2t + 4

Solucion en t: y = (C1+C2*t)*e^t + e^(5t)/16 + 2t + 4
En x (t=lnx, e^t=x, e^(5t)=x^5):
  y = (C1 + C2*lnx)*x + x^5/16 + 2*lnx + 4
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 55)
print("SOLUCION — Cauchy-Euler x^2y'' - xy' + y = x^5 + 2lnx")
print("=" * 55)

x_s = sp.Symbol('x', positive=True)
y_s = sp.Function('y')
ode = sp.Eq(x_s**2*y_s(x_s).diff(x_s,2) - x_s*y_s(x_s).diff(x_s) + y_s(x_s),
            x_s**5 + 2*sp.ln(x_s))
sol = sp.dsolve(ode, y_s(x_s))
print("Solucion SymPy:")
sp.pprint(sol)

print("\nSolucion manual:")
print("y = (C1 + C2*lnx)*x + x^5/16 + 2*lnx + 4")

# Verificacion numerica
def y_anal(x, C1=1.0, C2=1.0):
    return (C1 + C2*np.log(x))*x + x**5/16 + 2*np.log(x) + 4

def ode_num(x, Y):
    yv, yp = Y
    ypp = (x*yp - yv + x**5 + 2*np.log(x)) / x**2
    return [yp, ypp]

x_vals = np.linspace(1.0, 3.0, 300)
y_ref  = y_anal(x_vals)
x0 = 1.0
y0  = y_anal(x0)
yp0 = (y_anal(x0+1e-5) - y_anal(x0-1e-5))/2e-5
sol_n = solve_ivp(ode_num, [1.0, 3.0], [y0, yp0], max_step=0.005, dense_output=True)
y_num = sol_n.sol(x_vals)[0]
print(f"\nError maximo numerico: {np.max(np.abs(y_ref-y_num)):.2e}")
print("\n>>> RESPUESTA: y = (C1 + C2*lnx)*x + x^5/16 + 2*lnx + 4")

fig, ax = plt.subplots(figsize=(8,5))
ax.plot(x_vals, y_ref, 'b-', lw=2.5, label='Analitica (C1=C2=1)')
ax.plot(x_vals, y_num, 'r--', lw=1.8, alpha=0.8, label='SciPy numerica')
ax.set_xlabel('x'); ax.set_ylabel('y(x)')
ax.set_title(r"Problema 3 — Cauchy-Euler: $x^2y''-xy'+y=x^5+2\ln x$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p3_cauchy_euler.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p3_cauchy_euler.png")
