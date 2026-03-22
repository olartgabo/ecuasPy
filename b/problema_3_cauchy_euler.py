"""
SEGUNDO PARCIAL 159256 — Problema 3 (20 puntos)
x^2*y'' + x*y' + 9y = sec(ln(x^3))  = sec(3*ln x)

Ecuacion de Cauchy-Euler. Sustitucion t = ln(x), x = e^t:
  x^2*y'' + x*y' = D(D-1)y + Dy = D^2 y  donde D = d/dt
  EDO transformada: y'' + 9y = sec(3t)     [derivadas respecto a t]

Ec. caracteristica: r^2 + 9 = 0 -> r = ±3i
  yh = C1*cos(3t) + C2*sin(3t)

Variacion de parametros para yp con sec(3t):
  W = |cos3t   sin3t  |  = 3*cos^2(3t) + 3*sin^2(3t) = 3
      |-3sin3t  3cos3t |

  u1' = -sin(3t)*sec(3t)/3 = -tan(3t)/3
  u2' =  cos(3t)*sec(3t)/3 = 1/3

  u1 = integral(-tan(3t)/3 dt) = ln|cos(3t)|/9
  u2 = t/3

  yp = cos(3t)*ln|cos(3t)|/9 + t*sin(3t)/3

Volver a x: t = ln(x), cos(3t)=cos(3lnx), sin(3t)=sin(3lnx)

y = C1*cos(3lnx) + C2*sin(3lnx) + (1/9)*cos(3lnx)*ln|cos(3lnx)| + (lnx/3)*sin(3lnx)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 60)
print("SOLUCION — Cauchy-Euler + Variacion de Parametros")
print("=" * 60)

# Verificar con SymPy
t_s = sp.Symbol('t')
y_s = sp.Function('y')
ode_t = sp.Eq(y_s(t_s).diff(t_s,2) + 9*y_s(t_s), sp.sec(3*t_s))
sol_t = sp.dsolve(ode_t, y_s(t_s))
print("\nSolucion en variable t (SymPy):")
sp.pprint(sol_t)

print("\nSolucion en variable x (t = ln x):")
print("y = C1*cos(3*ln x) + C2*sin(3*ln x)")
print("  + (1/9)*cos(3*ln x)*ln|cos(3*ln x)|")
print("  + (ln x / 3)*sin(3*ln x)")

# Verificacion numerica en variable x
def ode_x(x, Y):
    yv, yp = Y

def sec_eval(u):
    c = np.cos(u)
    if abs(c) < 1e-12:
        return np.nan
    return 1.0/c

def ode_x2(x, Y):
    yv, yp = Y
    forcing = sec_eval(3*np.log(x)) / x**2
    ypp = -(yp/x) - 9*yv/x**2 + forcing
    return [yp, ypp]

# Solucion analitica con C1=0, C2=0 (particular) + yh con C1=1, C2=0
def y_anal(x, C1=1.0, C2=1.0):
    t = np.log(x)
    yh = C1*np.cos(3*t) + C2*np.sin(3*t)
    ct = np.cos(3*t)
    st = np.sin(3*t)
    # Avoid log(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ln_cos = np.where(np.abs(ct) > 1e-10, np.log(np.abs(ct)), 0.0)
    yp = (1.0/9.0)*ct*ln_cos + (t/3.0)*st
    return yh + yp

x_vals = np.linspace(1.1, 3.0, 300)
y_ref  = y_anal(x_vals)

# IC desde la solucion analitica
x0  = 1.1
y0  = y_anal(x0)
yp0 = (y_anal(x0+1e-5) - y_anal(x0-1e-5))/(2e-5)
sol_n = solve_ivp(ode_x2, [1.1, 3.0], [y0, yp0], max_step=0.005, dense_output=True)
y_num = sol_n.sol(x_vals)[0]

err = np.max(np.abs(y_ref - y_num))
print(f"\nError maximo (analitico vs numerico): {err:.2e}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x_vals, y_ref, 'b-',  lw=2.5, label='Solucion analitica (C1=C2=1)')
ax.plot(x_vals, y_num, 'r--', lw=1.8, label='SciPy numerica', alpha=0.85)
ax.set_xlabel('x'); ax.set_ylabel('y(x)')
ax.set_title("Problema 3 — Cauchy-Euler: $x^2y\\'\\'+xy\\'+9y=\\sec(3\\ln x)$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p3_cauchy_euler.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p3_cauchy_euler.png")
