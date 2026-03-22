"""
SEGUNDO PARCIAL 159256 — Problema 4 (20 puntos)
Sistema:
  x'' = 4y + e^t
  y'' = 4x - e^t
  x(0)=1, x'(0)=0, y(0)=2, y'(0)=0

Suma y resta: sea u=x+y, v=x-y
  u'' = 4u,  u'' - 4u = 0  -> r^2-4=0 -> r=±2
  u = A*cosh(2t) + B*sinh(2t)

  v'' = -4v + 2e^t, v''-(-4v) -- wait:
  v'' = x''-y'' = (4y+e^t)-(4x-e^t) = -4(x-y)+2e^t = -4v+2e^t
  r^2+4=0 -> r=±2i (homogenea)
  yp: try v_p = C*e^t -> C - 4C = 2 -> -3C=2 -> C=-2/3
  v = D*cos(2t) + E*sin(2t) - 2/3*e^t

x = (u+v)/2, y = (u-v)/2

CI para u and v:
  u(0) = x(0)+y(0) = 3,  u'(0) = x'(0)+y'(0) = 0
  v(0) = x(0)-y(0) = -1, v'(0) = x'(0)-y'(0) = 0

u(0): A = 3, u'(0): 2B = 0 -> B = 0
  u = 3*cosh(2t)

v(0): D - 2/3 = -1 -> D = -1/3
v'(0): 2E - 2/3 = 0 -> E = 1/3
  v = -(1/3)*cos(2t) + (1/3)*sin(2t) - (2/3)*e^t

x = (u+v)/2 = (3cosh2t - (1/3)cos2t + (1/3)sin2t - (2/3)e^t) / 2
y = (u-v)/2 = (3cosh2t + (1/3)cos2t - (1/3)sin2t + (2/3)e^t) / 2
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 60)
print("SOLUCION — Sistema de EDOs (suma/resta de ecuaciones)")
print("=" * 60)

# Verificar con SymPy
t_s = sp.Symbol('t')
xs  = sp.Function('x')
ys  = sp.Function('y')
sys_odes = [
    sp.Eq(xs(t_s).diff(t_s,2), 4*ys(t_s) + sp.exp(t_s)),
    sp.Eq(ys(t_s).diff(t_s,2), 4*xs(t_s) - sp.exp(t_s))
]
ics = {xs(0): 1, xs(t_s).diff(t_s).subs(t_s,0): 0,
       ys(0): 2, ys(t_s).diff(t_s).subs(t_s,0): 0}
sol = sp.dsolve(sys_odes, [xs(t_s), ys(t_s)], ics=ics)
print("Solucion SymPy:")
for s in sol:
    sp.pprint(s)

# Solucion analitica manual
def x_anal(t):
    u = 3*np.cosh(2*t)
    v = -(1/3)*np.cos(2*t) + (1/3)*np.sin(2*t) - (2/3)*np.exp(t)
    return (u + v)/2

def y_anal(t):
    u = 3*np.cosh(2*t)
    v = -(1/3)*np.cos(2*t) + (1/3)*np.sin(2*t) - (2/3)*np.exp(t)
    return (u - v)/2

print(f"\nVerificacion CI:")
print(f"  x(0) = {x_anal(0):.4f}  (esperado: 1)")
print(f"  y(0) = {y_anal(0):.4f}  (esperado: 2)")

# Verificacion numerica
def ode_sys(t, S):
    x_v, xp, y_v, yp = S
    xpp = 4*y_v + np.exp(t)
    ypp = 4*x_v - np.exp(t)
    return [xp, xpp, yp, ypp]

sol_n = solve_ivp(ode_sys, [0, 1.0], [1, 0, 2, 0], max_step=0.01, dense_output=True)
t_vals = np.linspace(0, 1.0, 200)
x_num = sol_n.sol(t_vals)[0]
y_num = sol_n.sol(t_vals)[2]
x_ref = x_anal(t_vals)
y_ref = y_anal(t_vals)
print(f"  Error max x: {np.max(np.abs(x_num-x_ref)):.2e}")
print(f"  Error max y: {np.max(np.abs(y_num-y_ref)):.2e}")

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(t_vals, x_ref, 'b-',  lw=2.5, label='x(t) analitica')
ax.plot(t_vals, y_ref, 'r-',  lw=2.5, label='y(t) analitica')
ax.plot(t_vals, x_num, 'b--', lw=1.5, alpha=0.7, label='x(t) numerica')
ax.plot(t_vals, y_num, 'r--', lw=1.5, alpha=0.7, label='y(t) numerica')
ax.plot(0, 1, 'bo', ms=8); ax.plot(0, 2, 'ro', ms=8)
ax.set_xlabel('t'); ax.set_ylabel('valor')
ax.set_title("Problema 4 — Sistema: $x\'\'=4y+e^t$,  $y\'\'=4x-e^t$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p4_sistema.png", dpi=150, bbox_inches='tight')
print("\nGrafica guardada en figures/p4_sistema.png")
