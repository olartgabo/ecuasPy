"""
PARCIAL 161238 — Problema 4 (20 puntos)
Sistema:
  x' - 4x + y'' = 2e^(4t)
  x' + x  + y'  = 0
  x(0)=1, y(0)=0, y'(0)=0

Estrategia: eliminacion. De la ec. 2:
  x' = -x - y'  -> sustituir en ec. 1:
  (-x - y') - 4x + y'' = 2e^(4t)
  y'' - y' - 5x = 2e^(4t)  ... (*)

Derivar ec. 2:
  x'' + x' + y'' = 0  -> y'' = -x'' - x'

Sustituir en (*):
  -x'' - x' - y' - 5x = 2e^(4t)
  Pero y' = -x' - x (de ec.2), entonces:
  -x'' - x' - (-x'-x) - 5x = 2e^(4t)
  -x'' - x' + x' + x - 5x = 2e^(4t)
  -x'' - 4x = 2e^(4t)
  x'' + 4x = -2e^(4t)

Ec. caracteristica: r^2+4=0 -> r=±2i
  xh = A*cos(2t) + B*sin(2t)
  xp: try C*e^(4t) -> 16C+4C=−2 -> 20C=−2 -> C=−1/10
  x = A*cos2t + B*sin2t - e^(4t)/10

CI x(0)=1: A - 1/10 = 1 -> A = 11/10
De ec.2: x'(0) = -x(0) - y'(0) = -1 - 0 = -1
  x'(0) = 2B - 4/10 = -1 -> 2B = -1+2/5 = -3/5 -> B = -3/10

x(t) = (11/10)*cos2t - (3/10)*sin2t - e^(4t)/10

y de ec.2: y' = -x' - x
  x' = -2*(11/10)*sin2t - 2*(3/10)*cos2t*(-1) ... recompute:
  x'= -(11/10)*2*sin2t - (3/10)*2*cos2t - 4e^(4t)/10
     = -(11/5)*sin2t - (3/5)*cos2t - 2e^(4t)/5
  y' = -x' - x = (11/5)sin2t + (3/5)cos2t + 2e^(4t)/5
                 - (11/10)cos2t + (3/10)sin2t + e^(4t)/10
     = [(3/5)-(11/10)]cos2t + [(11/5)+(3/10)]sin2t + [2/5+1/10]e^(4t)
     = [-1/2]cos2t + [5/2]sin2t + (1/2)e^(4t)

Integrar: y = -(1/4)sin2t - (5/4)cos2t + e^(4t)/8 + D
CI y(0)=0: -5/4 + 1/8 + D = 0 -> D = 5/4 - 1/8 = 9/8
  y = -(1/4)sin2t - (5/4)cos2t + e^(4t)/8 + 9/8
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 60)
print("SOLUCION — Sistema mixto con eliminacion")
print("=" * 60)

t_s = sp.Symbol('t')
xs, ys = sp.Function('x'), sp.Function('y')

system = [
    sp.Eq(xs(t_s).diff(t_s) - 4*xs(t_s) + ys(t_s).diff(t_s,2), 2*sp.exp(4*t_s)),
    sp.Eq(xs(t_s).diff(t_s) + xs(t_s) + ys(t_s).diff(t_s), 0)
]
ics = {xs(0):1, ys(0):0, ys(t_s).diff(t_s).subs(t_s,0):0}
sol = sp.dsolve(system, [xs(t_s), ys(t_s)], ics=ics)
print("Solucion SymPy:")
for s in sol: sp.pprint(s)

# Solucion analitica manual
def x_anal(t):
    return (11/10)*np.cos(2*t) - (3/10)*np.sin(2*t) - np.exp(4*t)/10

def y_anal(t):
    return -(1/4)*np.sin(2*t) - (5/4)*np.cos(2*t) + np.exp(4*t)/8 + 9/8

print(f"\nVerificacion CI:")
print(f"  x(0) = {x_anal(0):.4f}  (esperado: 1)")
print(f"  y(0) = {y_anal(0):.4f}  (esperado: 0)")

# Verificacion numerica (sistema de 3 ec. de 1er orden: x, y, y')
def ode_sys(t, S):
    x, y, yp = S
    xp  = -x - yp              # de ec.2: x' = -x - y'
    ypp = 2*np.exp(4*t) - xp + 4*x  # de ec.1: y'' = 2e^4t - x' + 4x
    return [xp, yp, ypp]

sol_n = solve_ivp(ode_sys, [0, 0.5], [1, 0, 0], max_step=0.005, dense_output=True)
t_vals = np.linspace(0, 0.5, 200)
x_num = sol_n.sol(t_vals)[0]
y_num = sol_n.sol(t_vals)[1]
x_ref = x_anal(t_vals)
y_ref = y_anal(t_vals)

print(f"  Error max x: {np.max(np.abs(x_num-x_ref)):.2e}")
print(f"  Error max y: {np.max(np.abs(y_num-y_ref)):.2e}")
print("\n>>> RESPUESTA:")
print("  x(t) = (11/10)cos2t - (3/10)sin2t - e^(4t)/10")
print("  y(t) = -(1/4)sin2t - (5/4)cos2t + e^(4t)/8 + 9/8")

fig, ax = plt.subplots(figsize=(9,5))
ax.plot(t_vals, x_ref, 'b-', lw=2.5, label='x(t) analitica')
ax.plot(t_vals, y_ref, 'r-', lw=2.5, label='y(t) analitica')
ax.plot(t_vals, x_num, 'b--', lw=1.5, alpha=0.7, label='x(t) numerica')
ax.plot(t_vals, y_num, 'r--', lw=1.5, alpha=0.7, label='y(t) numerica')
ax.plot(0, 1, 'bo', ms=8); ax.plot(0, 0, 'ro', ms=8)
ax.set_xlabel('t'); ax.set_ylabel('valor')
ax.set_title("Problema 4 — Sistema: $x'-4x+y''=2e^{4t}$,  $x'+x+y'=0$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p4_sistema.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p4_sistema.png")
