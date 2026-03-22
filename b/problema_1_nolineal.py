"""
SEGUNDO PARCIAL 159256 — Problema 1 (10 puntos)
(y+1)y'' = (y')^2,  y(0)=3, y'(0)=5

Reduccion de orden: sea p = y', y'' = p*dp/dy
  (y+1)*p*dp/dy = p^2
  Si p != 0: dp/dy = p/(y+1)  <- separable
  dp/p = dy/(y+1)
  ln|p| = ln|y+1| + C1
  p = A*(y+1)

Con p = dy/dt = A*(y+1):
  dy/(y+1) = A*dt
  ln|y+1| = A*t + B
  y+1 = C2*exp(A*t)
  y = C2*exp(A*t) - 1

CI: y(0) = 3 -> C2 - 1 = 3 -> C2 = 4
    y'(0) = 5 -> A*C2 = 5 -> A = 5/4

RESPUESTA: y(t) = 4*exp(5t/4) - 1
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

print("=" * 55)
print("SOLUCION ANALITICA — Reduccion de orden")
print("=" * 55)

# Solucion analitica
A  = 5.0/4.0
C2 = 4.0
def y_anal(t): return C2*np.exp(A*t) - 1

print(f"p = A*(y+1), con A = y'(0)/(y(0)+1) = 5/4 = {A}")
print(f"y(t) = {C2}*exp({A}*t) - 1")
print(f"Verificacion: y(0) = {y_anal(0):.4f}  (esperado: 3)")
print(f"              y'(0)= {A*C2:.4f}  (esperado: 5)")

# Verificacion numerica
def ode(t, Y):
    y, yp = Y
    if abs(y + 1) < 1e-10:
        return [yp, 0.0]
    ypp = yp**2 / (y + 1)
    return [yp, ypp]

sol = solve_ivp(ode, [0, 1.5], [3, 5], max_step=0.01, dense_output=True)
t_num = np.linspace(0, 1.5, 200)
y_num = sol.sol(t_num)[0]
y_ref = y_anal(t_num)

print(f"\nError maximo (analitico vs numerico): {np.max(np.abs(y_num - y_ref)):.6e}")
print(f"\n>>> RESPUESTA: y(t) = 4*exp(5t/4) - 1")

# Grafica
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_num, y_ref, 'b-',  lw=2.5, label=r'$y(t)=4e^{5t/4}-1$ (analitica)')
ax.plot(t_num, y_num, 'r--', lw=1.5, label='SciPy solve_ivp (numerica)', alpha=0.85)
ax.plot(0, 3, 'go', ms=9, zorder=5, label='y(0)=3')
ax.set_xlabel("t"); ax.set_ylabel("y(t)")
ax.set_title("Problema 1 — $(y+1)y\'\'=(y\')^2$\nReduccion de orden: $y=4e^{5t/4}-1$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p1_nolineal.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p1_nolineal.png")
