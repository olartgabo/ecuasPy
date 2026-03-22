"""
SEGUNDO PARCIAL 159256 — Problema 5 (15 puntos)
Masa-resorte amortiguado

Datos:
  Peso W = 10 lb -> masa m = W/g = 10/32 slug
  Elongacion equilibrio: x_eq = 2 ft -> k = W/x_eq = 10/2 = 5 lb/ft
  Amortiguamiento: beta = 5/2 (fuerza = (5/2)*v)
  CI: x(0)=0 (desde equilibrio), x'(0)=5 ft/s hacia arriba -> x'(0) = +5

EDO: m*x'' + beta*x' + k*x = 0
  (10/32)*x'' + (5/2)*x' + 5*x = 0
  Multiplicar por 32/10:
  x'' + 8*x' + 16*x = 0

Ec. caracteristica: r^2 + 8r + 16 = 0 -> (r+4)^2 = 0
  r = -4  (raiz doble) -> AMORTIGUAMIENTO CRITICO

Solucion: x(t) = (C1 + C2*t)*e^(-4t)
  x(0)  = C1 = 0
  x'(0) = C2 + (-4)*C1 = C2 = 5

  x(t) = 5t*e^(-4t)

Altura maxima: x'(t) = 5e^(-4t) - 20t*e^(-4t) = 5e^(-4t)(1-4t) = 0
  t* = 1/4 seg
  x_max = 5*(1/4)*e^(-1) = 5/(4e) ft
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# Parametros
W    = 10.0   # lb
g    = 32.0   # ft/s^2
m    = W/g    # slugs
k    = 5.0    # lb/ft
beta = 5.0/2  # lb*s/ft

print("=" * 55)
print("SOLUCION ANALITICA — Resorte amortiguado")
print("=" * 55)
print(f"m = {m:.4f} slug, k = {k} lb/ft, beta = {beta}")

# Verificar discriminante
a, b, c_coef = 1.0, 8.0, 16.0   # EDO normalizada
disc = b**2 - 4*a*c_coef
print(f"\nEDO normalizada: x'' + {b}x' + {c_coef}x = 0")
print(f"Discriminante = {disc}  -> AMORTIGUAMIENTO CRITICO (raiz doble r=-4)")

def x_anal(t): return 5*t*np.exp(-4*t)
def xp_anal(t): return 5*np.exp(-4*t)*(1 - 4*t)

t_star = 0.25
x_max  = 5*(1/4)*np.exp(-1)
print(f"\nSolucion: x(t) = 5t*e^(-4t)")
print(f"t* (altura max) = 1/4 = {t_star} s")
print(f"x_max = 5/(4e) = {x_max:.6f} ft = {x_max*12:.4f} in")

# Verificacion numerica
def ode(t, Y):
    x, xp = Y
    xpp = -(b/a)*xp - (c_coef/a)*x
    return [xp, xpp]

sol = solve_ivp(ode, [0, 2], [0, 5], max_step=0.005, dense_output=True)
t_vals = np.linspace(0, 2, 400)
x_num  = sol.sol(t_vals)[0]
x_ref  = x_anal(t_vals)
print(f"\nError maximo numerico: {np.max(np.abs(x_num-x_ref)):.2e}")

res = minimize_scalar(lambda t: -x_anal(t), bounds=(0.01, 1.0), method='bounded')
x_max_num = -res.fun
print(f"x_max numerico: {x_max_num:.6f} ft  (t*={res.x:.4f} s)")
print(f"\n>>> RESPUESTA:")
print(f"    Ecuacion de movimiento: x(t) = 5t*e^(-4t)  [ft]")
print(f"    Altura maxima:          x_max = 5/(4e) = {x_max:.4f} ft  ({x_max*12:.3f} in)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Problema 5 — Masa-Resorte con Amortiguamiento Critico", fontsize=12, fontweight='bold')

ax1.plot(t_vals, x_ref, 'b-', lw=2.5, label='x(t)=5t·e^(-4t)')
ax1.axhline(0, color='k', lw=0.8, ls='--')
ax1.axvline(t_star, color='r', ls=':', alpha=0.8, label=f't*={t_star}s')
ax1.plot(t_star, x_max, 'r^', ms=9, label=f'x_max={x_max:.4f} ft')
ax1.set_xlabel('t [s]'); ax1.set_ylabel('Desplazamiento x [ft]')
ax1.set_title('Movimiento del sistema')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(t_vals, sol.sol(t_vals)[1], 'g-', lw=2.5, label="x'(t) = velocidad")
ax2.axhline(0, color='k', lw=0.8, ls='--')
ax2.axvline(t_star, color='r', ls=':', alpha=0.8, label=f't*={t_star}s (vel=0)')
ax2.set_xlabel('t [s]'); ax2.set_ylabel('Velocidad [ft/s]')
ax2.set_title('Velocidad del sistema')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/p5_resorte.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p5_resorte.png")
