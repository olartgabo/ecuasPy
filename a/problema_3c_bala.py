"""
PRIMER PARCIAL 159256 — Problema 3c (15 puntos)
Dos balas de canon hacia arriba con resistencia del aire

Bala A: m=1kg, v0=150 m/s, k=1
Bala B: m=1kg, v0=200 m/s, k=1.5

EDO: m*dv/dt = -mg - k*v  (resistencia proporcional a v, hacia arriba v>0)
     dh/dt = v

Solucion analitica:
  v(t) = (v0 + mg/k)*exp(-k*t/m) - mg/k
  h(t) = -(m/k)*(v0 + mg/k)*exp(-k*t/m) - (mg/k)*t + m/k*(v0 + mg/k)
       = m/k*(v0+mg/k)*(1-exp(-k*t/m)) - mg*t/k

Altura maxima: cuando v(t*)=0
  t* = (m/k) * ln(1 + k*v0/(m*g))
  h_max = h(t*)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

g = 9.81  # m/s^2
m = 1.0

cases = [
    {'label': 'Bala A', 'v0': 150.0, 'k': 1.0,   'color': 'blue'},
    {'label': 'Bala B', 'v0': 200.0, 'k': 1.5,   'color': 'red'},
]

print("=" * 55)
print("COMPARACION DE BALAS DE CANON")
print("=" * 55)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Problema 3c — Balas de Canon con Resistencia del Aire", fontsize=12, fontweight='bold')

for case in cases:
    v0 = case['v0']
    k  = case['k']
    col = case['color']

    # Tiempo en que v=0
    t_star = (m/k) * np.log(1 + k*v0/(m*g))
    h_max  = (m/k)*(v0 + m*g/k)*(1 - np.exp(-k*t_star/m)) - m*g*t_star/k

    # Tiempo de caida al suelo (h=0 de nuevo)
    def h_func(t):
        return (m/k)*(v0 + m*g/k)*(1 - np.exp(-k*t/m)) - m*g*t/k
    t_land = brentq(h_func, t_star+0.01, 500)

    print(f"\n{case['label']}:  v0={v0} m/s, k={k}")
    print(f"  t* (altura max) = {t_star:.4f} s")
    print(f"  h_max           = {h_max:.4f} m")
    print(f"  t aterrizaje    = {t_land:.4f} s")

    # Verificacion numerica
    def ode(t, y):
        v, h = y
        dvdt = -g - (k/m)*v
        dhdt = v
        return [dvdt, dhdt]
    def ground(t, y): return y[1]
    ground.terminal = True; ground.direction = -1

    sol = solve_ivp(ode, [0, 200], [v0, 0], events=ground, max_step=0.05, dense_output=True)
    t_arr = np.linspace(0, sol.t[-1], 400)
    h_arr = sol.sol(t_arr)[1]
    v_arr = sol.sol(t_arr)[0]

    h_max_num = np.max(h_arr)
    print(f"  h_max numerico  = {h_max_num:.4f} m  (diff={abs(h_max-h_max_num):.4f})")
    case['h_max'] = h_max
    case['t_arr'] = t_arr
    case['h_arr'] = h_arr
    case['v_arr'] = v_arr
    case['t_star'] = t_star

    ax1.plot(t_arr, h_arr, color=col, lw=2.2, label=f"{case['label']}: h_max={h_max:.1f}m")
    ax1.axvline(t_star, color=col, ls=':', alpha=0.6)
    ax2.plot(t_arr, v_arr, color=col, lw=2.2, label=case['label'])

# Determinar ganador
ganador = 'Bala A' if cases[0]['h_max'] > cases[1]['h_max'] else 'Bala B'
print(f"\n>>> RESPUESTA: {ganador} llega mas alto")
print(f"    Bala A: {cases[0]['h_max']:.2f} m")
print(f"    Bala B: {cases[1]['h_max']:.2f} m")

ax1.axhline(0, color='k', lw=0.8)
ax1.set_xlabel("Tiempo [s]"); ax1.set_ylabel("Altura [m]")
ax1.set_title("Trayectoria (altura vs tiempo)")
ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(-10)

ax2.axhline(0, color='k', lw=0.8, ls='--')
ax2.set_xlabel("Tiempo [s]"); ax2.set_ylabel("Velocidad [m/s]")
ax2.set_title("Velocidad vs tiempo")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/p3c_balas.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p3c_balas.png")
