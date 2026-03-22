"""
PRIMER PARCIAL 159256 — Problema 3b (15 puntos)
Tanque conico (punta abajo): radio base R=10cm, altura H=60cm
Coeficiente rozamiento c=0.7, se vacia en T=111.088 seg
Encontrar el radio del orificio de salida a_r

Torricelli: dV/dt = -c * A_orificio * sqrt(2g*h)
  V(h) = pi/3 * r(h)^2 * h,  r(h) = R/H * h = h/6
  V(h) = pi/3 * (h/6)^2 * h = pi*h^3/108
  dV/dt = pi*h^2/36 * dh/dt

  -> pi*h^2/36 * dh/dt = -c * pi*a_r^2 * sqrt(2g*h)
  -> h^(3/2) dh = -36*c*a_r^2*sqrt(2g) dt

Integrando de h=60 a h=0 con t de 0 a T:
  [2/5 * h^(5/2)]_60^0 = -36*c*a_r^2*sqrt(2g)*T
  -2/5 * 60^(5/2) = -36*c*a_r^2*sqrt(2g)*T
  a_r = sqrt( (2/5 * 60^(5/2)) / (36*c*sqrt(2g)*T) )
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

g = 980.0  # cm/s^2
c = 0.7
R, H = 10.0, 60.0
T_empty = 111.088  # segundos

# Solucion analitica para a_r
numerator   = (2.0/5.0) * (H**(5.0/2.0))
denominator = 36.0 * c * np.sqrt(2*g) * T_empty
a_r = np.sqrt(numerator / denominator)

print("=" * 55)
print("SOLUCION ANALITICA")
print("=" * 55)
print(f"Radio del orificio: a_r = {a_r:.6f} cm")
print(f"Diametro:           d   = {2*a_r:.6f} cm")

# Verificacion numerica: simular vaciado con a_r encontrado
def tank_ode(t, h):
    if h[0] <= 0:
        return [0.0]
    r_h = (R/H) * h[0]
    A_tank = np.pi * r_h**2
    A_ori  = np.pi * a_r**2
    dhdt = -c * A_ori * np.sqrt(2*g*h[0]) / A_tank
    return [dhdt]

# Evento: tanque vacio
def vacio(t, h): return h[0] - 0.001
vacio.terminal = True
vacio.direction = -1

sol = solve_ivp(tank_ode, [0, 200], [H], events=vacio, max_step=0.5, dense_output=True)
T_sim = sol.t_events[0][0] if len(sol.t_events[0]) > 0 else sol.t[-1]
print(f"\nVerificacion numerica:")
print(f"  Tiempo simulado de vaciado: {T_sim:.4f} s")
print(f"  Tiempo esperado:            {T_empty:.3f} s")
print(f"  Diferencia:                 {abs(T_sim - T_empty):.4f} s")
print(f"\n>>> RESPUESTA: radio del orificio = {a_r:.4f} cm")

# Grafica
t_plot = sol.t
h_plot = sol.y[0]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_plot, h_plot, 'b-', lw=2.5, label=f'h(t), a_r={a_r:.4f} cm')
ax.axhline(0,  color='gray', ls='--', alpha=0.5)
ax.axvline(T_empty, color='r', ls='--', alpha=0.7, label=f'T={T_empty}s (vaciado)')
ax.set_xlabel("Tiempo [s]"); ax.set_ylabel("Altura h [cm]")
ax.set_title("Problema 3b — Vaciado de tanque conico (Torricelli)\n"
             f"R={R}cm, H={H}cm, c={c}, a_r={a_r:.4f}cm")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p3b_cono.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p3b_cono.png")
