"""
PRIMER PARCIAL 159256 — Problema 3a (15 puntos)
Crecimiento logistico — criadero de ornitorrincos
K=50, P(0)=10, P(3)=20 -> hallar r, luego t para P=45
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import math

# Solucion analitica logistica: P(t) = K / (1 + ((K-P0)/P0)*exp(-r*t))
K = 50.0
P0 = 10.0

# Encontrar r con P(3) = 20
# 20 = 50 / (1 + 4*exp(-3r))  -> 1 + 4*exp(-3r) = 2.5 -> exp(-3r) = 0.375
# r = -ln(0.375)/3
r_val = -math.log(0.375) / 3.0
print(f"r = {r_val:.6f} por anio")

def P_logistic(t):
    return K / (1 + ((K - P0)/P0) * np.exp(-r_val * t))

# Verificar CI
print(f"P(0) = {P_logistic(0):.4f}  (esperado: 10)")
print(f"P(3) = {P_logistic(3):.4f}  (esperado: 20)")

# Tiempo para P = 45
# 45 = 50/(1 + 4*exp(-r*t)) -> 1+4*exp(-r*t) = 50/45 -> exp(-r*t) = (50/45-1)/4
val = (50.0/45.0 - 1.0)/4.0
t_45 = -math.log(val) / r_val
print(f"t para P=45: {t_45:.4f} anios")

# Extraccion sostenible
h_max = r_val * K / 4.0
print(f"Extraccion maxima sostenible: {h_max:.4f} ornitorrincos/anio (a P=K/2=25)")

# Verificacion numerica
def ode_log(t, P):
    return [r_val * P[0] * (1 - P[0]/K)]
sol = solve_ivp(ode_log, [0, 30], [P0], dense_output=True, max_step=0.05)
print(f"\nVerificacion numerica P(3)  = {sol.sol(3)[0]:.4f}")
print(f"Verificacion numerica P(t45)= {sol.sol(t_45)[0]:.4f}")

# Grafica
t_vals = np.linspace(0, 25, 300)
P_vals = P_logistic(t_vals)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Problema 3a — Crecimiento Logistico (Ornitorrincos, K=50)", fontsize=12, fontweight='bold')

ax1.plot(t_vals, P_vals, 'b-', lw=2.5, label=f'P(t), r={r_val:.4f}')
ax1.axhline(K,    color='gray',   ls='--', alpha=0.7, label='K=50')
ax1.axhline(K/2,  color='orange', ls=':',  alpha=0.8, label='K/2=25 (inflexion)')
ax1.plot(0, P0, 'go', ms=9, label='P(0)=10')
ax1.plot(3, 20, 'rs', ms=9, label='P(3)=20')
ax1.plot(t_45, 45, 'k^', ms=9, label=f'P=45 en t={t_45:.2f} a')
ax1.axvline(t_45, color='k', ls=':', alpha=0.5)
ax1.set_xlabel("Tiempo [anos]"); ax1.set_ylabel("Poblacion")
ax1.set_title("Curva de solucion"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 58)

# Campo direccional
tg = np.linspace(0, 25, 20)
Pg = np.linspace(0, 55, 20)
T, Pp = np.meshgrid(tg, Pg)
dP = r_val * Pp * (1 - Pp/K)
mag = np.sqrt(1 + dP**2)
ax2.quiver(T, Pp, 1/mag, dP/mag, alpha=0.55, color='steelblue', scale=28, width=0.004)
ax2.plot(t_vals, P_vals, 'r-', lw=2.5, label='Solucion particular')
ax2.axhline(K,   color='gray',   ls='--', alpha=0.7, label='K=50 (equil. estable)')
ax2.axhline(0,   color='gray',   ls='--', alpha=0.5, label='P=0 (equil. inestable)')
ax2.axhline(K/2, color='orange', ls=':',  alpha=0.8, label='K/2=25')
ax2.plot(0, P0, 'go', ms=9)
ax2.set_xlabel("Tiempo [anos]"); ax2.set_ylabel("Poblacion")
ax2.set_title("Campo direccional"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
ax2.set_ylim(-2, 62)

plt.tight_layout()
plt.savefig("figures/p3a_logistica.png", dpi=150, bbox_inches='tight')
print("\nGrafica guardada en figures/p3a_logistica.png")
print(f"\n>>> RESPUESTA:")
print(f"    r = {r_val:.6f} por anio")
print(f"    P=45 en t = {t_45:.4f} anios (~{t_45*12:.1f} meses)")
print(f"    Extraccion maxima sostenible = {h_max:.4f} ornitorrincos/anio")
