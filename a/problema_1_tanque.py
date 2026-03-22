"""
PRIMER PARCIAL 159256 — Problema 1 (20 puntos)
Tanque de mezcla en dos fases

Fase 1 (0 <= t <= 15 min):
  - Entrada: 8 L/min con 200 g/L de contaminante
  - Salida:  10 L/min
  - Volumen: V(t) = 50 - 2t  [llega a 20L en t=15]

Fase 2 (15 < t <= 30 min, tau = t - 15):
  - Entrada: 12 L/min de agua pura
  - Salida:  10 L/min  (se asume que sigue abierto)
  - Volumen: V(tau) = 20 + 2*tau  [llega a 50L en tau=15, t=30]

Pregunta: ¿Cuánto contaminante A queda cuando V vuelve a ser 50L?
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

# ─────────────────────────────────────────────
# SOLUCIÓN SIMBÓLICA — SymPy
# ─────────────────────────────────────────────
print("=" * 60)
print("SOLUCIÓN SIMBÓLICA (SymPy)")
print("=" * 60)

t, tau = sp.Symbol('t'), sp.Symbol('tau')
A = sp.Function('A')

# --- Fase 1 ---
# dA/dt = 1600 - 10*A/(50-2t)
ode1 = sp.Eq(A(t).diff(t), 1600 - 10*A(t)/(50 - 2*t))
sol1 = sp.dsolve(ode1, A(t), ics={A(0): 0})
print("\nFase 1 — Solución general:")
sp.pprint(sol1)

A1_expr = sol1.rhs
A1_at_15 = float(A1_expr.subs(t, 15))
print(f"\nA(t=15) = {A1_at_15:.4f} g  (contaminante al cerrar grifo de entrada)")

# --- Fase 2 ---
# dA/dtau = -10*A/(20+2*tau)
ode2 = sp.Eq(A(tau).diff(tau), -10*A(tau)/(20 + 2*tau))
sol2 = sp.dsolve(ode2, A(tau), ics={A(0): A1_at_15})
print("\nFase 2 — Solución general:")
sp.pprint(sol2)

A2_expr = sol2.rhs
A2_at_15 = float(A2_expr.subs(tau, 15))  # tau=15 corresponde a t=30
print(f"\nA(tau=15) = A(t=30) = {A2_at_15:.4f} g")
print(f"\n>>> RESPUESTA: Cuando el tanque vuelve a tener 50L, quedan {A2_at_15:.2f} g de contaminante.")

# ─────────────────────────────────────────────
# VERIFICACIÓN NUMÉRICA — SciPy
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("VERIFICACIÓN NUMÉRICA (SciPy)")
print("=" * 60)

def fase1(t, A):
    V = 50 - 2*t
    return [1600 - 10*A[0]/V]

def fase2(tau, A):
    V = 20 + 2*tau
    return [-10*A[0]/V]

# Fase 1: t en [0, 15]
sol_f1 = solve_ivp(fase1, [0, 15], [0], dense_output=True, max_step=0.1)
A_15_num = sol_f1.y[0, -1]
print(f"A(t=15) numérico  = {A_15_num:.4f} g")

# Fase 2: tau en [0, 15]
sol_f2 = solve_ivp(fase2, [0, 15], [A_15_num], dense_output=True, max_step=0.1)
A_30_num = sol_f2.y[0, -1]
print(f"A(t=30) numérico  = {A_30_num:.4f} g")
print(f"Diferencia simbólico vs numérico: {abs(A2_at_15 - A_30_num):.6f} g")

# ─────────────────────────────────────────────
# GRÁFICA
# ─────────────────────────────────────────────
t1_vals  = sol_f1.t
A1_vals  = sol_f1.y[0]
t2_vals  = sol_f2.t + 15          # desplazar para que sea t global
A2_vals  = sol_f2.y[0]
V1_vals  = 50 - 2*t1_vals
V2_vals  = 20 + 2*(t2_vals - 15)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
fig.suptitle("Problema 1 — Tanque de mezcla en dos fases", fontsize=13, fontweight='bold')

# Contaminante
ax1.plot(t1_vals, A1_vals, 'b-', lw=2, label='Fase 1 (entrada contaminada)')
ax1.plot(t2_vals, A2_vals, 'r-', lw=2, label='Fase 2 (entrada pura)')
ax1.axvline(15, color='gray', ls='--', alpha=0.7, label='t=15 min (cambio de fase)')
ax1.axvline(30, color='green', ls='--', alpha=0.7, label=f't=30 min → A={A_30_num:.1f} g')
ax1.scatter([30], [A_30_num], color='green', zorder=5, s=80)
ax1.set_ylabel("Contaminante A(t)  [g]")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Volumen
ax2.plot(t1_vals, V1_vals, 'b-', lw=2, label='Fase 1')
ax2.plot(t2_vals, V2_vals, 'r-', lw=2, label='Fase 2')
ax2.axhline(50, color='green', ls=':', alpha=0.7, label='V=50 L')
ax2.axvline(15, color='gray', ls='--', alpha=0.7)
ax2.axvline(30, color='green', ls='--', alpha=0.7)
ax2.set_xlabel("Tiempo  [min]")
ax2.set_ylabel("Volumen V(t)  [L]")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/p1_tanque.png", dpi=150, bbox_inches='tight')
print("\nGráfica guardada en figures/p1_tanque.png")
