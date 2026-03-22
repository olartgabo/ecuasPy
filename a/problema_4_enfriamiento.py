"""
PRIMER PARCIAL 159256 — Problema 4 (15 puntos)
Enfriamiento modificado: dT/dt = k*S*(T - Ta)
  Ta = 20 (ambiente), T(0) = 100

Taza A: area S_A
Taza B: area S_B = 2*S_A

T_A(30) = 50 -> hallar T_B(30)

Solucion: T(t) = Ta + (T0-Ta)*exp(k*S*t)
  Como k<0, exp(kSt) decrece

Para A: 50 = 20 + 80*exp(k*S_A*30)
  exp(k*S_A*30) = 30/80 = 3/8
  k*S_A = ln(3/8)/30

Para B: T_B(30) = 20 + 80*exp(k*S_B*30)
                = 20 + 80*exp(2*k*S_A*30)
                = 20 + 80*(3/8)^2
                = 20 + 80*(9/64)
                = 20 + 45/4
                = 20 + 11.25 = 31.25
"""

import numpy as np
import matplotlib.pyplot as plt

Ta = 20.0
T0 = 100.0

# Determinar k*S_A
ratio = 30.0/80.0     # = 3/8
kSA = np.log(ratio)/30.0
print("=" * 50)
print("SOLUCION ANALITICA")
print("=" * 50)
print(f"k*S_A = ln(3/8)/30 = {kSA:.6f}")
print(f"Verificacion T_A(30) = {Ta + (T0-Ta)*np.exp(kSA*30):.4f}  (esperado: 50)")

# T_B: S_B = 2*S_A -> k*S_B = 2*k*S_A
kSB = 2.0 * kSA
T_B_30 = Ta + (T0 - Ta) * np.exp(kSB * 30)
print(f"\nT_B(30) = 20 + 80*(3/8)^2 = 20 + 80*{(3/8)**2:.6f} = {T_B_30:.4f}")
print(f"\n>>> RESPUESTA: T_B(30) = {T_B_30:.2f} grados")

# Grafica
t = np.linspace(0, 60, 300)
T_A = Ta + (T0-Ta)*np.exp(kSA*t)
T_B = Ta + (T0-Ta)*np.exp(kSB*t)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t, T_A, 'b-', lw=2.2, label=f'Taza A (area S_A)')
ax.plot(t, T_B, 'r-', lw=2.2, label=f'Taza B (area 2*S_A, se enfria mas rapido)')
ax.axhline(Ta, color='gray', ls='--', alpha=0.7, label=f'T_ambiente = {Ta}')
ax.plot(30, 50,     'bs', ms=9, zorder=5, label='T_A(30)=50 (dato)')
ax.plot(30, T_B_30, 'r^', ms=9, zorder=5, label=f'T_B(30)={T_B_30:.2f} (resultado)')
ax.set_xlabel("Tiempo [min]"); ax.set_ylabel("Temperatura [°C]")
ax.set_title("Problema 4 — Enfriamiento con area superficial\n"
             "dT/dt = kS(T - 20)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p4_enfriamiento.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p4_enfriamiento.png")
