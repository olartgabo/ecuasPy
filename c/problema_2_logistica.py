"""
PARCIAL 161238 — Problema 2 (20 puntos)
dP/dt = P*(0.1 - 1e-6*P),  P(0)=5000

Forma logistica: dP/dt = r*P*(1-P/K)
  r = 0.1,  K = r/1e-6 = 0.1/1e-6 = 100000

Valor limite: P -> K = 100000

P(t) = K / (1 + ((K-P0)/P0)*exp(-r*t))
     = 100000 / (1 + 19*exp(-0.1*t))

Mitad del limite: P = 50000
  50000 = 100000/(1+19*exp(-0.1t))
  1+19*exp(-0.1t) = 2 -> exp(-0.1t) = 1/19
  t = ln(19)/0.1
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

r, K, P0 = 0.1, 100000.0, 5000.0
t_half_K = np.log(19)/0.1

print(f"Valor limite K = {K:.0f}")
print(f"t para P=K/2 = ln(19)/0.1 = {t_half_K:.4f} anos")

def P_anal(t): return K / (1 + ((K-P0)/P0)*np.exp(-r*t))
def ode(t,P): return [r*P[0]*(1 - P[0]/K)]

sol = solve_ivp(ode, [0, 100], [P0], max_step=0.5, dense_output=True)
t_vals = np.linspace(0, 100, 400)

print(f"\nVerificacion: P({t_half_K:.2f}) = {P_anal(t_half_K):.0f}  (esperado: 50000)")
print(f"\n>>> RESPUESTA: K={K:.0f}, t(K/2) = ln(19)/0.1 = {t_half_K:.4f} anos")

fig, ax = plt.subplots(figsize=(8,5))
ax.plot(t_vals, P_anal(t_vals)/1000, 'b-', lw=2.5, label='P(t)')
ax.axhline(K/1000, color='gray', ls='--', label=f'K={K:.0f}')
ax.axhline(K/2000, color='orange', ls=':', label=f'K/2={K/2:.0f}')
ax.axvline(t_half_K, color='r', ls=':', label=f't={t_half_K:.2f} a')
ax.set_xlabel("t [anos]"); ax.set_ylabel("Poblacion [miles]")
ax.set_title("Problema 2 — Crecimiento Logistico\ndP/dt = P(0.1 - 1e-6 P)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p2_logistica.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p2_logistica.png")
