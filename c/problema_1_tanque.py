"""
PARCIAL 161238 — Problema 1 (20 puntos)
Tanque: 100L contaminados. Entrada: 5 L/min agua pura. Salida: 7 L/min
Volumen: V(t) = 100 - 2t  -> mitad (50L) en t=25 min
Cuando V=50L, A=1kg=1000g. Hallar A(0)=A0.

dA/dt = -7*A/V = -7A/(100-2t)
Solucion: A(t) = A0*(100-2t)^(7/2) / 100^(7/2)
A(25) = 1000 -> A0 = 1000 * 100^(7/2) / 50^(7/2)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

A_at_50L = 1000.0  # gramos (1 kg)
t_half   = 25.0    # minutos

# A(t) = A0*(100-2t)^(7/2)/100^(7/2)
# A0 = A(25) * 100^(7/2) / 50^(7/2)
A0 = A_at_50L * (100**(7/2)) / (50**(7/2))
print(f"A0 = {A0:.4f} g = {A0/1000:.4f} kg")

def A_anal(t, A0):
    return A0 * ((100 - 2*t)**(7/2)) / (100**(7/2))

def ode(t, A):
    V = 100 - 2*t
    return [-7*A[0]/V]

sol = solve_ivp(ode, [0, 25], [A0], max_step=0.1, dense_output=True)
print(f"Verificacion: A(25) = {sol.y[0,-1]:.4f} g  (esperado: 1000)")
print(f"\n>>> RESPUESTA: A0 = {A0:.2f} g = {A0/1000:.4f} kg")

t_vals = np.linspace(0, 25, 300)
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(t_vals, A_anal(t_vals, A0)/1000, 'b-', lw=2.5)
ax.plot(25, 1.0, 'r^', ms=9, label='A(25)=1 kg (dato)')
ax.set_xlabel("t [min]"); ax.set_ylabel("Contaminante [kg]")
ax.set_title(f"Problema 1 — Tanque inverso\nA0 = {A0:.1f} g = {A0/1000:.4f} kg")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p1_tanque.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p1_tanque.png")
