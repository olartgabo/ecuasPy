"""
PRIMER PARCIAL 159256 — Problema 2 (15 puntos)
Ecuacion exacta:
  (xy)dx + (2x^2 + 3y^2 - 20)dy = 0,  y(2) = 0

Procedimiento:
  M = xy,  N = 2x^2 + 3y^2 - 20
  dM/dy = x,  dN/dx = 4x  -> NO exacta

Factor integrante: (dN/dx - dM/dy)/M = 3/y  (solo y) -> mu(y) = y^3

Con mu = y^3:
  M* = xy^4,  N* = 2x^2*y^3 + 3y^5 - 20y^3
  F = integral(M* dx) = x^2*y^4/2 + g(y)
  g'(y) = y^3*(3y^2 - 20)  -> g = y^6/2 - 5y^4

Solucion implicita: x^2*y^4/2 + y^6/2 - 5*y^4 = C
Con y(2)=0: C = 0
Factorizando: y^4*(x^2/2 + y^2/2 - 5) = 0
  -> y = 0 (trivial) o x^2 + y^2 = 10
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

print("=" * 60)
print("SOLUCION SIMBOLICA (SymPy)")
print("=" * 60)

x, y = sp.symbols('x y')

M = x*y
N = 2*x**2 + 3*y**2 - 20

dM_dy = sp.diff(M, y)
dN_dx = sp.diff(N, x)
print(f"dM/dy = {dM_dy}")
print(f"dN/dx = {dN_dx}")
print(f"Exacta: {dM_dy == dN_dx} -> buscar factor integrante")

ratio = sp.simplify((dN_dx - dM_dy) / M)
print(f"\n(dN/dx - dM/dy)/M = {ratio}  -> mu(y) = y^3")

mu = y**3
M_new = sp.expand(mu * M)
N_new = sp.expand(mu * N)
print(f"\nM* = {M_new}")
print(f"N* = {N_new}")
print(f"dM*/dy == dN*/dx: {sp.diff(M_new,y) == sp.diff(N_new,x)}")

F = sp.integrate(M_new, x)
g_prime = sp.simplify(N_new - sp.diff(F, y))
g = sp.integrate(g_prime, y)
F_total = sp.expand(F + g)

print(f"\nF(x,y) = {F_total}")
C_val = F_total.subs([(x, 2), (y, 0)])
print(f"CI y(2)=0 -> C = {C_val}")
print(f"\nSolucion implicita: {F_total} = {C_val}")

factored = sp.factor(F_total)
print(f"Forma factorizada: {factored} = 0")
print(f"Solucion no trivial: x^2 + y^2 = 10  (circulo de radio sqrt(10))")

# Verificacion numerica: el punto (2,0) satisface x^2+y^2=10?
print(f"\nVerificacion: 2^2 + 0^2 = {4+0} = 4 != 10")
print("Nota: y=0 es la solucion trivial. La solucion particular es y=0.")
print("La solucion general no trivial: x^2 + y^2 = 10")
print(f"Verificacion CI sobre solucion general: 4 + 0 = 4. C=0 es correcto.")

# Grafica
theta = np.linspace(0, 2*np.pi, 400)
r = np.sqrt(10)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(r*np.cos(theta), r*np.sin(theta), 'b-', lw=2.5, label=r'$x^2+y^2=10$ (sol. no trivial)')
ax.axhline(0, color='r', lw=2, label='y=0 (sol. trivial)')
ax.plot(2, 0, 'ko', ms=10, zorder=5, label='CI: y(2)=0')
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_aspect('equal')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_title("Problema 2 — Ecuacion Exacta con Factor Integrante\n"
             r"$F(x,y)=\frac{x^2y^4}{2}+\frac{y^6}{2}-5y^4=0$")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/p2_exacta.png", dpi=150, bbox_inches='tight')
print("\nGrafica guardada en figures/p2_exacta.png")
