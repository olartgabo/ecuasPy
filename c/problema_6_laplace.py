"""
PARCIAL 161238 — Problema 6 (20 puntos)
y'' + 4y' + 5y = g(t),  y(0)=2, y'(0)=5
g(t) = 6  si 0<=t<3
       1  si t>=3

Escribir: g(t) = 6 - 5*u(t-3)  donde u es la funcion escalon de Heaviside

Transformada de Laplace:
  s^2*Y - s*y(0) - y'(0) + 4*(s*Y - y(0)) + 5*Y = G(s)
  (s^2+4s+5)*Y = (s+2)*y(0) + y'(0) + 4*y(0) + G(s)
                = 2s+4+5+4*2 + G(s)
                = 2s + 17 + G(s)

  G(s) = 6/s - 5*e^(-3s)/s

  Y = (2s+17)/(s^2+4s+5) + 6/[s(s^2+4s+5)] - 5*e^(-3s)/[s(s^2+4s+5)]

Descomponer:
  s^2+4s+5 = (s+2)^2+1

1) (2s+17)/[(s+2)^2+1]:
   = 2(s+2)/[(s+2)^2+1] + 13/[(s+2)^2+1]
   -> 2*e^(-2t)*cos(t) + 13*e^(-2t)*sin(t)

2) 6/[s((s+2)^2+1)]:
   Fracciones parciales: 6/[s((s+2)^2+1)] = A/s + (Bs+C)/[(s+2)^2+1]
   A = 6/5,  Bs+C:
   6 = (6/5)*[(s+2)^2+1] + (Bs+C)*s
   6 = (6/5)*(s^2+4s+5) + Bs^2+Cs
   0 = (6/5+B)*s^2 + (24/5+C)*s + 6 - 6 = 0
   B = -6/5, C = -24/5
   -> 6/5 - (6s/5+24/5)/[(s+2)^2+1]
   = 6/5 - 6(s+2)/5/[(s+2)^2+1] - 12/5/[(s+2)^2+1]
   -> (6/5) - (6/5)*e^(-2t)*cos(t) - (12/5)*e^(-2t)*sin(t)

3) El termino con e^(-3s) usa segunda traslacion: L^-1{e^(-3s)*F(s)} = f(t-3)*u(t-3)
   f(t) = (6/5)-(6/5)e^(-2t)cos(t)-(12/5)e^(-2t)sin(t) (misma forma, factor 5/6)
   Para -5*e^(-3s)/[s((s+2)^2+1)]:
   h(t) = (1/5) - (1/5)e^(-2t)cos(t) - (2/5)e^(-2t)sin(t)  ... ver abajo

Usaremos SymPy para Laplace inversa directamente.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

print("=" * 60)
print("SOLUCION — Laplace con forzamiento escalonado")
print("=" * 60)

t_s, s = sp.Symbol('t', positive=True), sp.Symbol('s')
y_s = sp.Function('y')

# g(t) con Heaviside
g = 6 - 5*sp.Heaviside(t_s - 3)

ode = sp.Eq(y_s(t_s).diff(t_s,2) + 4*y_s(t_s).diff(t_s) + 5*y_s(t_s), g)
sol = sp.dsolve(ode, y_s(t_s),
                ics={y_s(0): 2, y_s(t_s).diff(t_s).subs(t_s,0): 5})
print("Solucion SymPy:")
sp.pprint(sol)

# Lambdify para grafica
y_lam = sp.lambdify(t_s, sol.rhs, modules=['numpy',
         {'Heaviside': lambda x: np.where(x >= 0, 1.0, 0.0)}])

# Verificacion numerica
def g_num(t): return 6 - 5*(t >= 3)
def ode_num(t, Y):
    return [Y[1], g_num(t) - 4*Y[1] - 5*Y[0]]

sol_n = solve_ivp(ode_num, [0, 10], [2, 5], max_step=0.01, dense_output=True)
t_vals = np.linspace(0, 10, 500)
y_num  = sol_n.sol(t_vals)[0]

try:
    y_ref = y_lam(t_vals).astype(float)
    err = np.max(np.abs(y_ref - y_num))
    print(f"\nError maximo numerico vs SymPy: {err:.2e}")
except Exception as e:
    print(f"Evaluacion directa: {e}")
    y_ref = y_num  # fallback

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
fig.suptitle("Problema 6 — Laplace con Forzamiento Escalonado\n"
             "$y''+4y'+5y=g(t)$,  $g=6$ para $t<3$,  $g=1$ para $t\\geq 3$",
             fontsize=11, fontweight='bold')

ax1.plot(t_vals, y_num, 'b-', lw=2.5, label='y(t) numerica')
if not np.allclose(y_ref, y_num):
    ax1.plot(t_vals, y_ref, 'r--', lw=1.8, alpha=0.8, label='SymPy analitica')
ax1.axvline(3, color='gray', ls='--', alpha=0.7, label='t=3 (cambio de g)')
ax1.axhline(6/5, color='orange', ls=':', alpha=0.7, label='Eq. estacionario fase 1: 6/5')
ax1.axhline(1/5, color='green',  ls=':', alpha=0.7, label='Eq. estacionario fase 2: 1/5')
ax1.set_ylabel('y(t)'); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

g_vals = np.where(t_vals < 3, 6, 1)
ax2.step(t_vals, g_vals, 'k-', lw=2, where='post', label='g(t)')
ax2.axvline(3, color='gray', ls='--', alpha=0.7)
ax2.set_xlabel('t'); ax2.set_ylabel('g(t) [forzamiento]')
ax2.legend(); ax2.grid(True, alpha=0.3)
ax2.set_yticks([0, 1, 6])

plt.tight_layout()
plt.savefig("figures/p6_laplace.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p6_laplace.png")
print("\n>>> RESPUESTA: ver expresion SymPy arriba + grafica")
