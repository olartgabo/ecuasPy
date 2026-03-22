"""
PARCIAL 161238 — Problema 5 (20 puntos)
2y'' + t*y' - 2y = 10,  y(0)=0, y'(0)=0

Coeficientes variables -> Series de potencias alrededor de t=0.
SymPy no puede resolver esta EDO directamente (coeficiente no constante).
Se aplica el metodo de series de potencias manualmente.

Suponer y = sum a_n * t^n:
  Recurrencia (n>=0):
    2*(n+2)*(n+1)*a_{n+2} + n*a_n - 2*a_n = 10*[n==0]
  -> a_{n+2} = [10*[n==0] - (n-2)*a_n] / [2*(n+2)*(n+1)]

  a_0=0, a_1=0 (CI)
  n=0: a_2 = 10/(2*2*1) = 10/4 = 5/2
  n=1: a_3 = [0 - (-1)*0] / (2*3*2) = 0
  n=2: a_4 = [0 - (0)*a_2] / (2*4*3) = 0
  n>=2: si a_n=0 -> a_{n+2}=0

  Serie termina: y(t) = (5/2)*t^2

Verificacion: 2*(5) + t*(5t) - 2*(5t^2/2) = 10 + 5t^2 - 5t^2 = 10 ✓
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

print("=" * 55)
print("SOLUCION — Series de Potencias (2y'' + ty' - 2y = 10)")
print("=" * 55)

print("\nNota: SymPy dsolve no puede resolver EDOs con")
print("coeficientes variables de este tipo directamente.")
print("Se aplica metodo de series de potencias manualmente.\n")

# Calcular coeficientes de la serie
N_terms = 10
a = np.zeros(N_terms)
a[0] = 0.0   # y(0)
a[1] = 0.0   # y'(0)

for n in range(N_terms - 2):
    rhs = (10.0 if n == 0 else 0.0) - (n - 2)*a[n]
    a[n+2] = rhs / (2*(n+2)*(n+1))

print("Coeficientes de la serie y = sum a_n * t^n:")
for i, ai in enumerate(a):
    if abs(ai) > 1e-15:
        print(f"  a_{i} = {ai}")

print("\nTodos los demas coeficientes son cero.")
print("La serie es EXACTA (polinomio de grado 2).")

def y_series(t, a, N):
    t = np.asarray(t)
    return sum(a[n]*t**n for n in range(N) if abs(a[n]) > 1e-15)

# Verificacion algebraica
t_test = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
y_v  = y_series(t_test, a, N_terms)
yp_v = 5*t_test
ypp_v = np.full_like(t_test, 5.0)
residual = 2*ypp_v + t_test*yp_v - 2*y_v
print(f"\nResidual 2y''+ty'-2y en t={t_test}: {np.round(residual,10)}")
print("(Todos deben ser 10)")

# Verificacion numerica
def ode_num(t, Y):
    return [Y[1], (10 - t*Y[1] + 2*Y[0])/2]

sol_n = solve_ivp(ode_num, [0, 3], [0, 0], max_step=0.01, dense_output=True)
t_vals = np.linspace(0, 3, 300)
y_num  = sol_n.sol(t_vals)[0]
y_ref  = 2.5*t_vals**2
print(f"\nError maximo vs SciPy: {np.max(np.abs(y_num-y_ref)):.2e}")
print("\n>>> RESPUESTA: y(t) = (5/2)*t^2")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Problema 5 — Series de Potencias: $2y''+ty'-2y=10$", fontsize=12, fontweight='bold')

ax1.plot(t_vals, y_ref, 'b-', lw=2.5, label=r'$y=\frac{5}{2}t^2$ (serie exacta)')
ax1.plot(t_vals, y_num, 'r--', lw=1.8, alpha=0.8, label='SciPy numerica')
ax1.set_xlabel('t'); ax1.set_ylabel('y(t)')
ax1.set_title('Solucion'); ax1.legend(); ax1.grid(True, alpha=0.3)

# Mostrar que la serie converge desde el termino n=2
t_p = np.linspace(0, 2.5, 200)
parciales = [np.zeros_like(t_p)]
for n in range(N_terms):
    if abs(a[n]) > 1e-15:
        parciales.append(parciales[-1] + a[n]*t_p**n)

ax2.plot(t_p, 2.5*t_p**2, 'k-', lw=3, label='Solucion exacta', zorder=5)
ax2.plot(t_p, parciales[1], 'r--', lw=1.5, label='Suma parcial n=0..2', alpha=0.8)
ax2.set_xlabel('t'); ax2.set_ylabel('y(t)')
ax2.set_title('Convergencia de la serie'); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/p5_series.png", dpi=150, bbox_inches='tight')
print("Grafica guardada en figures/p5_series.png")
