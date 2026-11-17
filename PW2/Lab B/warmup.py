import numpy as np
from scipy.optimize import minimize, newton


# --- 2A: Convex Function ---
def f(x):
  return (x - 3) ** 2 + 1


def df(x):
  return 2 * (x - 3)


def ddf(x):
  return 2


def gradient_descent(grad_func, x0, lr=0.05, n_iter=200):
  x = float(x0)
  for _ in range(n_iter):
    x = x - lr * grad_func(x)
  return x


print("=== PART 2A: f(x) = (x - 3)^2 + 1 from x0 = 0 ===")
gd_f = gradient_descent(df, x0=0, lr=0.1, n_iter=100)
nt_f = newton(df, x0=0, fprime=ddf)
sl_f = minimize(f, x0=0, method="SLSQP").x[0]

print(f"Gradient Descent: x = {gd_f:.6f}")
print(f"Newton's Method:  x = {nt_f:.6f}")
print(f"SLSQP:            x = {sl_f:.6f}\n")


# --- 2B: Non-Convex Function ---
def g(x):
  return x**4 - 3 * x**2 + x + 5


def dg(x):
  return 4 * x**3 - 6 * x + 1


def ddg(x):
  return 12 * x**2 - 6


for x_start in [0, 2]:
  print(f"=== PART 2B: g(x) from x0 = {x_start} ===")
  # Use a smaller learning rate (lr=0.02) so gradient descent doesn't overshoot on x^4
  gd_g = gradient_descent(dg, x0=x_start, lr=0.02, n_iter=500)
  nt_g = newton(dg, x0=x_start, fprime=ddg)
  sl_g = minimize(g, x0=x_start, method="SLSQP").x[0]

  curv = ddg(nt_g)
  nature = "minimum" if curv > 0 else "maximum"

  print(f"Gradient Descent: x = {gd_g:.6f} (g(x) = {g(gd_g):.4f})")
  print(
      f"Newton's Method:  x = {nt_g:.6f} (g(x) = {g(nt_g):.4f}) -> g''(x) ="
      f" {curv:.4f} ({nature})"
  )
  print(f"SLSQP:            x = {sl_g:.6f} (g(x) = {g(sl_g):.4f})\n")