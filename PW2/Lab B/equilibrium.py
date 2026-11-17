import numpy as np
from scipy.optimize import minimize, newton
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = 16.0

def k_imbalance(x):
    x_val = x[0] if isinstance(x, (np.ndarray, list)) else x
    return (4 * x_val**2) / ((1 - x_val)**2) - K

x_newton = newton(k_imbalance, x0=0.5)
res_slsqp = minimize(lambda x: k_imbalance(x)**2, x0=[0.5], method="SLSQP", bounds=[(0, 0.999)])
x_slsqp = res_slsqp.x[0]

x_vals = np.linspace(0, 0.99, 200)
plt.figure(figsize=(7, 5))
plt.plot(x_vals, 1 - x_vals, label="H2 (mol)", linewidth=2)
plt.plot(x_vals, 1 - x_vals, "--", label="I2 (mol)", linewidth=2)
plt.plot(x_vals, 2 * x_vals, label="HI (mol)", linewidth=2)
plt.axvline(x_newton, color="black", linestyle=":", label=f"Equilibrium (x = {x_newton:.3f})")
plt.xlabel("Extent of Reaction (x)")
plt.ylabel("Amount (mol)")
plt.title("Chemical Equilibrium: H2 + I2 ⇌ 2HI")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("equilibrium.png", dpi=150)
plt.close()
print("equilibrium.png generated successfully!")
