import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

# Load data (assumes two columns: time, concentration, with a header row)
data = np.loadtxt("kinetics.csv", delimiter=",", skiprows=1)
t = data[:, 0]
C_measured = data[:, 1]

# Set C0 to the first measured value
C0 = C_measured[0]


def total_error(k):
  # k may be passed as a 1-element array by scipy.optimize.minimize
  k_val = k[0] if isinstance(k, (np.ndarray, list)) else k
  C_model = C0 * np.exp(-k_val * t)
  return np.sum((C_measured - C_model) ** 2)


# Minimize error using SLSQP with bounds [(0, 5)] and x0 = 0.5
res = minimize(total_error, x0=[0.5], method="SLSQP", bounds=[(0, 5)])
k_fit = res.x[0]
print(f"Fitted rate constant k = {k_fit:.4f}")

# Plot measured data and fitted curve
t_smooth = np.linspace(t.min(), t.max(), 200)
C_fit = C0 * np.exp(-k_fit * t_smooth)

plt.figure(figsize=(7, 5))
plt.scatter(t, C_measured, color="tab:blue", label="Measured Data")
plt.plot(
    t_smooth, C_fit, color="tab:red", linewidth=2, label=f"Fit: k = {k_fit:.4f}"
)
plt.xlabel("Time (t)")
plt.ylabel("Concentration (C)")
plt.title("First-Order Reaction Kinetics Fit")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("kinetics.png", dpi=150)
plt.show()