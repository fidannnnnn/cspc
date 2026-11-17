import matplotlib.pyplot as plt
import numpy as np

# Load titration data (volume_base, pH)
data = np.loadtxt("titration.csv", delimiter=",", skiprows=1)
V = data[:, 0]
pH = data[:, 1]

# Compute numerical derivative dpH/dV
slope = np.gradient(pH, V)

# Find volume where slope is steepest
eq_idx = np.argmax(slope)
V_eq = V[eq_idx]
pH_eq = pH[eq_idx]

print(f"Equivalence point volume: {V_eq:.2f} mL (at pH {pH_eq:.2f})")

# Side-by-side plots: pH curve and slope curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Left plot: Titration curve
ax1.plot(V, pH, color="tab:blue", linewidth=2)
ax1.axvline(V_eq, color="tab:red", linestyle="--", label=f"Eq. Point: {V_eq:.1f} mL")
ax1.scatter([V_eq], [pH_eq], color="tab:red", zorder=5)
ax1.set_xlabel("Volume of Base Added (mL)")
ax1.set_ylabel("pH")
ax1.set_title("Titration Curve")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right plot: First derivative (dpH/dV)
ax2.plot(V, slope, color="tab:green", linewidth=2)
ax2.axvline(V_eq, color="tab:red", linestyle="--", label=f"Peak at {V_eq:.1f} mL")
ax2.set_xlabel("Volume of Base Added (mL)")
ax2.set_ylabel("dpH / dV")
ax2.set_title("Rate of Change of pH (Slope)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("titration.png", dpi=150)
plt.show()