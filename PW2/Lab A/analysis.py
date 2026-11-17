"""
PW2 Lab A -- Motion from tracking data.

Read noisy free-fall position measurements, then:
  - differentiate once  -> velocity
  - differentiate twice -> acceleration (should be ~ constant -g, but noisy!)
  - integrate the acceleration back up -> recover velocity and position

Complete the TODOs. Run:  python analysis.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

data = np.loadtxt("freefall.csv", delimiter=",", skiprows=1)
t = data[:, 0]
y = data[:, 1]

v = np.gradient(y, t)
a = np.gradient(v, t)

print("Mean acceleration:", a.mean())
print("Acceleration standard deviation:", a.std())


# Integrate acceleration to recover velocity
v_recovered = cumulative_trapezoid(a, t, initial=0) + v[0]

# Integrate velocity to recover position
y_recovered = cumulative_trapezoid(
    v_recovered, t, initial=0
) + y[0]

# Calculate the difference
difference = np.abs(y - y_recovered)

# Find the largest difference
print("Maximum difference:", difference.max(), "m")


# Part 5 - Plot and report

# Create three stacked graphs sharing the time axis
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9))

# First graph: Position
axes[0].plot(t, y)
axes[0].set_ylabel("Position (m)")
axes[0].set_title("Position vs Time")
axes[0].grid()

# Second graph: Velocity
axes[1].plot(t, v)
axes[1].set_ylabel("Velocity (m/s)")
axes[1].set_title("Velocity vs Time")
axes[1].grid()

# Third graph: Acceleration
axes[2].plot(t, a)
axes[2].set_ylabel("Acceleration (m/s²)")
axes[2].set_xlabel("Time (s)")
axes[2].set_title("Acceleration vs Time")
axes[2].grid()

# Add theoretical acceleration line
axes[2].axhline(
    y=-9.81,
    color="red",
    linestyle="--",
    label="Theoretical acceleration (-9.81 m/s²)"
)

axes[2].legend()

# Adjust layout
plt.tight_layout()

# Save the figure
plt.savefig("motion.png")

# Display the figure
plt.show()

# --- Bonus: 2D Trajectory Analysis ---
# Read trajectory.csv (assumes columns: time, x, y)
traj_data = np.loadtxt("trajectory.csv", delimiter=",", skiprows=1)
t_traj = traj_data[:, 0]
x = traj_data[:, 1]
y_traj = traj_data[:, 2]

# Compute velocity components in x and y
vx = np.gradient(x, t_traj)
vy = np.gradient(y_traj, t_traj)

# Compute speed
speed = np.sqrt(vx**2 + vy**2)

# Plotting the 2D path and speed
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))

# 2D Path (x vs y)
ax1.plot(x, y_traj, label="Trajectory", color="purple")
ax1.set_xlabel("X Position (m)")
ax1.set_ylabel("Y Position (m)")
ax1.set_title("2D Object Path (x vs y)")
ax1.grid()
ax1.legend()

# Speed vs Time
ax2.plot(t_traj, speed, label="Speed", color="darkgreen")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Speed (m/s)")
ax2.set_title("Speed over Time")
ax2.grid()
ax2.legend()

plt.tight_layout()
plt.savefig("trajectory_analysis.png")
plt.show()

