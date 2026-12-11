"""
========================
Obstacle Avoidance in 3D
========================

Plots a DMP in 3D that goes through a point obstacle without obstacle
avoidance. Then we start use the same DMP to start from multiple random
start positions with an activated coupling term for obstacle avoidance.
"""
print(__doc__)


import matplotlib.pyplot as plt
import numpy as np
import pytransform3d.plot_utils as ppu
from movement_primitives.dmp import DMP, CouplingTermObstacleStatic


execution_time = 1.0
start_y = np.zeros(3)
goal_y = np.ones(3)
obstacle_center = 0.5 * np.ones(3)
radii = np.full(3,0.2)
random_state = np.random.RandomState(42)

dmp = DMP(n_dims=len(start_y), execution_time=execution_time,
          n_weights_per_dim=10, dt=0.002)
dmp.configure(start_y=start_y, goal_y=goal_y)

ax = ppu.make_3d_axis(1)
T, Y = dmp.open_loop()
ax.plot(Y[:, 0], Y[:, 1], Y[:, 2], c="g")
ax.scatter(start_y[0], start_y[1], start_y[2], c="r")
ax.scatter(goal_y[0], goal_y[1], goal_y[2], c="g")
ax.scatter(obstacle_center[0], obstacle_center[1], obstacle_center[2], c="y")

# Generate spherical coordinates (u: azimuthal, v: polar)
u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 40)

# Convert to Cartesian coordinates
x = obstacle_center[0] + radii[0] * np.outer(np.cos(u), np.sin(v))
y = obstacle_center[1] + radii[1] * np.outer(np.sin(u), np.sin(v))
z = obstacle_center[2] + radii[2] * np.outer(np.ones_like(u), np.cos(v))

coupling_term = CouplingTermObstacleStatic.from_params(
    center = obstacle_center, 
    axis = radii, 
    coeffs = np.ones(3), 
    A = 1.0
)

for _ in range(5):
    start_y_random = 0.2 + 0.2 * random_state.randn(3)
    dmp.configure(start_y=start_y_random)
    T, Y = dmp.open_loop(coupling_term=coupling_term)
    ax.plot(Y[:, 0], Y[:, 1], Y[:, 2], c="b")
    ax.plot_surface(x, y, z, cmap='viridis', alpha=0.1, edgecolor='none')
    ax.scatter(start_y_random[0], start_y_random[1], start_y_random[2], c="b")
    collisions = np.where(np.linalg.norm(Y-obstacle_center, axis=1) <= np.min(radii))[0]
    ax.scatter(Y[collisions, 0], Y[collisions, 1], Y[collisions, 2], c="r")
ax.set_xlim((-0.2, 1.2))
ax.set_ylim((-0.2, 1.2))
ax.set_zlim((-0.2, 1.2))
plt.show()
