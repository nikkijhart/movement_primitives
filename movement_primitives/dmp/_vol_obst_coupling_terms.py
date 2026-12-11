"""Use dmp_vol_obst's superquadric obstacles as movement_primitives coupling terms.

Wraps ``dmp.obstacle_superquadric.Obstacle_Static`` (Ginesi et al.) so it can be
passed as ``coupling_term`` to ``movement_primitives.dmp.DMP`` or ``CartesianDMP``.
"""
import numpy as np
from dmp.obstacle_superquadric import Obstacle_Static


class CouplingTermObstacleStatic:
    """Coupling term wrapping an ``Obstacle_Static`` (static volumetric obstacle).

    The obstacle's force -grad U(x) is returned as the coupling acceleration
    ``cdd``. In movement_primitives this enters the transformation system as
    ``ydd = (alpha*(beta*(g - y) - T*yd) + f + cdd) / T**2``, i.e. in the same
    place as Ginesi's external force (which is added before dividing by tau).

    Parameters
    ----------
    obstacle : Obstacle_Static
        The wrapped obstacle (or any object with ``gen_external_force(x)`` and
        ``compute_isopotential(x)``).

    gain : float, optional (default: 1)
        Extra factor applied to the force. Ginesi's demos use K = 1050, while
        movement_primitives defaults to alpha_y * beta_y = 156.25, so gains tuned
        for dmp_vol_obst act roughly 6-7x stronger relative to the DMP here.

    max_acceleration : float, optional (default: None)
        If given, the norm of ``cdd`` is clipped to this value. The potential
        A*exp(-eta*K)/K diverges on the obstacle surface (K -> 0), which can
        make fixed-step integration blow up; clipping keeps it bounded.

    Notes
    -----
    ``CartesianDMP`` hands the same coupling term to both its position and its
    orientation integrator. The orientation call passes a quaternion (shape
    (4,)); this wrapper returns zeros for it, so the obstacle only acts on the
    position.
    """
    def __init__(self, obstacle, gain=1.0, max_acceleration=None):
        self.obstacle = obstacle
        self.gain = gain
        self.max_acceleration = max_acceleration

    @classmethod
    def from_params(cls, gain=1.0, max_acceleration=None, **obstacle_kwargs):
        """Build the wrapped ``Obstacle_Static`` from its constructor arguments
        (center, axis, coeffs, A, eta)."""
        return cls(Obstacle_Static(**obstacle_kwargs), gain, max_acceleration)

    def coupling(self, y, yd=None):
        """Computes coupling term based on current state.

        Parameters
        ----------
        y : array, shape (n_dims,)
            Current position (or quaternion, shape (4,), from CartesianDMP).

        yd : array, shape (n_dims,) or (3,)
            Current velocity. Unused: the static potential depends on position only.

        Returns
        -------
        cd : array, shape (n_dims,)
            Velocity. 0 for this coupling term.

        cdd : array, shape (n_dims,)
            Acceleration.
        """
        y = np.asarray(y)
        if y.shape[-1] == 4 and self.obstacle.n_dim != 4:
            # orientation (quaternion) call from CartesianDMP: no effect
            return np.zeros(3), np.zeros(3)
        if y.shape[-1] != self.obstacle.n_dim:
            raise ValueError(
                f"Position has {y.shape[-1]} dimensions, obstacle has "
                f"{self.obstacle.n_dim}.")
        cdd = self.gain * self.obstacle.gen_external_force(y)
        if self.max_acceleration is not None:
            norm = np.linalg.norm(cdd)
            if norm > self.max_acceleration:
                cdd *= self.max_acceleration / norm
        return np.zeros_like(cdd), cdd


class CouplingTermSum:
    """Sum of several coupling terms (e.g. one per obstacle)."""
    def __init__(self, coupling_terms):
        self.coupling_terms = list(coupling_terms)

    def coupling(self, y, yd=None):
        cd = cdd = 0.0
        for ct in self.coupling_terms:
            cd_i, cdd_i = ct.coupling(y, yd)
            cd, cdd = cd + cd_i, cdd + cdd_i
        return cd, cdd
