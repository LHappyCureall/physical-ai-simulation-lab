"""Independent MuJoCo replay of a planar, 50 ms push on a free 3D box.

Uses compliant, elliptic-cone contact. The same sliding coefficient applies
to both tangential directions. Contact regularization allows slight sink,
lift and creep, so even a stationary box need not have z exactly 0.01 m.
Results are raw simulator states. No planar constraints or distance corrections
are applied, and matching numeric friction does not guarantee matching PhysX.
"""

import mujoco as mj
import numpy as np
from mujoco.rollout import rollout


def _model(mass, mu, hz):
    # MJCF box sizes are half-extents. Set a separate tangential relaxation
    # time to reduce artificial lift during sliding. Keep both times constant
    # across integration rates, with normal time >= 2 steps even at 120 Hz.
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="{1 / hz}" gravity="0 0 -9.81" integrator="Euler"
              solver="Newton" cone="elliptic" impratio="3"/>
      <default>
        <geom friction="{mu} 0 0"/>
      </default>
      <worldbody>
        <geom name="table" type="plane" size="0 0 0.1"/>
        <body pos="0 0 0.01">
          <freejoint/>
          <geom name="block" type="box" size="0.05 0.04 0.01" mass="{mass}"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="table" geom2="block" condim="3" friction="{mu} {mu} 0 0 0"
              solimp="0.9 0.9 0.001" solref="0.016667 1" solreffriction="0.04 1"/>
      </contact>
    </mujoco>""")


def simulate(mass, mu, force, hz=240):
    """Simulate independent rows (kg, coefficient, N) at 120, 240 or 480 Hz.

    Returns world-frame positions (m) and linear velocities (m/s), each
    shaped (n, 3*hz+1, 3). Index 0 is the last state after 0.25 s settling.
    """
    if not isinstance(hz, (int, np.integer)) or hz not in (120, 240, 480):
        raise ValueError("expected 120, 240 or 480 Hz")
    mass, mu, force = (np.asarray(x, dtype=float) for x in (mass, mu, force))
    if not (mass.ndim == 1 and mass.size and mass.shape == mu.shape == force.shape):
        raise ValueError("mass, mu and force must be nonempty vectors of equal length")
    if not np.isfinite([mass, mu, force]).all() or (mass <= 0).any() or (mu < 0).any():
        raise ValueError("inputs must be finite, with mass > 0 and mu >= 0")

    settle, pulse = hz // 4, hz // 20
    shape = (mass.size, 3 * hz + 1, 3)
    xyz, velocity = np.empty(shape), np.empty(shape)
    # Reuse compiled models for repeated conditions, never dynamic states.
    # Chunking bounds the memory for full-state trajectories at high rates.
    for start in range(0, mass.size, 128):
        rows = slice(start, start + 128)
        pairs = list(zip(mass[rows], mu[rows]))
        models = {pair: _model(*pair, hz) for pair in dict.fromkeys(pairs)}
        batch = [models[pair] for pair in pairs]
        ref = batch[0]
        data = [mj.MjData(ref) for _ in range(min(4, len(batch)))]
        spec = mj.mjtState.mjSTATE_FULLPHYSICS
        initial = np.empty(mj.mj_stateSize(ref, spec))
        mj.mj_getState(ref, data[0], initial, spec)
        # First free-joint DOF is world X. The body origin coincides with its
        # COM, so this is a force with zero moment and no imposed velocity.
        controls = np.zeros((len(batch), settle + 3 * hz, ref.nv))
        controls[:, settle:settle + pulse, 0] = force[rows, None]
        states, _ = rollout(batch, data, initial, controls,
                            control_spec=mj.mjtState.mjSTATE_QFRC_APPLIED.value)
        # FULLPHYSICS starts with time, qpos, qvel. A failed rollout may
        # repeat the last state, which must not be scored as a successful stop.
        if not np.isfinite(states).all() or not np.allclose(states[:, -1, 0], 3.25):
            raise RuntimeError("MuJoCo did not complete every trajectory")
        xyz[rows] = states[:, settle - 1:, 1:4]
        velocity[rows] = states[:, settle - 1:, 1 + ref.nq:4 + ref.nq]
    return {"xyz": xyz, "velocity": velocity}
