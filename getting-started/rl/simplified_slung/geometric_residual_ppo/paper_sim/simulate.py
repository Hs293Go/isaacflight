"""RK4 closed-loop simulation driver tying trajectory + controller + dynamics together."""
import numpy as np
from . import dynamics as D
from . import controller as C


def simulate(trajectory_fn, t_max=40.0, dt=0.005, traj_kwargs=None, verbose=True):
    traj_kwargs = traj_kwargs or {}
    state = D.initial_state()
    cstate = C.initial_controller_state()
    n_steps = int(t_max / dt)

    log = {k: [] for k in [
        't', 'x_p', 'x_p_d', 'v_p', 'Psi', 'e_p', 'e_omega', 'e_l',
        'zeta_r', 'tau', 'l', 'r',
    ]}

    t = 0.0
    for i in range(n_steps):
        traj = trajectory_fn(t, **traj_kwargs)
        try:
            u, cstate, info = C.compute_control(state, traj, cstate, dt)
        except np.linalg.LinAlgError:
            print(f"[simulate] controller hit a singular geometry at t={t:.3f}s "
                  f"(step {i}, likely a cable driven past horizontal); stopping early.")
            break

        log['t'].append(t)
        log['x_p'].append(state['x_p'].copy())
        log['x_p_d'].append(traj['x_p_d'].copy())
        log['v_p'].append(state['v_p'].copy())
        log['Psi'].append(float(info['Psi']))
        log['e_p'].append(info['e_p'].copy())
        log['e_omega'].append(info['e_omega'].copy())
        log['e_l'].append(info['e_l'].copy())
        log['zeta_r'].append(info['zeta_r'].copy())
        log['tau'].append(info['tau'].copy())
        log['l'].append(state['l'].copy())
        log['r'].append(state['r'].copy())

        try:
            state = D.rk4_step(state, u, dt, D.deriv)
        except np.linalg.LinAlgError:
            print(f"[simulate] dynamics hit a singular geometry at t={t:.3f}s "
                  f"(step {i}, likely a cable driven past horizontal); stopping early.")
            break
        t += dt

        if not np.all(np.isfinite(state['x_p'])):
            print(f"[simulate] diverged at t={t:.3f}s (step {i}); stopping early.")
            break

        if verbose and i % max(1, n_steps // 10) == 0:
            print(f"[simulate] t={t:6.2f}s  |e_p|={np.linalg.norm(info['e_p']):.4f}  "
                  f"Psi={float(info['Psi']):.4f}  |e_l|={np.linalg.norm(info['e_l']):.4f}")

    for k in log:
        log[k] = np.array(log[k])
    return log
