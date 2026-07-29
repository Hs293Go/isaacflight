"""Plotting for paper_sim simulation logs."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_results(log, title, save_path=None):
    t = log['t']
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(title)

    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(log['x_p_d'][:, 0], log['x_p_d'][:, 1], log['x_p_d'][:, 2], '--', label='desired', linewidth=3)
    ax1.plot(log['x_p'][:, 0], log['x_p'][:, 1], log['x_p'][:, 2], label='actual')
    ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]'); ax1.set_zlabel('z [m]')
    ax1.set_title('Payload position')
    ax1.legend()

    ax2 = fig.add_subplot(2, 3, 2)
    e_p_norm = np.linalg.norm(log['e_p'], axis=1)
    ax2.plot(t, e_p_norm)
    ax2.set_xlabel('t [s]'); ax2.set_ylabel('|e_p| [m]')
    ax2.set_title('Position tracking error')
    ax2.grid(True)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(t, log['Psi'])
    ax3.set_xlabel('t [s]'); ax3.set_ylabel('Psi')
    ax3.set_title('Payload attitude error Psi (0 = perfect)')
    ax3.grid(True)

    ax4 = fig.add_subplot(2, 3, 4)
    for j in range(log['l'].shape[1]):
        ax4.plot(t, log['l'][:, j], label=f'cable {j+1}')
    ax4.set_xlabel('t [s]'); ax4.set_ylabel('l_j [m]')
    ax4.set_title('Cable lengths')
    ax4.legend(); ax4.grid(True)

    ax5 = fig.add_subplot(2, 3, 5)
    for j in range(log['tau'].shape[1]):
        ax5.plot(t, log['tau'][:, j], label=f'cable {j+1}')
    ax5.set_xlabel('t [s]'); ax5.set_ylabel('tau_j [N]')
    ax5.set_title('Cable tensions (control input)')
    ax5.legend(); ax5.grid(True)

    ax6 = fig.add_subplot(2, 3, 6)
    zeta_r_norm = np.linalg.norm(log['zeta_r'].reshape(len(t), -1), axis=1)
    ax6.plot(t, zeta_r_norm)
    ax6.set_xlabel('t [s]'); ax6.set_ylabel('|zeta_r|')
    ax6.set_title('Cable swing tracking error (all cables)')
    ax6.grid(True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"[plot] saved {save_path}")
    plt.close(fig)
