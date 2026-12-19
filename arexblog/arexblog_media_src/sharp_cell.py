try:
    import sharpeuler
except ImportError:                                   # official implementation, pinned
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "git+https://github.com/aditiii12/SharpEuler.git@b22a65c"], check=True)
from sharpeuler.core import (collect_dense_trajectories, compute_sharpness_profile,
                             build_adaptive_schedule_from_signal, euler_fm_sample)

class Reversed(nn.Module):
    """Our field v(t, x) (noise at t=0, dx/dt = v) in SharpEuler's convention (noise at t=1, dx/dt = -v(x, t))."""
    def __init__(self, v):
        super().__init__(); self.v = v
        self.anchor = nn.Parameter(torch.zeros(1, device=DEV), requires_grad=False)   # SharpEuler reads dtype from the parameters
    def forward(self, x, t):
        return -self.v(1.0 - float(t[0]), x)

def sharp_profile(v, n_paths=1024, N_dense=1000, seed=5):
    torch.manual_seed(seed)                            # their calibration draws its own noise
    sched, _, vel = collect_dense_trajectories(Reversed(v), n_paths=n_paths, N_dense=N_dense, device=DEV)
    return compute_sharpness_profile(sched, vel)

def sharp_euler(v, x0, N, prof=None, gamma=0.5, sigma=1.0):
    schedule = build_adaptive_schedule_from_signal(prof["t_mid"], prof["accel_norm"] ** gamma, B=N, sigma=sigma)
    return euler_fm_sample(Reversed(v), len(x0), schedule, device=DEV, x1=x0)
