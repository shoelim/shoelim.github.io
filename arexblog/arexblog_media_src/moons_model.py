"""The two-moons network of AREX_Figure2_minimal.ipynb (class and fields copied from the notebook), for the video."""
import math, numpy as np, torch, torch.nn as nn
DEV = "cpu"; TMIN = 1e-3
NULL = 2
class VNet(nn.Module):
    def __init__(self, hid=192, nf=8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(nf)) * math.pi)
        self.emb = nn.Embedding(3, hid)
        self.net = nn.Sequential(nn.Linear(2 + 2 * nf + hid, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, 2))
    def forward(self, t, x, c):
        tf = t[:, None] * self.freqs[None]
        return self.net(torch.cat([x / 10, torch.sin(tf), torch.cos(tf), self.emb(c)], 1))


def field(cls=None, w=1.0):
    """cls=None: unconditional field (null token). Otherwise the CFG field v_u + w (v_c - v_u) for class cls."""
    @torch.no_grad()
    def v(t, x):
        tc = min(max(float(t), TMIN), 1 - TMIN); B = len(x); tt = torch.full((B,), tc, device=DEV)
        if cls is None: return net(tt, x, torch.full((B,), NULL, device=DEV, dtype=torch.long))
        cc = torch.cat([torch.full((B,), cls, device=DEV, dtype=torch.long), torch.full((B,), NULL, device=DEV, dtype=torch.long)])
        o = net(torch.cat([tt, tt]), torch.cat([x, x]), cc); vc, vu = o[:B], o[B:]
        return vu + w * (vc - vu)
    return v

def grid(N): return [i / N * (1 - TMIN) for i in range(N + 1)]        # uniform t, t_0 = 0, t_N = 1 - TMIN
def lam(t): t = min(max(t, TMIN), 1 - TMIN); return math.log(t / (1 - t))  # log-SNR of the linear interpolant, alpha=t, sigma=1-t

net = VNet(); net.load_state_dict(torch.load("/home/claude/fig2/run/net.pt", map_location="cpu")); net.eval()
