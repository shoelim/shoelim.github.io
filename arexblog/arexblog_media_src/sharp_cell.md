### SharpEuler
SharpEuler [(Gupta et al., 2026)](https://arxiv.org/abs/2605.11547) keeps plain Euler steps but places them where the learned
velocity changes fastest. We use its **official implementation**,
[github.com/aditiii12/SharpEuler](https://github.com/aditiii12/SharpEuler) (pinned to commit `b22a65c`), with the settings of
its README: the profile is the mean norm of the velocity's change per unit time along 1,024 Euler-1000 trajectories, the
signal is that profile to a power $\gamma$, smoothed with $\sigma=1$ (in grid points), and the $N$-step grid is placed at the
quantiles of the resulting density. Sampling is then ordinary Euler on that fixed grid, with exactly $N$ network
evaluations. SharpEuler's code runs time from noise at $t=1$ to data at $t=0$ with $\dot x=-v$; the small wrapper below
converts our field to that convention, so their calibration, grid and integrator are used unchanged.
