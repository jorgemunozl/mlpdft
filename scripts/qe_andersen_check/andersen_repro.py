"""QE pw.x Verlet + Andersen update on independent harmonic oscillators (m = k_B T = 1).

QE (verlet, every step after the first): v = (x - x_old)/dt; with probability 1/nraise
redraw v ~ N(0, kT/m); x_old = x - v*dt; x_new = 2x - x_old + a dt^2.
Fixed variant: a redrawn atom instead gets x_old = x - v*dt + 0.5*a*dt^2, i.e.
x_new = x + v dt + a dt^2/2 (velocity-Verlet step from a resampled v(t)).
Reports the configurational temperature m w^2 <x^2> / k_B (target 1).
"""
import numpy as np

def run(nraise, wdt, fixed, n_osc=20000, steps=40000, burn=10000, seed=0):
    rng = np.random.default_rng(seed)
    dt, w = 1.0, wdt
    x = rng.normal(0, 1 / w, n_osc)
    x_old = x - rng.normal(0, 1, n_osc) * dt
    acc_sum = 0.0
    for n in range(steps):
        a = -w**2 * x
        v = (x - x_old) / dt
        hit = rng.random(n_osc) < 1.0 / nraise
        v = np.where(hit, rng.normal(0, 1, n_osc), v)
        x_old = x - v * dt + (np.where(hit, 0.5 * a * dt**2, 0.0) if fixed else 0.0)
        x_new = 2 * x - x_old + a * dt**2
        x_old, x = x, x_new
        if n >= burn:
            acc_sum += np.mean(x**2)
    return w**2 * acc_sum / (steps - burn)

print("omega*dt  nraise  T_conf/T (QE)  T_conf/T (fixed)")
for wdt in (0.03, 0.1):
    for nraise in (1, 2, 10, 100):
        print(f"{wdt:7.2f}  {nraise:6d}  {run(nraise, wdt, False):13.3f}  {run(nraise, wdt, True):16.3f}")
