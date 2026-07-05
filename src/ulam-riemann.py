import numpy as np
import mpmath as mp
import plotly.graph_objects as go
import pandas as pd

mp.mp.dps = 25

def spiral_coords(n_max):
    x, y = 0, 0
    dx, dy = 1, 0
    coords = np.zeros((n_max + 1, 2), dtype=np.int64)
    steps = 1
    n = 1
    while n < n_max:
        for _ in range(2):
            for _ in range(steps):
                x += dx; y += dy
                n += 1
                if n > n_max: break
                coords[n] = [x, y]
            if n > n_max: break
            dx, dy = -dy, dx
        steps += 1
    return coords

N = 20000          # how many integers to place on the spiral
K = 20              # how many Riemann zeta zeros to sum (more = sharper fluctuation, slower)

coords = spiral_coords(N)

sieve = np.ones(N + 1, dtype=bool)
sieve[:2] = False
for i in range(2, int(N ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = False
primes_mask = sieve

gammas = np.array([float(mp.zetazero(k).imag) for k in range(1, K + 1)])
r = np.sqrt(0.25 + gammas ** 2)
theta = np.arctan2(gammas, 0.5)

n_vals = np.arange(2, N + 1)
lnx = np.log(n_vals)
sqrtx = np.sqrt(n_vals)

fluct = np.zeros_like(n_vals, dtype=float)
for g, rr, th in zip(gammas, r, theta):
    fluct += (2 * sqrtx / rr) * np.cos(g * lnx - th)

fluct_full = np.zeros(N + 1)
fluct_full[2:] = -fluct

xs, ys, zs = coords[1:, 0], coords[1:, 1], fluct_full[1:]
n_all = np.arange(1, N + 1)
is_prime = primes_mask[1:]

prime_x, prime_y, prime_z = xs[is_prime], ys[is_prime], zs[is_prime]
comp_x, comp_y, comp_z = xs[~is_prime][::3], ys[~is_prime][::3], zs[~is_prime][::3]

fig = go.Figure()
fig.add_trace(go.Scatter3d(
    x=comp_x, y=comp_y, z=comp_z, mode='markers',
    marker=dict(size=1.5, color='lightgray', opacity=0.35),
    name='Composite numbers', hoverinfo='skip'
))
fig.add_trace(go.Scatter3d(
    x=prime_x, y=prime_y, z=prime_z, mode='markers',
    marker=dict(size=2.6, color=prime_z, colorscale='Turbo',
                colorbar=dict(title='Zeta-zero fluctuation'), opacity=0.9),
    name='Primes',
    text=[f'n={n}' for n in n_all[is_prime]],
    hovertemplate='%{text}<br>x=%{x}<br>y=%{y}<br>height=%{z:.3f}<extra></extra>'
))
fig.update_layout(
    title=f'Ulam Spiral lifted by Riemann-zeta explicit-formula fluctuation (K={K} zeros, N={N})',
    scene=dict(xaxis_title='Spiral X', yaxis_title='Spiral Y',
               zaxis_title='Zeta-zero-driven height', aspectmode='data'),
    width=1000, height=800, margin=dict(l=0, r=0, t=60, b=0)
)
fig.write_html('ulam_riemann_3d.html', include_plotlyjs='cdn')

pd.DataFrame({'n': n_all, 'x': xs, 'y': ys, 'is_prime': is_prime, 'zeta_height': zs}).to_csv('ulam_riemann_data.csv', index=False)