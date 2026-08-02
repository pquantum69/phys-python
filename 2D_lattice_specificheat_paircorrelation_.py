"""
Monte Carlo simulation of the 2D XY model on a square lattice (PBC),
using the Wolff cluster-flip algorithm.

  H = -J Σ_{<ij>} cos(θᵢ - θⱼ) ,    θᵢ ∈ [0, 2π) .

The 2D XY model has a Berezinskii–Kosterlitz–Thouless (BKT) transition at
  T_BKT / J ≈ 0.892,
separating a high-T paramagnetic phase (exponential correlations) from a
low-T quasi-long-range-ordered phase (algebraic correlations).

We measure:
  • energy per site          e(T) = ⟨−2 · (1/N) Σ cos(θᵢ − θⱼ)⟩
  • specific heat            C(T) = (⟨E²⟩ − ⟨E⟩²) / (N T²)
  • isothermal susceptibility χ(T) = β ⟨|M|²⟩ / N
  • pair correlation          G(r) = ⟨cos(θᵢ − θⱼ)⟩_{|i−j|=r}

and compare to
  • high-T series:    e ≈ −2J²/T,  C ≈ 2J²/T²,  χ ≈ T/(2J)
  • low-T limit:      e → −2J
  • BKT critical form: G(r) ~ r^{−η},  with η(T_BKT) = 1/4
"""

import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# 1.  Simulation parameters
# ============================================================================
J      = 1.0                       # coupling
L      = 24                        # lattice linear size (try 16 / 32 / 48)
N      = L * L
T_list = np.linspace(0.2, 2.0, 16) # temperatures to scan
N_EQ   = 1000                      # equilibration cluster flips per T
N_MEAS = 4000                      # measurement cluster flips per T
MAX_R  = L // 2                    # max distance for pair correlation
T_BKT  = 0.892                     # known BKT transition (k_B = 1)


# ============================================================================
# 2.  Wolff cluster-flip algorithm
# ============================================================================
def wolff_flip(spins, beta, rng):
    """
    One Wolff cluster flip.
    Pick a random reflection axis φ, grow a cluster of spins whose
    projection cos(θ − φ) is positive, reflect every spin in the cluster
    about φ.  Detailed balance is satisfied because the bond probability
    of joining is   1 − exp(−2 β J cos(θᵢ−φ) cos(θⱼ−φ)).
    """
    L_ = int(np.sqrt(spins.size))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    seed = rng.integers(spins.size)
    if np.cos(spins[seed] - phi) <= 0.0:
        return 0

    in_cluster = np.zeros(spins.size, dtype=bool)
    in_cluster[seed] = True
    stack = [seed]
    while stack:
        i = stack.pop()
        ix, iy = divmod(i, L_)
        ci = np.cos(spins[i] - phi)
        if ci <= 0:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = ((ix + dx) % L_) * L_ + (iy + dy) % L_
            if in_cluster[j]:
                continue
            cj = np.cos(spins[j] - phi)
            if cj <= 0:
                continue
            p_add = 1.0 - np.exp(-2.0 * beta * J * ci * cj)
            if rng.random() < p_add:
                in_cluster[j] = True
                stack.append(j)

    cluster = np.flatnonzero(in_cluster)
    spins[cluster] = 2.0 * phi - spins[cluster]
    return cluster.size


# ============================================================================
# 3.  Observables
# ============================================================================
def energy_per_site(spins, L_):
    s = spins.reshape(L_, L_)
    Eh = -J * np.sum(np.cos(s - np.roll(s, 1, axis=1)))
    Ev = -J * np.sum(np.cos(s - np.roll(s, 1, axis=0)))
    return (Eh + Ev) / (L_ * L_)


def mag_sq_per_site(spins):
    cx, sx = np.cos(spins).sum(), np.sin(spins).sum()
    return (cx * cx + sx * sx) / spins.size ** 2


def pair_correlation(spins, L_, max_r):
    s = spins.reshape(L_, L_)
    Gsum = np.zeros(max_r)
    Gcnt = np.zeros(max_r)
    for dx in range(L_):
        for dy in range(L_):
            r = int(round(np.sqrt(dx * dx + dy * dy)))
            if 0 < r < max_r:
                rolled = np.roll(np.roll(s, -dy, axis=1), -dx, axis=0)
                Gsum[r] += np.sum(np.cos(s - rolled))
                Gcnt[r] += L_ * L_
    return Gsum / Gcnt


# ============================================================================
# 4.  Run the simulation
# ============================================================================
rng = np.random.default_rng(42)

E_mean, Cv, Chi = [], [], []
G_at_T = {}

print(f"  T      e(T)         C(T)        χ(T)")
print(" " + "-" * 42)
for T in T_list:
    beta = 1.0 / T
    spins = rng.uniform(0.0, 2.0 * np.pi, size=N)

    # thermalise
    for _ in range(N_EQ):
        wolff_flip(spins, beta, rng)

    # measure
    e_acc = e2_acc = m2_acc = 0.0
    for _ in range(N_MEAS):
        wolff_flip(spins, beta, rng)
        e = energy_per_site(spins, L)
        e_acc  += e
        e2_acc += e * e
        m2_acc += mag_sq_per_site(spins)

    e_avg  = e_acc  / N_MEAS
    e2_avg = e2_acc / N_MEAS
    m2_avg = m2_acc / N_MEAS
    cv_T   = (e2_avg - e_avg ** 2) * N / T ** 2
    chi_T  = beta * m2_avg

    E_mean.append(e_avg)
    Cv.append(cv_T)
    Chi.append(chi_T)
    G_at_T[T] = pair_correlation(spins, L, MAX_R)
    print(f"  {T:5.3f}  {e_avg:+.4f}    {cv_T:8.3f}   {chi_T:.4f}")


# ============================================================================
# 5.  Theory curves
# ============================================================================
T_th   = np.linspace(0.1, 3.0, 400)
b_th   = 1.0 / T_th
e_hT   = -2.0 * b_th * J ** 2         # 1st-order high-T expansion
C_hT   =  2.0 * b_th ** 2 * J ** 2
chi_hT =  b_th * T_th / 2.0           # χ ≈ T / (2J) for T ≫ J


# ============================================================================
# 6.  Plot: thermodynamic observables
# ============================================================================
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

ax[0].plot(T_list, E_mean, 'o-', color='steelblue', label='MC (Wolff)')
mask_hT = T_th > 1.3
ax[0].plot(T_th[mask_hT], e_hT[mask_hT], 'r--',
           label=r'high-$T$:  $-2J^2/T$')
ax[0].axhline(-2 * J, color='g', ls=':',
              label=r'$T\!\to\!0$:  $-2J$')
ax[0].axvline(T_BKT, color='k', ls=':', alpha=0.5,
              label=f'$T_{{BKT}}={T_BKT}$')
ax[0].set_xlabel('$T$');  ax[0].set_ylabel('$e$')
ax[0].set_title('Internal energy per site')
ax[0].legend()

ax[1].plot(T_list, Cv, 'o-', color='steelblue', label='MC (Wolff)')
ax[1].plot(T_th[mask_hT], C_hT[mask_hT], 'r--',
           label=r'high-$T$:  $2J^2/T^2$')
ax[1].axvline(T_BKT, color='k', ls=':', alpha=0.5)
ax[1].set_xlabel('$T$');  ax[1].set_ylabel('$C$')
ax[1].set_title('Specific heat (note broad bump near $T_{BKT}$)')
ax[1].legend()

ax[2].semilogy(T_list, Chi, 'o-', color='steelblue', label='MC (Wolff)')
ax[2].plot(T_th[mask_hT], chi_hT[mask_hT], 'r--',
           label=r'high-$T$:  $T/(2J)$')
ax[2].axvline(T_BKT, color='k', ls=':', alpha=0.5)
ax[2].set_xlabel('$T$');  ax[2].set_ylabel(r'$\chi$')
ax[2].set_title('Isothermal susceptibility (log)')
ax[2].legend()

plt.tight_layout()
plt.savefig('xy_thermo.png', dpi=120)
plt.show()

# ============================================================================
# 3.  Observables  -- pair correlation (REFACTORED)
# ============================================================================
def pair_correlation(spins, L_, max_r):
    """
    Returns (rs, Gs) where:
        rs[i] is the distance  r ∈ {1, 2, …, max_r-1}
        Gs[i] = <cos(θᵢ − θⱼ)>_{|i−j| = rs[i]}
    Minimum-image convention; safe to call with max_r = L//2 + 1.
    """
    s = spins.reshape(L_, L_)
    Gsum = np.zeros(max_r)
    Gcnt = np.zeros(max_r)
    half = L_ // 2
    for dx in range(L_):
        for dy in range(L_):
            dx_eff = dx if dx <= half else L_ - dx
            dy_eff = dy if dy <= half else L_ - dy
            r = int(round(np.sqrt(dx_eff * dx_eff + dy_eff * dy_eff)))
            if 0 < r < max_r:
                rolled = np.roll(np.roll(s, -dy, axis=1), -dx, axis=0)
                Gsum[r] += np.sum(np.cos(s - rolled))
                Gcnt[r] += L_ * L_
    rs = np.arange(1, max_r)
    Gs = Gsum[1:] / Gcnt[1:]
    return rs, Gs

rs = None                      # populated on the first call
G_at_T = {}

for T in T_list:
    beta = 1.0 / T
    spins = rng.uniform(0.0, 2.0 * np.pi, size=N)

    for _ in range(N_EQ):
        wolff_flip(spins, beta, rng)

    e_acc = e2_acc = m2_acc = 0.0
    for _ in range(N_MEAS):
        wolff_flip(spins, beta, rng)
        e = energy_per_site(spins, L)
        e_acc  += e
        e2_acc += e * e
        m2_acc += mag_sq_per_site(spins)

    e_avg  = e_acc  / N_MEAS
    e2_avg = e2_acc / N_MEAS
    m2_avg = m2_acc / N_MEAS
    cv_T   = (e2_avg - e_avg ** 2) * N / T ** 2
    chi_T  = beta * m2_avg

    E_mean.append(e_avg)
    Cv.append(cv_T)
    Chi.append(chi_T)

    rs_T, Gs_T = pair_correlation(spins, L, MAX_R)
    if rs is None:
        rs = rs_T                          # remember the r grid once
    G_at_T[T] = Gs_T

    print(f"  {T:5.3f}  {e_avg:+.4f}    {cv_T:8.3f}   {chi_T:.4f}")
# BKT power-law fit
from scipy.optimize import curve_fit

k = int(np.argmin(np.abs(T_list - T_BKT)))
T_sim = T_list[k]
G_bkt = G_at_T[T_sim]

mask = (rs >= 2) & (rs < L // 3)
r_fit, G_fit = rs[mask].astype(float), G_bkt[mask]
power_law = lambda r, A, eta: A * r ** (-eta)
A, eta = curve_fit(power_law, r_fit, G_fit, p0=[1.0, 0.25])[0]

print(f"\nBKT fit at T = {T_sim:.3f}  (T_BKT ≈ {T_BKT:.3f})")
print(f"   G(r) ≈ {A:.3f} · r^(-{eta:.3f})     universal:  η = 1/4 = 0.25")
# ============================================================================
# 7.  Plot: pair correlation function
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 5.5))

for T in T_list[::3]:                                  # every 3rd T
    if T in G_at_T:
        ax.plot(rs, G_at_T[T], 'o-', ms=4, label=f'T = {T:.2f}')

# BKT critical form
r_th = np.linspace(rs[0], rs[-1], 200)
ax.plot(r_th, r_th ** (-0.25), 'k--', lw=1.2, label=r'BKT:  $r^{-1/4}$')

ax.set_xscale('log');  ax.set_yscale('log')
ax.set_xlabel('$r$');  ax.set_ylabel('$G(r)$')
ax.set_title(f'Pair correlation function,  L = {L}')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig('xy_pair_corr.png', dpi=120)
plt.show()