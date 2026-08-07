"""
2D van der Waals magnets — magnon dispersion, FM vs AFM
========================================================

Two monolayer van der Waals magnets on a honeycomb lattice:

  FM case   :  CrI3-like  (Cr^3+, S = 3/2, J > 0, easy-axis D)
  AFM case  :  MnPS3-like (Mn^2+, S = 5/2, J > 0 in the AFM model,
               easy-axis D, 2-sublattice Neel order)

Model (Heisenberg + single-ion anisotropy):

    H =  J  sum_{<i,j>} S_i . S_j   -  D  sum_i (S_i^z)^2

For the FM (J > 0) the magnon dispersion in linear spin-wave theory
(Holstein-Primakoff, T=0) is

    omega_FM(k) = S [ J(0) - J(k) ] + 2 D S

For the AFM (J > 0, bipartite lattice, Neel order) the linear spin-wave
Hamiltonian couples a_k and b_-k on the two sublattices and needs a
Bogoliubov transformation. The single magnon branch is

    omega_AFM(k) = S * sqrt( (z J + 2 D)^2  -  J(k)^2 )

with z = 3 nearest neighbours for honeycomb and

    J(k) = J * sum_delta exp(i k . delta) ,  delta in NN vectors.

Key physical differences (visible in the plot):
  - FM has an anisotropy gap 2DS at Gamma.
  - AFM has a much smaller gap ~ 2S*sqrt(z J D) at Gamma (goes as sqrt(JD)).
  - FM bandwidth ~ z J S; AFM bandwidth is similar in size but the
    band shape is concave (square-root) instead of convex (cosine).

Run
---
    python vdw_magnet_dispersion.py

Outputs
-------
    vdw_magnet_dispersion.png     (FM and AFM, 2x3 comparison)
    vdw_magnet_dispersion_3d.png  (3D views only)
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1.  LATTICE GEOMETRY  (honeycomb, monolayer)
# ============================================================
a = 1.0
a1 = a * np.array([1.0, 0.0])
a2 = a * np.array([0.5, 0.5 * np.sqrt(3.0)])

delta = [
    a * np.array([ 0.0,                  1.0 / np.sqrt(3.0)]),
    a * np.array([ 0.5,                 -0.5 / np.sqrt(3.0)]),
    a * np.array([-0.5,                 -0.5 / np.sqrt(3.0)]),
]

A = np.array([[a1[0], a1[1]],
              [a2[0], a2[1]]])
B = 2.0 * np.pi * np.linalg.inv(A).T
b1, b2 = B[0], B[1]

G  = np.array([0.0, 0.0])
M  = 0.5 * b1
K  = (1.0/3.0) * b1 + (2.0/3.0) * b2
Kp = (2.0/3.0) * b1 + (1.0/3.0) * b2

# ============================================================
# 2.  DISPERSION FUNCTIONS
# ============================================================
def J_of_k(kx, ky, J=1.0):
    """Fourier sum of NN exchange."""
    out = np.zeros_like(np.asarray(kx, dtype=float))
    for d in delta:
        out += np.cos(kx * d[0] + ky * d[1])
    return J * out

def magnon_fm(kx, ky, J=1.0, D=0.0, S=1.0):
    """Acoustic magnon, 2D Heisenberg ferromagnet + easy-axis D."""
    return S * (J_of_k(0.0, 0.0, J) - J_of_k(kx, ky, J)) + 2.0 * D * S

def magnon_afm(kx, ky, J=1.0, D=0.0, S=1.0, z=3):
    """
    Magnon branch, 2D bipartite Heisenberg antiferromagnet with
    easy-axis D, linear spin-wave theory after Bogoliubov transform.

        omega(k) = S * sqrt( (z*J + 2D)^2  -  J(k)^2 )

    J here is the magnitude of the AFM exchange (always positive).
    """
    Ak = z * J + 2.0 * D
    Bk = J_of_k(kx, ky, J=J)
    return S * np.sqrt(np.maximum(Ak * Ak - Bk * Bk, 0.0))

# ============================================================
# 3.  PHYSICAL PARAMETERS
# ============================================================
# FM  (CrI3):  J ~ 2 meV, D ~ 0.15 meV, S = 3/2
J_FM, D_FM, S_FM = 2.0,  0.15, 1.5

# AFM (MnPS3): J ~ 1.5 meV (magnitude), D ~ 0.05 meV, S = 5/2
J_AFM, D_AFM, S_AFM = 1.5,  0.05, 2.5

# ============================================================
# 4.  k-PATH  G - M - K - G
# ============================================================
N_per_seg = 300
path_pts  = [G, M, K, G]
path_lbls = [r'$\Gamma$', 'M', 'K', r'$\Gamma$']

def kpath(pts, n_per=N_per_seg):
    pts = np.asarray(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    ticks = [0.0] + list(np.cumsum(seg))
    x_all, kx_all, ky_all = [], [], []
    for i in range(len(pts) - 1):
        t = np.linspace(0.0, 1.0, n_per, endpoint=False)
        x_all.append(ticks[i] + t * seg[i])
        kx_all.append(pts[i, 0] + t * (pts[i+1, 0] - pts[i, 0]))
        ky_all.append(pts[i, 1] + t * (pts[i+1, 1] - pts[i, 1]))
    return (np.concatenate(x_all),
            np.concatenate(kx_all),
            np.concatenate(ky_all),
            ticks)

x_disp, kx_disp, ky_disp, ticks = kpath(path_pts)

w_fm_1d  = magnon_fm (kx_disp, ky_disp, J=J_FM, D=D_FM, S=S_FM)
w_afm_1d = magnon_afm(kx_disp, ky_disp, J=J_AFM, D=D_AFM, S=S_AFM, z=3)

# ============================================================
# 5.  2D DISPERSION ACROSS THE BRILLOUIN ZONE
# ============================================================
N2 = 400
kmax = 1.05 * np.linalg.norm(b1)
kx2 = np.linspace(-kmax, kmax, N2)
ky2 = np.linspace(-kmax, kmax, N2)
KX, KY = np.meshgrid(kx2, ky2, indexing='ij')

W2_fm  = magnon_fm (KX, KY, J=J_FM, D=D_FM, S=S_FM)
W2_afm = magnon_afm(KX, KY, J=J_AFM, D=D_AFM, S=S_AFM, z=3)

# ============================================================
# 6.  MAGNON DENSITY OF STATES
# ============================================================
def dos(omega_grid, n_bins=250):
    counts, edges = np.histogram(omega_grid.ravel(), bins=n_bins,
                                 range=(0, omega_grid.max() * 1.02),
                                 density=True)
    return 0.5 * (edges[:-1] + edges[1:]), counts

# Common omega axis for fair DOS comparison
omega_max = max(W2_fm.max(), W2_afm.max())
dos_bins  = 250
edges = np.linspace(0, omega_max * 1.02, dos_bins + 1)
centers = 0.5 * (edges[:-1] + edges[1:])

dos_fm_counts,  _ = np.histogram(W2_fm .ravel(), bins=edges, density=True)
dos_afm_counts, _ = np.histogram(W2_afm.ravel(), bins=edges, density=True)

# ============================================================
# 7.  PLOTTING  (2 x 3 comparison)
# ============================================================
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "figure.dpi": 110,
})

fig = plt.figure(figsize=(18, 10))

# ---- (1,1)  FM 1D dispersion ----
ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(x_disp, w_fm_1d, lw=2.2, color='crimson')
ax1.set_xticks(ticks); ax1.set_xticklabels(path_lbls)
ax1.set_xlim(x_disp[0], x_disp[-1])
ax1.set_ylim(0, w_fm_1d.max() * 1.08)
ax1.set_ylabel(r'$\omega(k)$  [meV]')
ax1.set_title('FM (CrI$_3$-like) 1D dispersion\n'
              rf'J={J_FM} meV, D={D_FM} meV, S={S_FM}')
for t in ticks:
    ax1.axvline(t, color='gray', lw=0.5, ls='--', alpha=0.6)
ax1.grid(alpha=0.3)

# ---- (1,2)  AFM 1D dispersion ----
ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(x_disp, w_afm_1d, lw=2.2, color='royalblue')
ax2.set_xticks(ticks); ax2.set_xticklabels(path_lbls)
ax2.set_xlim(x_disp[0], x_disp[-1])
ax2.set_ylim(0, w_afm_1d.max() * 1.08)
ax2.set_ylabel(r'$\omega(k)$  [meV]')
ax2.set_title('AFM (MnPS$_3$-like) 1D dispersion\n'
              rf'J={J_AFM} meV, D={D_AFM} meV, S={S_AFM}')
for t in ticks:
    ax2.axvline(t, color='gray', lw=0.5, ls='--', alpha=0.6)
ax2.grid(alpha=0.3)

# ---- (1,3)  Overlay ----
ax3 = fig.add_subplot(2, 3, 3)
ax3.plot(x_disp, w_fm_1d,  lw=2.2, color='crimson',
         label=f'FM  (gap = 2DS = {2*D_FM*S_FM:.2f} meV)')
ax3.plot(x_disp, w_afm_1d, lw=2.2, color='royalblue',
         label=f'AFM (gap = 2S√(3JD) = {2*S_AFM*np.sqrt(3*J_AFM*D_AFM):.2f} meV)')
ax3.set_xticks(ticks); ax3.set_xticklabels(path_lbls)
ax3.set_xlim(x_disp[0], x_disp[-1])
ax3.set_ylim(0, max(w_fm_1d.max(), w_afm_1d.max()) * 1.05)
ax3.set_ylabel(r'$\omega(k)$  [meV]')
ax3.set_title('Overlay — note gap at $\\Gamma$ and band shape')
for t in ticks:
    ax3.axvline(t, color='gray', lw=0.5, ls='--', alpha=0.6)
ax3.grid(alpha=0.3)
ax3.legend(loc='upper left', fontsize=10)

# ---- (2,1)  FM 2D heatmap ----
ax4 = fig.add_subplot(2, 3, 4)
im4 = ax4.pcolormesh(KX, KY, W2_fm, shading='auto', cmap='magma')
ax4.set_xlabel(r'$k_x$ [1/Å]'); ax4.set_ylabel(r'$k_y$ [1/Å]')
ax4.set_aspect('equal')
ax4.set_title('FM:  $\\omega(k_x, k_y)$')

# BZ hexagon
bz_angle = np.linspace(0, 2*np.pi, 7) + np.pi/6
bz_x = (kmax * 4.0/3.0) * np.cos(bz_angle)
bz_y = (kmax * 4.0/3.0) * np.sin(bz_angle)
for a_ in (ax4,):
    a_.plot(bz_x, bz_y, 'w--', lw=0.9, alpha=0.7)
    a_.plot(0, 0, 'w+', ms=10, mew=1.5)
plt.colorbar(im4, ax=ax4, label='meV')

# ---- (2,2)  AFM 2D heatmap ----
ax5 = fig.add_subplot(2, 3, 5)
im5 = ax5.pcolormesh(KX, KY, W2_afm, shading='auto', cmap='magma')
ax5.set_xlabel(r'$k_x$ [1/Å]'); ax5.set_ylabel(r'$k_y$ [1/Å]')
ax5.set_aspect('equal')
ax5.set_title('AFM:  $\\omega(k_x, k_y)$')
ax5.plot(bz_x, bz_y, 'w--', lw=0.9, alpha=0.7)
ax5.plot(0, 0, 'w+', ms=10, mew=1.5)
plt.colorbar(im5, ax=ax5, label='meV')

# ---- (2,3)  DOS comparison ----
ax6 = fig.add_subplot(2, 3, 6)
ax6.plot(centers, dos_fm_counts,  lw=2, color='crimson',   label='FM')
ax6.plot(centers, dos_afm_counts, lw=2, color='royalblue', label='AFM')
ax6.set_xlabel(r'$\omega$  [meV]')
ax6.set_ylabel('DOS  [a.u.]')
ax6.set_title('Magnon density of states')
ax6.set_xlim(0, omega_max * 1.02)
ax6.set_ylim(bottom=0)
ax6.grid(alpha=0.3)
ax6.legend()

plt.tight_layout()
out_main = 'vdw_magnet_dispersion.png'
plt.savefig(out_main, dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {out_main}")

# ============================================================
# 8.  STANDALONE 3D VIEWS  (one figure, two subplots)
# ============================================================
fig2 = plt.figure(figsize=(13, 5))
axA = fig2.add_subplot(1, 2, 1, projection='3d')
axA.plot_surface(KX, KY, W2_fm, cmap='magma', edgecolor='none', alpha=0.92)
axA.set_title('FM  3D band');  axA.set_xlabel(r'$k_x$'); axA.set_ylabel(r'$k_y$')
axA.set_zlabel(r'$\omega$ [meV]')
axA.view_init(elev=28, azim=-55)

axB = fig2.add_subplot(1, 2, 2, projection='3d')
axB.plot_surface(KX, KY, W2_afm, cmap='magma', edgecolor='none', alpha=0.92)
axB.set_title('AFM 3D band');  axB.set_xlabel(r'$k_x$'); axB.set_ylabel(r'$k_y$')
axB.set_zlabel(r'$\omega$ [meV]')
axB.view_init(elev=28, azim=-55)

plt.tight_layout()
out_3d = 'vdw_magnet_dispersion_3d.png'
plt.savefig(out_3d, dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {out_3d}")

# ============================================================
# 9.  SANITY NUMBERS
# ============================================================
print()
print("----  FM  (CrI3-like)  ----")
print(f"  omega(Gamma) = {magnon_fm (0, 0, J_FM, D_FM, S_FM):.4f} meV    (gap = 2 D S = {2*D_FM*S_FM:.4f})")
print(f"  omega(M)     = {magnon_fm (*M,  J_FM, D_FM, S_FM):.4f} meV")
print(f"  omega(K)     = {magnon_fm (*K,  J_FM, D_FM, S_FM):.4f} meV    (top of band)")
print(f"  bandwidth    ~ 3 J S  = {3*J_FM*S_FM:.4f} meV")

print()
print("----  AFM  (MnPS3-like)  ----")
print(f"  omega(Gamma) = {magnon_afm(0, 0, J_AFM, D_AFM, S_AFM):.4f} meV    (gap ~ 2 S sqrt(3 J D) = {2*S_AFM*np.sqrt(3*J_AFM*D_AFM):.4f})")
print(f"  omega(M)     = {magnon_afm(*M,  J_AFM, D_AFM, S_AFM):.4f} meV")
print(f"  omega(K)     = {magnon_afm(*K,  J_AFM, D_AFM, S_AFM):.4f} meV    (top of band)")
print(f"  bandwidth    ~ 3 J S  = {3*J_AFM*S_AFM:.4f} meV")
