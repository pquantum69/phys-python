"""
3D Infinite Spherical Potential Well — Shooting Method (Numerov)
  V(r) = 0   for 0 < r < R
  V(r) = inf for r >= R
Natural units:  hbar = 1,  2m = 1,  R = 1.
Radial equation (u(r) = r * R(r), R = radial part of psi):
    -u''(r) + l(l+1)/r^2 * u(r) = E * u(r),    0 < r < R
    u(0) = 0,  u(R) = 0
Eigenstates are labelled (n, l, m) with  l = 0, 1, ..., n-1
and  m = -l, ..., l.  The (n, l) eigenfunction has exactly
n - l - 1  radial nodes in the open interval (0, R).
We solve for n = 1, 2, 3, 4 and all valid l, then compare to
the analytical result
    E_{n,l} = (z_{n,l} / R)^2
where z_{n,l} is the n-th positive zero of the spherical Bessel
function j_l (the n-th positive root of  j_l(x) = 0).
Method:
  - Numerov's 4th-order scheme for outward integration.
  - Initial conditions:  u(r) ~ r^{l+1}  (regular solution at 0).
  - Scan E, find sign changes of u(R);  each is an eigenvalue.
  - Label each by its node count:  n = n_nodes + l + 1.
  - Refine with brentq to machine precision.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import spherical_jn


# ============================================================================
# 1.  Grid + parameters
# ============================================================================
R       = 1.0
N_STEPS = 2500
R_START = 1.0e-3                       # > 0 to avoid the r = 0 singularity
R_GRID  = np.linspace(R_START, R, N_STEPS + 1)
H       = R_GRID[1] - R_GRID[0]
H2      = H * H
N_MAX   = 4
# ============================================================================
# 2.  Numerov integration of the radial equation
# ============================================================================
def numerov(E, l):
    """
    Integrate  -u'' + l(l+1)/r^2 u = E u  outward with Numerov.
    Returns u(r) on the grid.  Initial conditions are the regular
    solution  u ~ r^{l+1}  near r = 0.
    """
    r = R_GRID
    u = np.zeros_like(r)
    u[0] = r[0] ** (l + 1)
    u[1] = r[1] ** (l + 1)
    for i in range(1, len(r) - 1):
        r2_im1 = r[i-1] * r[i-1]
        r2_i   = r[i]   * r[i]
        r2_ip1 = r[i+1] * r[i+1]
        k_im1  = E - l * (l + 1) / r2_im1
        k_i    = E - l * (l + 1) / r2_i
        k_ip1  = E - l * (l + 1) / r2_ip1
        u[i+1] = (
            (2.0 * u[i]   * (1.0 - 5.0 * H2 * k_i   / 12.0)
             - u[i-1] * (1.0 + H2 * k_im1 / 12.0))
            / (1.0 + H2 * k_ip1 / 12.0)
        )
    return u
def numerov_at_R_vec(E_array, l):
    """
    Vectorised Numerov: integrate for many E at once and return u(R) for each.
    """
    r = R_GRID
    E_array = np.asarray(E_array, dtype=float)
    nE = E_array.size
    u = np.zeros((nE, r.size))
    u[:, 0] = r[0] ** (l + 1)
    u[:, 1] = r[1] ** (l + 1)
    ll1 = l * (l + 1)
    for i in range(1, r.size - 1):
        r2_im1 = r[i-1] * r[i-1]
        r2_i   = r[i]   * r[i]
        r2_ip1 = r[i+1] * r[i+1]
        k_im1  = E_array - ll1 / r2_im1
        k_i    = E_array - ll1 / r2_i
        k_ip1  = E_array - ll1 / r2_ip1
        u[:, i+1] = (
            (2.0 * u[:, i]   * (1.0 - 5.0 * H2 * k_i   / 12.0)
             - u[:, i-1] * (1.0 + H2 * k_im1 / 12.0))
            / (1.0 + H2 * k_ip1 / 12.0)
        )
    return u[:, -1]
def u_at_R(E, l):
    return numerov(E, l)[-1]
def count_nodes(u, skip=20):
    """
    Count sign changes in the INTERIOR of the wave function.
    The first and last `skip` points are excluded so that the boundary
    (where brentq may land u just barely off-zero) is not mistaken
    for an interior node.
    """
    s = np.sign(u)
    s = np.where(s == 0, 1, s)
    interior = s[skip:-skip]
    return int(np.sum(interior[1:] * interior[:-1] < 0))
# ============================================================================
# 3.  Find eigenvalues for a given l by sign-change + node counting
# ============================================================================
def find_eigenvalues(l, n_max=N_MAX):
    """
    Scan E; each sign change of u(R) brackets an eigenvalue.
    Label by n = n_nodes + l + 1; keep only those with 1 <= n <= n_max.
    Uses a vectorised Numerov for the scan (fast) and a scalar one for
    brentq refinement + node counting.
    """
    E_max  = (n_max + 2) ** 2 * np.pi ** 2     # safe upper bound
    E_scan = np.linspace(0.5, E_max, 2000)
    uR      = numerov_at_R_vec(E_scan, l)         # vectorised scan
    signs   = np.sign(uR)
    signs   = np.where(signs == 0, 1, signs)
    flips   = np.where(np.diff(signs) != 0)[0]    # indices of sign changes
    found = []
    for k in flips:
        try:
            E       = brentq(u_at_R, E_scan[k], E_scan[k + 1], args=(l,))
            n_nodes = count_nodes(numerov(E, l))
            n       = n_nodes + l + 1
            if 1 <= n <= n_max:
                found.append((n, l, E, n_nodes))
        except ValueError:
            pass
    return found
# ============================================================================
# 4.  Analytical eigenvalues  E_{n,l} = z^2,  z = n-th root of j_l
# ============================================================================
def analytical_eigenvalue(n, l):
    """
    Returns E_{n,l} in units of hbar^2 / (2 m R^2).
    The (n, l) state has  n - l - 1  radial nodes, so it corresponds
    to the  (n - l)-th  positive zero of j_l.  Hence
        E_{n,l} = (z_{n-l, l} / R)^2 .
    For l = 0 the zeros are  z = k * pi  (since j_0(x) = sin(x)/x),
    so  E = n^2 pi^2.
    """
    k = n - l                                      # which zero of j_l
    if l == 0:
        return (n * np.pi) ** 2
    x    = l + 0.05
    last = spherical_jn(l, x)
    zeros = []
    while len(zeros) < k and x < 500:
        x += 0.05
        cur = spherical_jn(l, x)
        if last * cur < 0:
            zeros.append(brentq(lambda xx: spherical_jn(l, xx), x - 0.05, x))
        last = cur
    if len(zeros) < k:
        return None
    return zeros[k - 1] ** 2
# ============================================================================
# 5.  Solve for n = 1..4
# ============================================================================
print(f" {'n':>2} {'l':>2} {'E (shooting)':>14} {'E (analytical)':>14} "
      f"{'rel.err':>10} {'nodes':>6}")
print(" " + "-" * 58)
results = []
for l in range(0, N_MAX):
    for entry in find_eigenvalues(l):
        n, _, E, nodes = entry
        E_an = analytical_eigenvalue(n, l)
        rel  = abs(E - E_an) / E_an if E_an else float("nan")
        results.append((n, l, E, E_an, rel, nodes))
        print(f" {n:>2} {l:>2} {E:>14.8f} {E_an:>14.8f} {rel:>10.2e} {nodes:>6}")
results.sort(key=lambda r: (r[2], r[0], r[1]))      # sort by energy
# ============================================================================
# 6.  Plot: eigenfunctions
# ============================================================================
n_states = len(results)
ncols    = 2
nrows    = (n_states + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.2 * nrows))
axes = np.atleast_2d(axes).reshape(nrows, ncols)
for idx, (n, l, E, E_an, rel, _) in enumerate(results):
    u = numerov(E, l)
    u = u / np.sqrt(np.trapezoid(u * u, R_GRID))     # normalise to unit L^2
    ax = axes[idx // ncols, idx % ncols]
    ax.plot(R_GRID, u, lw=1.4)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(R, color="r", ls=":", alpha=0.6, label="wall")
    ax.set_xlabel("r / R")
    ax.set_ylabel("u(r)")
    ax.set_title(f"(n, l) = ({n}, {l})    E = {E:.4f}    err = {rel:.1e}")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="upper right")
for idx in range(n_states, nrows * ncols):
    axes[idx // ncols, idx % ncols].axis("off")
plt.suptitle("Eigenfunctions of the 3D infinite spherical well", y=1.0)
plt.tight_layout()
plt.savefig("spherical_well_eigenfunctions.png", dpi=120, bbox_inches="tight")
plt.show()
# ============================================================================
# 7.  Plot: energy spectrum, shooting vs analytical
# ============================================================================
fig, ax = plt.subplots(figsize=(9, 5))
for (n, l, E, E_an, rel, _) in results:
    ax.plot([0, 1], [E, E_an], "o-", lw=1.2)
    ax.annotate(f"({n},{l})", xy=(0, E), xytext=(-3, 0),
                textcoords="offset points", fontsize=8,
                ha="right", va="center")
ax.set_xticks([0, 1])
ax.set_xticklabels(["shooting", "analytical"])
ax.set_ylabel(r"$E$  (in units of $\hbar^2 / 2mR^2$)")
ax.set_title("Energy spectrum: shooting vs analytical")
ax.grid(True, ls=":", alpha=0.5, axis="y")
plt.tight_layout()
plt.savefig("spherical_well_spectrum.png", dpi=120)
plt.show()


