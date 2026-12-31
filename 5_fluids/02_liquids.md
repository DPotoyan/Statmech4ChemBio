---
kernelspec:
  name: python3
  display_name: Python 3
---

# The Structure of Liquids

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/02_liquids.html)

```{code-cell} python
:tags: [remove-cell]
# synced: style
import numpy as np
import matplotlib.pyplot as plt

TEAL, CARDINAL, GRAY, PURPLE, ORANGE = "#107895", "#C8102E", "#6c757d", "#6a3d9a", "#e07b00"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.frameon": False, "legend.handlelength": 1.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0, "axes.edgecolor": "#495057",
    "axes.prop_cycle": plt.cycler(color=[TEAL, CARDINAL, ORANGE, PURPLE, GRAY]),
    "lines.linewidth": 2.4, "lines.markersize": 6, "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out", "mathtext.fontset": "dejavusans",
})
try:                                                   # crisp 2x PNGs on the website
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("retina")
except Exception:
    pass
```


:::{note} **What you need to know**

- A liquid has no lattice and no small parameter. It is described by its **radial distribution function** $g(r)$: the density of molecules at a distance $r$ from a given molecule, relative to the mean density.
- $g(r)$ shows shells of neighbors that fade within a few diameters. The area under its first peak is the **coordination number**.
- $w(r) = -k_BT\ln g(r)$ is the **potential of mean force**: the reversible work of bringing two molecules together inside the liquid. It is a free energy, with the other molecules averaged out.
- For pair potentials, **energy and pressure are integrals over $g(r)$**. A simulation that measures $g(r)$ has measured the thermodynamics.
- Scattering measures the **structure factor** $S(k)$, the Fourier transform of $g(r)$. Its value at $k = 0$ is the compressibility, which is the variance of the number of molecules in an open volume.
- The structure of a dense liquid is set by the **repulsive cores**. Attraction acts as a nearly uniform background, which is why van der Waals's picture works, and hard spheres alone already freeze.

:::

### A liquid is neither a gas nor a crystal

[Lecture 5.1](01_virial.md) expanded around the ideal gas and found that the expansion stops well short of the liquid. A crystal can be approached from the other side, as a lattice with small vibrations. The liquid has neither starting point: it is as dense as the crystal and as disordered as the gas.

```{code-cell} python
:tags: [hide-input]
from numba import njit

@njit
def pair_u(r2, wca):
    """Pair energy u and virial -r u'(r) at squared distance r2, in units sigma = epsilon = 1."""
    inv6 = 1.0 / (r2 * r2 * r2)
    if wca:                                              # repulsive part only: cut at the minimum and shifted up
        if r2 > 1.2599210498948732:
            return 0.0, 0.0
        return 4.0 * (inv6 * inv6 - inv6) + 1.0, 24.0 * (2.0 * inv6 * inv6 - inv6)
    return 4.0 * (inv6 * inv6 - inv6), 24.0 * (2.0 * inv6 * inv6 - inv6)

@njit
def lj_mc(pos, L, T, n_sweeps, n_equil, max_disp, rc, n_bins, every, wca, seed):
    """Metropolis Monte Carlo of N Lennard-Jones particles in a periodic cube of side L.
    After n_equil sweeps, every `every` sweeps: histogram the pair distances, add up energy and virial, keep the frame."""
    np.random.seed(seed)
    pos = pos.copy()
    N = pos.shape[0]
    rc2, r_max = rc * rc, 0.5 * L
    dr = r_max / n_bins
    hist = np.zeros(n_bins)
    frames = np.zeros(((n_sweeps - n_equil) // every, N, 3))
    e_sum, w_sum, n_samples, n_acc = 0.0, 0.0, 0, 0
    new = np.zeros(3)
    for sweep in range(n_sweeps):
        for _ in range(N):                               # one sweep: N attempted moves
            i = np.random.randint(N)
            for k in range(3):
                new[k] = pos[i, k] + (2.0 * np.random.random() - 1.0) * max_disp
            dE = 0.0
            for j in range(N):
                if j == i:
                    continue
                r2_old, r2_new = 0.0, 0.0
                for k in range(3):
                    d = pos[i, k] - pos[j, k]
                    d -= L * np.round(d / L)             # minimum image: the nearest periodic copy
                    r2_old += d * d
                    d = new[k] - pos[j, k]
                    d -= L * np.round(d / L)
                    r2_new += d * d
                if r2_new < rc2:
                    dE += pair_u(r2_new, wca)[0]
                if r2_old < rc2:
                    dE -= pair_u(r2_old, wca)[0]
            if dE <= 0.0 or np.random.random() < np.exp(-dE / T):
                for k in range(3):
                    pos[i, k] = new[k]
                n_acc += 1
        if sweep >= n_equil and (sweep - n_equil) % every == 0:
            e, w = 0.0, 0.0
            for i in range(N - 1):
                for j in range(i + 1, N):
                    r2 = 0.0
                    for k in range(3):
                        d = pos[i, k] - pos[j, k]
                        d -= L * np.round(d / L)
                        r2 += d * d
                    if r2 < rc2:
                        u, vir = pair_u(r2, wca)
                        e += u
                        w += vir
                    r = np.sqrt(r2)
                    if r < r_max:
                        hist[int(r / dr)] += 1
            frames[n_samples] = pos
            e_sum += e / N
            w_sum += w / N
            n_samples += 1
    return pos, hist, n_samples, n_acc / (n_sweeps * N), e_sum / n_samples, w_sum / n_samples, frames

def fcc(m, n):
    """4 m^3 particles on a face-centered cubic lattice at number density n, and the side of the box."""
    L = (4 * m**3 / n) ** (1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
    return ((cells[:, None, :] + base[None]) * L / m).reshape(-1, 3), L

def simulate(n, T, max_disp, m=4, n_sweeps=1500, n_equil=500, melt=True, wca=False, rc=2.5, dr=0.02, every=5, seed=1):
    """Run the Monte Carlo at density n and temperature T. Returns g(r), energy and pressure, and the saved frames."""
    pos, L = fcc(m, n)
    N = len(pos)
    if melt:                                             # forget the lattice: a short run at high temperature
        pos = lj_mc(pos, L, 3.0, 200, 195, max_disp, rc, 10, every, wca, seed)[0]
    r_max = 0.5 * L
    rc = min(rc, r_max)
    n_bins = int(r_max / dr)
    pos, hist, n_samples, acc, e, w, frames = lj_mc(pos, L, T, n_sweeps, n_equil, max_disp, rc, n_bins, every, wca, seed + 1)
    edges = np.linspace(0, r_max, n_bins + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3)
    g = 2 * hist / (n_samples * N * n * shell)           # pairs counted, over pairs expected in an ideal gas
    return dict(n=n, T=T, L=L, N=N, r=r, g=g, pos=pos % L, acc=acc, u=e, p=n * T + n * w / 3, frames=frames % L, rc=rc)

gas = simulate(0.05, 1.5, 2.0, n_sweeps=6000)
liquid = simulate(0.84, 0.71, 0.12, m=6, n_sweeps=2500)
crystal = simulate(1.00, 0.50, 0.08, m=5, melt=False)
for name, s in (("gas", gas), ("liquid", liquid), ("crystal", crystal)):
    i = np.argmax(s["g"])
    print(f"{name:8s} n = {s['n']:.2f}  T = {s['T']:.2f}  N = {s['N']}  first peak g = {s['g'][i]:.2f} at r = {s['r'][i]:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fl_states
from matplotlib.collections import EllipseCollection

def draw_cut(ax, s, z0, window):
    """The plane z = z0 through the sample: each sphere of diameter sigma that it cuts appears as a disk."""
    pos = s["pos"]
    dz = pos[:, 2] - z0
    dz -= s["L"] * np.round(dz / s["L"])
    cut = np.abs(dz) < 0.5
    d = 2 * np.sqrt(0.25 - dz[cut]**2)                   # diameter of the disk where the plane cuts the sphere
    ax.add_collection(EllipseCollection(widths=d, heights=d, angles=0.0, units="x", offsets=pos[cut][:, :2],
                                        offset_transform=ax.transData, facecolor=TEAL, edgecolor="none"))
    ax.set(xlim=(0, window), ylim=(0, window), aspect="equal", xticks=[], yticks=[])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(GRAY)

fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.16, "wspace": 0.22})
a = crystal["L"] / 5                                     # lattice constant of the crystal
labels = ("gas", "liquid", "crystal")
for k, (s, z0) in enumerate(((gas, 2.0), (liquid, 4.0), (crystal, a + 0.2))):
    draw_cut(axes[0, k], s, z0, 7.9)
    axes[0, k].set_xlabel(f"{labels[k]}: $n\\sigma^3 = {s['n']:g}$, $k_BT/\\varepsilon = {s['T']:g}$", labelpad=6)
    axes[0, k].xaxis.set_label_position("top")
    bx = axes[1, k]
    bx.axhline(1, color=GRAY, lw=1)
    bx.plot(s["r"], s["g"], color=TEAL, lw=2)
    bx.set(xlim=(0, 3.9), ylim=(0, 5.2), xlabel=r"$r/\sigma$")
for mult in (1, np.sqrt(2), np.sqrt(3), 2, np.sqrt(5), np.sqrt(6)):
    axes[1, 2].axvline(mult * a / np.sqrt(2), color=CARDINAL, lw=1, ls="--", zorder=0)
axes[1, 0].set_ylabel("$g(r)$")
plt.show()
```

Fig. Three states of the Lennard-Jones model, from Monte Carlo simulations in three dimensions. Top: a plane cut through each sample. Every molecule is a sphere of diameter $\sigma$ and appears as the disk where the plane cuts it. Bottom: the radial distribution function $g(r)$ of each. Dashed red lines mark the neighbor distances of the perfect lattice.

- **The gas has one feature**: a molecule now and then has one neighbor, at the distance of the well.
- **The liquid is packed almost as tightly as the crystal, and has no long-range order.** Its $g(r)$ has shells of neighbors that fade to 1 within three or four diameters.
- **The crystal keeps its shells across the whole sample.** The peaks sit at the lattice distances, broadened by thermal motion.

The liquid sample is argon near its triple point: $k_BT/\varepsilon = 0.71$ is 85 K and $n\sigma^3 = 0.84$ is 1.41 g/cm$^3$, with the Lennard-Jones parameters of Lecture 5.1. Three questions for this lecture:

- **What is $g(r)$**, and how is it measured in a simulation and in an experiment?
- **How does thermodynamics follow from it**: energy, pressure, compressibility?
- **Which part of the potential sets the structure**, and what does that say about van der Waals and about freezing?

### The radial distribution function

Sit on one molecule and count the others in a thin shell between $r$ and $r + dr$. In an ideal gas the answer is the density times the volume of the shell, $n\,4\pi r^2dr$. The radial distribution function is the factor by which the real fluid differs.

:::{important} **Radial distribution function**

$$
dN(r) = n\,g(r)\,4\pi r^2\,dr
$$

- $dN(r)$: the mean number of molecules between $r$ and $r + dr$ from a given molecule. $n = N/V$: the number density.
- $g(r) = 1$: no correlation, as in an ideal gas and as in any fluid at large $r$.
- $g(r) = 0$ inside the core, where two molecules cannot be.
- At low density $g(r) \to e^{-u(r)/k_BT}$: the Boltzmann factor of a lone pair.
:::

In a simulation $g(r)$ is a histogram. Collect all pair distances over many configurations, count the pairs in each shell, and divide by the count expected for an ideal gas of the same density. The code cell above does this in six lines.

:::{tip} **Going further: $g(r)$ from the configurational distribution**
:class: dropdown

**The probability of a configuration** is $P(\mathbf{r}_1, \dots, \mathbf{r}_N) = e^{-\beta U}/Q_N$, with the configurational integral $Q_N$ of Lecture 5.1.

**Integrate out all molecules but two.** The density of pairs, with one molecule at $\mathbf{r}_1$ and another at $\mathbf{r}_2$, is

$$
n^{(2)}(\mathbf{r}_1, \mathbf{r}_2) = N(N - 1)\int P(\mathbf{r}_1, \dots, \mathbf{r}_N)\,d^3r_3\cdots d^3r_N
$$

The factor $N(N - 1)$ counts the ways to choose which molecule is at $\mathbf{r}_1$ and which at $\mathbf{r}_2$.

**Write it as an average of delta functions** ([Appendix A3](../appendix_a/a3_delta_fourier.md)), which is the form a simulation uses:

$$
n^{(2)}(\mathbf{r}_1, \mathbf{r}_2) = \Big\langle\sum_{i \neq j}\delta(\mathbf{r}_1 - \mathbf{r}_i)\,\delta(\mathbf{r}_2 - \mathbf{r}_j)\Big\rangle
$$

**Use the symmetry of a fluid.** A uniform, isotropic fluid looks the same everywhere and in every direction, so $n^{(2)}$ depends on the distance only. Dividing by its uncorrelated value $n^2$ defines $g$:

$$
n^{(2)}(\mathbf{r}_1, \mathbf{r}_2) = n^2\,g(|\mathbf{r}_1 - \mathbf{r}_2|)
$$

For an ideal gas $P = 1/V^N$ and $n^{(2)} = N(N - 1)/V^2$, so $g = 1 - 1/N$. The same construction with one, three or more molecules kept gives the density $n$ and the higher distribution functions. For pair potentials $g(r)$ is all that thermodynamics needs.
:::

### Reading $g(r)$: shells and coordination

```{code-cell} python
:tags: [hide-input]
# fig: fl_argon
sig_A = 3.405                                            # diameter of argon, angstrom
r, g, n = liquid["r"], liquid["g"], liquid["n"]
dr = r[1] - r[0]
running = np.cumsum(4 * np.pi * n * g * r**2) * dr        # molecules within r of a given one
peak = np.argmax(g)
after = (r > r[peak]) & (r < 1.9)
i_min = np.where(after)[0][np.argmin(g[after])]
coord = running[i_min]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.axhline(1, color=GRAY, lw=1)
ax.fill_between(r[: i_min + 1] * sig_A, g[: i_min + 1], color=ORANGE, alpha=0.3, lw=0)
ax.plot(r * sig_A, g, color=TEAL)
ax.text(4.55, 2.3, "first shell", color=ORANGE)
ax.text(7.0, 1.42, "second", color=TEAL, ha="center")
ax.text(10.2, 1.22, "third", color=TEAL, ha="center")
ax.set(xlabel="distance $r$ (Å)", ylabel="$g(r)$", xlim=(0, 14), ylim=(0, 3.3))

bx.plot(r * sig_A, running, color=TEAL)
bx.plot(r * sig_A, 4 * np.pi * n * r**3 / 3, color=GRAY, lw=1.6, ls="--")
bx.plot([r[i_min] * sig_A], [coord], "o", color=ORANGE, zorder=5)
bx.text(r[i_min] * sig_A + 0.3, coord - 1.5, f"{coord:.1f} neighbors", color=ORANGE, va="top")
bx.text(0.5, 9.5, "uniform\ndensity", color="black", ha="left", va="top", fontsize=11)
bx.set(xlabel="distance $r$ (Å)", ylabel="molecules within $r$", xlim=(0, 10), ylim=(0, 60))
plt.show()

print(f"first peak: g = {g[peak]:.2f} at {r[peak] * sig_A:.2f} A")
print(f"first minimum at {r[i_min] * sig_A:.2f} A, coordination number {coord:.1f}")
```

Fig. Left: $g(r)$ of the simulated liquid, with distances converted to ångströms for argon. The first shell is shaded. Right: the number of molecules within a distance $r$ of a given one (teal) against the count for a uniform density (dashed). The orange point is the first minimum of $g(r)$.

- **The first peak is the shell of nearest neighbors**, just outside the diameter, near the minimum of the pair potential.
- **The first shell holds twelve to thirteen molecules**, against exactly twelve in a close-packed crystal. Locally the liquid is packed like the solid.
- **The shells fade**: the second and third are broad, and beyond 12 Å the liquid is uniform.

The **coordination number** is the area under the first peak,

$$
N_c = 4\pi n\int_0^{r_{\min}}g(r)\,r^2\,dr
$$

Neutron scattering from liquid argon at 85 K finds the first peak at 3.7 Å with a height of 3.05. The simulation has the same two numbers. A model with two parameters, both fixed by the dilute gas in Lecture 5.1, gives the structure of the liquid.

The widget runs the same fluid in two dimensions, where every molecule can be seen. $g(r)$ builds up on the right as the molecules move.

```{anywidget} ../widgets/lj_fluid.mjs
{"T": 1.0, "rho": 0.6, "N": 64}
```

- **Before moving a slider, predict** what it does to the first peak and to the shells behind it.
- **Press dense fluid, then crystal.** The second peak splits when the lattice forms.
- **Press gas.** $g(r)$ falls onto the dashed curve, $e^{-u(r)/k_BT}$.

### The potential of mean force

Turn $g(r)$ into an energy by taking its logarithm.

:::{important} **Potential of mean force**

$$
g(r) = e^{-w(r)/k_BT}, \qquad -\frac{dw}{dr} = \big\langle F(r)\big\rangle
$$

- $w(r)$: the **potential of mean force**, the reversible work of bringing two molecules from far apart to the distance $r$ inside the fluid.
- $\langle F(r)\rangle$: the force on one of them along the line of centers, averaged over all positions of the others.
- $w$ is a free energy: it includes the entropy of the surrounding molecules, and it depends on $T$ and $n$.
- At low density $w(r) \to u(r)$. In a liquid it has a well for each shell and a barrier between shells.
:::

:::{tip} **Going further: the reversible work theorem**
:class: dropdown

**Start from $g$ as an integral.** From the box above, with molecules 1 and 2 held at $\mathbf{r}_1$ and $\mathbf{r}_2$,

$$
g(r_{12}) = \frac{N(N - 1)}{n^2Q_N}\int e^{-\beta U}\,d^3r_3\cdots d^3r_N
$$

**Differentiate the logarithm** with respect to the position of molecule 1. Only $e^{-\beta U}$ depends on it:

$$
\nabla_1\ln g = \frac{\int(-\beta\nabla_1U)\,e^{-\beta U}\,d^3r_3\cdots d^3r_N}{\int e^{-\beta U}\,d^3r_3\cdots d^3r_N} = \beta\,\big\langle\mathbf{F}_1\big\rangle_{r_{12}}
$$

The right side is the force on molecule 1, averaged over the others with the pair held fixed.

**Define $w$ and read the result.** With $w = -k_BT\ln g$,

$$
-\nabla_1w(r_{12}) = \big\langle\mathbf{F}_1\big\rangle_{r_{12}}
$$

**Integrate from infinity**, where $g = 1$ and $w = 0$. Moving the pair slowly, an outside agent works against the mean force:

$$
W_{\rm rev} = -\int_\infty^r\langle F\rangle\,dr' = w(r)
$$

The work done reversibly at constant $T$, $V$ and $N$ is a change of Helmholtz free energy. So $w(r)$ is the free energy of the fluid with the pair constrained to the distance $r$, measured from the pair far apart. This is the first **free energy profile** of the course, $F(\xi) = -k_BT\ln P(\xi)$ with the distance as the coordinate. [Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/) computes such profiles for coordinates of any kind.
:::

```{code-cell} python
:tags: [hide-input]
# fig: fl_pmf
T_iso = 1.5
isotherm = {n: simulate(n, T_iso, d) for n, d in ((0.05, 2.0), (0.2, 0.8), (0.4, 0.4), (0.6, 0.25), (0.8, 0.15))}
isotherm[0.05] = gas
u_lj = lambda x: 4 * (x**-12 - x**-6)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
x = np.linspace(0.85, 3.4, 400)
ax.axhline(1, color=GRAY, lw=1)
bx.axhline(0, color=GRAY, lw=1)
ax.plot(x, np.exp(-u_lj(x) / T_iso), color=CARDINAL, ls="--", lw=1.8, label=r"$e^{-u/k_BT}$")
bx.plot(x, u_lj(x) / T_iso, color=CARDINAL, ls="--", lw=1.8, label=r"$u(r)$")
for n_i, c in ((0.05, ORANGE), (0.4, PURPLE), (0.8, TEAL)):
    s = isotherm[n_i]
    seen = s["g"] > 0                                    # w is infinite where no pair was ever found
    ax.plot(s["r"], s["g"], color=c, lw=2, label=f"$n\\sigma^3 = {n_i}$")
    bx.plot(s["r"][seen], -np.log(s["g"][seen]), color=c, lw=2)
ax.legend(loc="lower center", bbox_to_anchor=(1.15, 1.0), ncol=4, columnspacing=1.2)
ax.set(xlabel=r"$r/\sigma$", ylabel="$g(r)$", xlim=(0.8, 3.4), ylim=(0, 2.6))
bx.set(xlabel=r"$r/\sigma$", ylabel="$w(r)/k_BT$", xlim=(0.8, 3.4), ylim=(-1.1, 1.6))
plt.show()

s = isotherm[0.8]
i = np.argmax(s["g"])
print(f"n = 0.8: first peak g = {s['g'][i]:.2f}, well of w = {-np.log(s['g'][i]):.2f} k_BT; bare well = {-1 / T_iso:.2f} k_BT")
```

Fig. Left: $g(r)$ at $k_BT/\varepsilon = 1.5$ and three densities, with the dilute limit $e^{-u/k_BT}$ (dashed red). Right: the potential of mean force $w(r) = -k_BT\ln g(r)$ of the same three fluids, with the bare pair potential (dashed red).

- **The dilute gas follows the bare potential.** At $n\sigma^3 = 0.05$ a pair is alone, and $w = u$.
- **The dense fluid has a deeper well than the potential provides**, a barrier behind it and a second well. None of these is in $u(r)$.
- **The extra attraction is entropic.** Two molecules in contact leave more room for the others. Hard spheres, with no attraction at all, attract each other in this sense (Problem 4).

For a chemist this is the central use of $g(r)$. The interaction that governs ion pairing, the association of hydrophobic groups or the encounter of two reactants in water is the potential of mean force, not the potential in vacuum. It is what the osmotic second virial coefficient of Lecture 5.1 integrates, and for ions in salt water it is the screened Coulomb potential of Lecture 5.3.

### Thermodynamics from $g(r)$

If the potential energy is a sum over pairs, its average needs only the number of pairs at each distance, and that is $g(r)$.

:::{important} **Energy and pressure equations**

$$
\frac{E}{N} = \frac32k_BT + 2\pi n\int_0^\infty u(r)\,g(r)\,r^2\,dr
$$

$$
p = nk_BT - \frac{2\pi n^2}{3}\int_0^\infty u'(r)\,g(r)\,r^3\,dr
$$

- First terms: the ideal gas. Second terms: the pairs, weighted by $u$ for the energy and by $r\,u'$ for the pressure.
- $2\pi n\,g\,r^2dr$: half the number of neighbors in a shell. The half avoids counting each pair twice.
- Repulsive pairs, $u' < 0$, raise the pressure. Attractive pairs lower it.
- With $g = e^{-u/k_BT}$ the pressure equation returns $B_2$ of Lecture 5.1 (Problem 1).
:::

:::{tip} **Going further: the energy equation**
:class: dropdown

**The kinetic part** is $\tfrac32k_BT$ per molecule, by equipartition, whatever the interactions.

**The potential energy is a sum of $N(N - 1)/2$ identical averages**, one for each pair:

$$
\langle U\rangle = \Big\langle\sum_{i<j}u(r_{ij})\Big\rangle = \frac{N(N - 1)}{2}\,\big\langle u(r_{12})\big\rangle
$$

**Write the average with the pair density.** By the definition of $n^{(2)}$,

$$
\langle U\rangle = \frac12\int\!\!\int u(r_{12})\,n^{(2)}(\mathbf{r}_1, \mathbf{r}_2)\,d^3r_1\,d^3r_2 = \frac{n^2}{2}\,V\int u(r)\,g(r)\,d^3r
$$

One of the two integrals gave the volume, because the integrand depends on the separation only.

**Divide by $N = nV$** and use $d^3r = 4\pi r^2dr$:

$$
\frac{\langle U\rangle}{N} = 2\pi n\int_0^\infty u(r)\,g(r)\,r^2\,dr
$$
:::

:::{tip} **Going further: the pressure equation**
:class: dropdown

**Scale the coordinates by the size of the box.** With $\mathbf{r}_i = L\,\mathbf{s}_i$ and $V = L^3$, the configurational integral becomes

$$
Q_N = V^N\int e^{-\beta U(L\mathbf{s}_1, \dots, L\mathbf{s}_N)}\,d^3s_1\cdots d^3s_N
$$

and the volume now appears in two places: in the prefactor and inside $U$.

**Differentiate.** The pressure is $p = k_BT\,\partial\ln Q_N/\partial V$:

$$
p = \frac{Nk_BT}{V} - \Big\langle\frac{\partial U}{\partial V}\Big\rangle
$$

**Find how $U$ changes with volume.** Every distance grows as $r_{ij} \propto V^{1/3}$, so $\partial r_{ij}/\partial V = r_{ij}/3V$ and

$$
\frac{\partial U}{\partial V} = \frac{1}{3V}\sum_{i<j}r_{ij}\,u'(r_{ij})
$$

**Insert the derivative.** The pressure is the ideal gas value plus an average over pairs:

$$
p = nk_BT - \frac{1}{3V}\Big\langle\sum_{i<j}r_{ij}\,u'(r_{ij})\Big\rangle
$$

The sum $\sum r_{ij}u'(r_{ij})$ is the **virial**. This form is how a simulation measures the pressure, without any wall.

**Average with $g(r)$**, as in the energy equation, with $r\,u'(r)$ in place of $u(r)$:

$$
p = nk_BT - \frac{2\pi n^2}{3}\int_0^\infty u'(r)\,g(r)\,r^3\,dr
$$
:::

The two equations are identities, and a simulation can check them. The code computes the energy and the pressure twice: directly, by summing over all pairs in every configuration, and from the histogram $g(r)$ alone.

```{code-cell} python
:tags: [hide-input]
# fig: fl_thermo
from scipy.integrate import quad

r_du = lambda x: -24 * (2 * x**-12 - x**-6)              # r u'(r)

def from_g(s):
    """Potential energy per particle and pressure from g(r) alone, with the potential cut at the same r_c."""
    r, g, n, dr = s["r"], s["g"], s["n"], s["r"][1] - s["r"][0]
    m = (r < s["rc"]) & (g > 0)
    u = 2 * np.pi * n * np.sum(u_lj(r[m]) * g[m] * r[m]**2) * dr
    p = n * s["T"] - 2 * np.pi * n**2 / 3 * np.sum(r_du(r[m]) * g[m] * r[m]**2) * dr
    return u, p

dens = np.array(sorted(isotherm))
direct = np.array([[isotherm[n]["u"], isotherm[n]["p"]] for n in dens])
via_g = np.array([from_g(isotherm[n]) for n in dens])
B2 = -2 * np.pi * (quad(lambda x: np.expm1(-u_lj(x) / T_iso) * x * x, 0.3, 2.5)[0] - 0.3**3 / 3)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.plot(dens, via_g[:, 0], color=CARDINAL, lw=1.8)
ax.plot(dens, direct[:, 0], "o", color=TEAL, ms=8)
ax.text(0.42, -1.5, "from $g(r)$", color=CARDINAL)
ax.text(0.1, -3.4, "sum over pairs", color=TEAL)
ax.set(xlabel=r"density $n\sigma^3$", ylabel=r"$\langle U\rangle/N\varepsilon$", xlim=(0, 0.87), ylim=(-5.2, 0))

nn = np.linspace(0, 0.34, 50)
bx.axhline(1, color=GRAY, lw=1)
bx.plot(nn, 1 + B2 * nn, color="black", ls="--", lw=1.6)
bx.plot(dens, via_g[:, 1] / (dens * T_iso), color=CARDINAL, lw=1.8)
bx.plot(dens, direct[:, 1] / (dens * T_iso), "o", color=TEAL, ms=8)
bx.text(0.37, 0.2, "$1 + B_2n$", color="black")
bx.text(0.03, 1.08, "ideal gas", color="black", fontsize=11)
bx.set(xlabel=r"density $n\sigma^3$", ylabel="$p/nk_BT$", xlim=(0, 0.87), ylim=(0, 3.5))
plt.show()

print("   n     U/N: pairs   from g      p: pairs   from g")
for n_i, d, v in zip(dens, direct, via_g):
    print(f"  {n_i:4.2f}     {d[0]:7.3f}   {v[0]:7.3f}      {d[1]:6.3f}   {v[1]:6.3f}")
```

Fig. Potential energy per molecule (left) and pressure over the ideal gas value (right) along the isotherm $k_BT/\varepsilon = 1.5$. Teal points: sums over all pairs in every configuration. Red lines: the two integrals over $g(r)$. Dashed black: the second virial coefficient of Lecture 5.1.

- **The two routes agree** to the width of a histogram bin. Once $g(r)$ is known, the configurations are no longer needed.
- **The energy is nearly a straight line in the density.** Each molecule feels an attraction proportional to the number of neighbors: this is van der Waals's $-an$.
- **The pressure first falls below the ideal gas, as $B_2$ says, then rises steeply** when the cores begin to press against each other.

:::{note} **Example: the heat of vaporization of argon**

The simulated liquid at 85 K has a potential energy of $-5.64\,\varepsilon$ per molecule from pairs closer than $2.5\sigma$, and $-0.45\,\varepsilon$ more from pairs beyond, where $g = 1$. Estimate the molar enthalpy of vaporization. For argon $\varepsilon/k_B = 119.8$ K.

**Solution.** The energy per mole of liquid is

$$
U = -6.09\times119.8\ \mathrm{K}\times R = -6.07\ \mathrm{kJ/mol}
$$

The vapor is nearly ideal, with no potential energy. Kinetic energies are equal in the two phases. Vaporization at constant pressure also does the work $p\,\Delta V \approx RT$:

$$
\Delta H_{\rm vap} \approx -U + RT = 6.07 + 0.71 = 6.8\ \mathrm{kJ/mol}
$$

The measured value is 6.4 kJ/mol at the boiling point. The heat of vaporization is the energy stored in the first few shells of $g(r)$.
:::

### Density fluctuations and scattering

There is a third equation of state, and it has no potential in it. In an open volume the number of molecules fluctuates, and [Lecture 3.4](../3_ensembles/npt.md) showed that the variance is the compressibility. The variance of a count is a sum over pairs, so it is an integral over $g(r)$.

:::{important} **Structure factor and compressibility**

$$
S(k) = 1 + n\int\big[g(r) - 1\big]\,e^{-i\mathbf{k}\cdot\mathbf{r}}\,d^3r
$$

$$
S(0) = 1 + n\int\big[g(r) - 1\big]\,d^3r = \frac{\langle\delta N^2\rangle}{\langle N\rangle} = nk_BT\,\kappa_T
$$

- $S(k)$: the **structure factor**, the quantity that X-ray and neutron scattering measure. $k = (4\pi/\lambda)\sin(\theta/2)$ for wavelength $\lambda$ and scattering angle $\theta$.
- $S = 1$ for an ideal gas. A peak at $k \approx 2\pi/\sigma$ is the spacing of the shells.
- $\kappa_T$: the isothermal compressibility. $\langle\delta N^2\rangle$: the variance of the number in an open volume.
- The **compressibility equation** holds for any potential, pairwise or not.
:::

:::{tip} **Going further: the compressibility equation**
:class: dropdown

**Count pairs in an open volume $V$.** Integrating the pair density over both positions gives the mean number of ordered pairs:

$$
\big\langle N(N - 1)\big\rangle = \int\!\!\int n^{(2)}\,d^3r_1\,d^3r_2 = n^2V\int g(r)\,d^3r
$$

**Form the variance.** With $\langle N\rangle = nV$ and $\langle N^2\rangle = \langle N(N - 1)\rangle + \langle N\rangle$,

$$
\langle N^2\rangle - \langle N\rangle^2 = \langle N\rangle + n^2V\int g(r)\,d^3r - n^2V^2
$$

The last term is $n^2V\int d^3r$, so it joins the integral:

$$
\langle\delta N^2\rangle = \langle N\rangle + n^2V\int\big[g(r) - 1\big]\,d^3r
$$

**Divide by the mean.**

$$
\frac{\langle\delta N^2\rangle}{\langle N\rangle} = 1 + n\int\big[g(r) - 1\big]\,d^3r
$$

An ideal gas has $g = 1$ and Poisson statistics, variance equal to the mean. Correlations change the variance: a deficit of neighbors, $g < 1$, makes the count more regular.

**Use the result of Lecture 3.4**, where the grand partition function gave $\langle\delta N^2\rangle/\langle N\rangle = nk_BT\kappa_T$. The two expressions for the same variance are the compressibility equation. In the language of large deviations, the density in a subvolume has a Gaussian rate function whose curvature is $1/S(0)$.
:::

:::{tip} **Going further: what a scattering experiment measures**
:class: dropdown

**Each molecule scatters a wave** whose phase depends on its position. With $\mathbf{k}$ the change of the wave vector, the amplitude at the detector is a sum of phase factors:

$$
A(\mathbf{k}) \propto \sum_{j=1}^{N}e^{-i\mathbf{k}\cdot\mathbf{r}_j}
$$

**The detector measures intensity**, the squared modulus, averaged over the motion of the liquid:

$$
I(\mathbf{k}) \propto \Big\langle\Big|\sum_je^{-i\mathbf{k}\cdot\mathbf{r}_j}\Big|^2\Big\rangle = N\,S(\mathbf{k}), \qquad S(\mathbf{k}) = \frac1N\Big\langle\sum_{j,l}e^{-i\mathbf{k}\cdot(\mathbf{r}_j - \mathbf{r}_l)}\Big\rangle
$$

**Separate the terms.** The $N$ terms with $j = l$ give 1. The others are an average over pairs, which is the pair density:

$$
S(\mathbf{k}) = 1 + n\int g(r)\,e^{-i\mathbf{k}\cdot\mathbf{r}}\,d^3r
$$

**Subtract the uniform part.** The Fourier transform of the constant 1 is a delta function at $\mathbf{k} = 0$, the unscattered beam. Removing it leaves the formula of the box, with $g - 1$. For an isotropic liquid the angles can be integrated:

$$
S(k) = 1 + 4\pi n\int_0^\infty\big[g(r) - 1\big]\,\frac{\sin kr}{kr}\,r^2\,dr
$$

The experiment measures $S(k)$, and $g(r)$ is obtained from it by the inverse transform ([Appendix A3](../appendix_a/a3_delta_fourier.md)).
:::

```{code-cell} python
:tags: [hide-input]
# fig: fl_sk
def structure_factor(s, k_max=9.0, n_vec=1500, dk=0.2, seed=0):
    """S(k) from the saved frames, on wave vectors 2 pi (i, j, l)/L that fit the periodic box, in bins of width dk."""
    L, frames = s["L"], s["frames"][::2]
    m_max = int(k_max * L / (2 * np.pi))
    grid = np.arange(-m_max, m_max + 1)
    vec = np.array([(i, j, l) for i in grid for j in grid for l in grid if 0 < i * i + j * j + l * l <= m_max**2])
    vec = vec[(vec[:, 0] > 0) | ((vec[:, 0] == 0) & ((vec[:, 1] > 0) | ((vec[:, 1] == 0) & (vec[:, 2] > 0))))]
    m2 = (vec**2).sum(1)
    low = m2 <= 6                                        # keep every small wave vector, sample the rest
    rest = np.where(~low)[0]
    keep = np.random.default_rng(seed).choice(rest, min(n_vec, len(rest)), replace=False)
    vec = np.vstack([vec[low], vec[keep]])
    k = 2 * np.pi / L * vec
    sk = np.zeros(len(k))
    for f in frames:
        phase = f @ k.T
        sk += np.cos(phase).sum(0)**2 + np.sin(phase).sum(0)**2
    sk /= len(frames) * s["N"]
    kn = np.linalg.norm(k, axis=1)
    b = (kn / dk).astype(int)
    kb = np.array([kn[b == i].mean() for i in np.unique(b)])
    sb = np.array([sk[b == i].mean() for i in np.unique(b)])
    return kb, sb

def sk_from_g(s, k):
    """S(k) as the Fourier transform of g(r) - 1, cut at half the box."""
    r, g, dr = s["r"], s["g"], s["r"][1] - s["r"][0]
    return np.array([1 + 4 * np.pi * s["n"] * np.sum((g - 1) * np.sinc(q * r / np.pi) * r**2) * dr for q in k])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
k_liq, s_liq = structure_factor(liquid)
kk = np.linspace(2.5, 16, 300)
ax.axhline(1, color=GRAY, lw=1)
ax.plot(kk, sk_from_g(liquid, kk), color=CARDINAL, lw=1.8)
ax.plot(k_liq, s_liq, "o", color=TEAL, ms=4)
ax.text(7.9, 2.3, "from the positions", color=TEAL)
ax.text(7.9, 1.95, "from $g(r)$", color=CARDINAL)
ax.set(xlabel=r"$k\sigma$", ylabel="$S(k)$", xlim=(0, 16), ylim=(0, 3.1))

bx.axhline(1, color=GRAY, lw=1)
small = {}
for n_i, c in ((0.05, ORANGE), (0.4, PURPLE), (0.8, TEAL)):
    k_i, s_i = structure_factor(isotherm[n_i])
    bx.plot(k_i, s_i, "o-", color=c, ms=3.5, lw=1.4, label=f"$n\\sigma^3 = {n_i}$")
    small[n_i] = s_i[0]
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handlelength=1.4)
bx.set(xlabel=r"$k\sigma$", ylabel="$S(k)$", xlim=(0, 10), ylim=(0, 2.5))
plt.show()

print(f"liquid: S = {s_liq[0]:.3f} at the smallest k, peak {s_liq.max():.2f} at k = {k_liq[np.argmax(s_liq)]:.2f}")
print("T = 1.5, S at the smallest k: " + ", ".join(f"n = {n_i}: {v:.2f}" for n_i, v in small.items()))
```

Fig. Left: the structure factor of the simulated liquid near the triple point, computed from the positions (teal points) and as the Fourier transform of $g(r)$ (red line). Right: $S(k)$ at $k_BT/\varepsilon = 1.5$ for the three densities of the earlier figure.

- **The main peak sits at $k\sigma \approx 6.8$**, close to $2\pi$ divided by the spacing of the shells. It is the fingerprint of short-range order in a scattering pattern. The two routes agree; the small ripples in the red line come from cutting $g(r)$ at half the box.
- **A dense liquid has $S(0) \approx 0.05$**: its density fluctuates twenty times less than that of an ideal gas with the same number of molecules, and it is twenty times harder to compress.
- **At the two lower densities $S$ turns up toward small $k$.** The fluid is not far above its critical point, where $\kappa_T$ and $S(0)$ diverge and the fluid scatters light strongly. This is critical opalescence, the fluid counterpart of the diverging susceptibility of [Lecture 4.1](../4_ising/00_phase_transitions.md).

### What sets the structure: the repulsive core

The dense liquid of the first figure and a dense fluid of billiard balls look alike. How much of the structure of a liquid is due to the attraction at all? A direct test is to remove it: cut the Lennard-Jones potential at its minimum, shift it up to zero there, and keep only the repulsive part.

```{code-cell} python
:tags: [hide-input]
# fig: fl_wca
repulsive = simulate(0.84, 0.71, 0.12, m=5, wca=True)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
x = np.linspace(0.9, 2.6, 400)
x_min = 2**(1 / 6)
ax.axhline(0, color=GRAY, lw=1)
ax.plot(x, u_lj(x), color=TEAL)
ax.plot(x, np.where(x < x_min, u_lj(x) + 1, 0), color=ORANGE, ls="--")
ax.text(1.42, -0.78, "Lennard-Jones", color=TEAL)
ax.text(1.2, 0.75, "repulsive part", color=ORANGE)
ax.set(xlabel=r"$r/\sigma$", ylabel=r"$u(r)/\varepsilon$", xlim=(0.9, 2.6), ylim=(-1.2, 2))

bx.axhline(1, color=GRAY, lw=1)
bx.plot(liquid["r"], liquid["g"], color=TEAL)
bx.plot(repulsive["r"], repulsive["g"], color=ORANGE, ls="--")
bx.set(xlabel=r"$r/\sigma$", ylabel="$g(r)$", xlim=(0.8, 4), ylim=(0, 3.3))
plt.show()

print(f"full potential:  first peak g = {liquid['g'].max():.2f},  p = {liquid['p']:6.2f},  U/N = {liquid['u']:.2f}")
print(f"repulsive part:  first peak g = {repulsive['g'].max():.2f},  p = {repulsive['p']:6.2f},  U/N = {repulsive['u']:.2f}")
```

Fig. Left: the Lennard-Jones potential (teal) and its repulsive part alone (dashed orange). Right: $g(r)$ of the two fluids at the density and temperature of liquid argon.

- **The two structures are nearly the same.** Removing the attraction changes the pressure and the energy enormously, and $g(r)$ hardly at all.
- **In a dense liquid the attractive forces cancel.** A molecule is pulled by twelve neighbors from all sides, and the net force is small. The attraction lowers the energy of every configuration by about the same amount.
- **The repulsion decides where the molecules can be**, and that is geometry: the packing of spheres.

This is what makes van der Waals's idea work, and it shows how to improve it. Take the repulsive fluid as the reference system and add the attraction as an average.

:::{important} **A liquid as a perturbed hard-sphere fluid**

$$
F \approx F_{\rm ref} + \frac{Nn}{2}\int u_{\rm att}(r)\,g_{\rm ref}(r)\,d^3r
$$

- $F_{\rm ref}$, $g_{\rm ref}$: free energy and structure of the fluid with repulsion only, in practice hard spheres.
- $u_{\rm att}$: the attractive part of the potential. The second term is its average in the reference fluid.
- With $g_{\rm ref} = 1$ outside the core the second term is $-aNn$: the van der Waals attraction of Lecture 5.1.
- It is an upper bound on $F$, by the Gibbs-Bogoliubov inequality of [Lecture 4.4](../4_ising/03_MF.md).
:::

Van der Waals's equation fails in its numbers for two reasons that are now visible. Its reference system was a crude model of hard spheres, $1/(1 - bn)$ where the hard-sphere fluid follows Carnahan-Starling. And it took $g = 1$ where the liquid has shells. With an accurate hard-sphere reference and its $g(r)$, the same one-line theory gives the properties of simple liquids to a few percent.

### Freezing: order from entropy

If repulsion sets the structure, hard spheres should show the main structural event in a fluid: freezing. They do. Simulations by Alder and Wainwright in 1957 found that a fluid of hard spheres crystallizes when it is compressed, with no attraction to hold the crystal together. Freezing begins when the spheres fill 49.4% of the volume.

The energy plays no part, since a hard-sphere configuration either has zero energy or is forbidden. The free energy is $-TS$, so the crystal must have the **higher entropy**. In the dense fluid the spheres are jammed against their neighbors and have little room to move. On a lattice each sphere has a cage of its own. Giving up the freedom to be anywhere buys more room to rattle.

```{code-cell} python
:tags: [hide-input]
# fig: fl_freeze
from scipy.optimize import fsolve

eta_of = lambda n: np.pi * n / 6                         # packing fraction at density n, with sigma = 1
f_fluid = lambda n: np.log(n) - 1 + (4 * eta_of(n) - 3 * eta_of(n)**2) / (1 - eta_of(n))**2     # Carnahan-Starling
f_solid = lambda n: -np.log(4 * np.sqrt(2) * ((np.sqrt(2) / n)**(1 / 3) - 1)**3)                # cell model
pressure = lambda f, n, h=1e-6: n * n * (f(n + h) - f(n - h)) / (2 * h)                         # p/k_BT = n^2 df/dn
mu = lambda f, n: f(n) + pressure(f, n) / n

n_f, n_s = fsolve(lambda x: [pressure(f_fluid, x[0]) - pressure(f_solid, x[1]), mu(f_fluid, x[0]) - mu(f_solid, x[1])], [0.94, 1.04])
p_co = pressure(f_fluid, n_f)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
nf, ns = np.linspace(0.5, 1.08, 200), np.linspace(0.99, 1.2, 200)
ax.plot(eta_of(nf), pressure(f_fluid, nf), color=GRAY, lw=1)
ax.plot(eta_of(ns), pressure(f_solid, ns), color=GRAY, lw=1)
ax.plot(eta_of(nf[nf <= n_f]), pressure(f_fluid, nf[nf <= n_f]), color=TEAL)
ax.plot(eta_of(ns[ns >= n_s]), pressure(f_solid, ns[ns >= n_s]), color=PURPLE)
ax.plot([eta_of(n_f), eta_of(n_s)], [p_co, p_co], color=CARDINAL)
ax.text(0.37, 8.6, "fluid", color=TEAL)
ax.text(0.607, 15, "crystal", color=PURPLE)
ax.text(0.612, 8.6, "coexistence", color=CARDINAL, ha="center")
ax.set(xlabel=r"packing fraction $\eta$", ylabel=r"$p\sigma^3/k_BT$", xlim=(0.3, 0.69), ylim=(0, 25))

pp = np.linspace(6, 18, 200)                             # the two chemical potentials at the same pressure
mu_f = np.interp(pp, pressure(f_fluid, nf), mu(f_fluid, nf))
n_wide = np.linspace(0.9, 1.25, 400)
mu_s = np.interp(pp, pressure(f_solid, n_wide), mu(f_solid, n_wide))
bx.axhline(0, color=GRAY, lw=1)
bx.plot(pp, mu_s - mu_f, color=PURPLE)
bx.plot([p_co], [0], "o", color=CARDINAL, zorder=5)
bx.text(6.3, 0.07, "fluid stable", color=TEAL)
bx.text(17.8, -0.12, "crystal stable", color=PURPLE, ha="right")
bx.set(xlabel=r"$p\sigma^3/k_BT$", ylabel=r"$(\mu_{\rm crystal} - \mu_{\rm fluid})/k_BT$", xlim=(6, 18), ylim=(-0.6, 0.6))
plt.show()

print("             eta fluid   eta crystal   p sigma^3/k_BT")
print(f"cell model     {eta_of(n_f):.3f}       {eta_of(n_s):.3f}          {p_co:.1f}")
print("simulation     0.494       0.545          11.6")
```

Fig. Freezing of hard spheres from two simple free energies: Carnahan-Starling for the fluid (teal) and a cell model for the crystal (purple). Left: pressure against packing fraction, with the coexistence pressure (red). Thin gray lines continue each branch where it is metastable. Right: the chemical potential of the crystal minus that of the fluid at the same pressure.

- **The phase with the lower chemical potential is the stable one.** The difference changes sign at $p\sigma^3/k_BT = 11.6$. Below it the fluid wins, above it the crystal.
- **At the crossing the density jumps by about 10%**: a first-order transition, between two branches that are not connected by any loop.
- **Temperature enters only as the unit of pressure.** Hard spheres freeze by compression at any temperature. In real liquids attraction supplies the compression.

:::{tip} **Going further: a cell model for the hard-sphere crystal**
:class: dropdown

**Hold the neighbors on their lattice sites** and ask where the central sphere can be. In a face-centered cubic crystal with nearest-neighbor distance $a$, the density is $n = \sqrt2/a^3$. The center of the sphere may move toward a neighbor by $a - \sigma$ before the two touch.

**Find the free volume.** With the curved boundaries replaced by planes, the twelve neighbors bound a small copy of the Wigner-Seitz cell, a rhombic dodecahedron. The full cell has faces at $a/2$ and volume $a^3/\sqrt2$. The cage has faces at $a - \sigma$:

$$
v_f = \frac{a^3}{\sqrt2}\Big[\frac{2(a - \sigma)}{a}\Big]^3 = 4\sqrt2\,(a - \sigma)^3
$$

**Write the partition function.** Each sphere moves independently in its own cage, and the spheres are distinguished by their sites, so there is no $N!$:

$$
Z_N = \Big(\frac{v_f}{\lambda^3}\Big)^N, \qquad \frac{F}{Nk_BT} = -\ln\frac{4\sqrt2\,(a - \sigma)^3}{\lambda^3}
$$

**Differentiate for the pressure.** With $a \propto n^{-1/3}$,

$$
\frac{p}{nk_BT} = \frac{a}{a - \sigma} = \frac{1}{1 - (n/n_{\rm cp})^{1/3}}
$$

where $n_{\rm cp} = \sqrt2/\sigma^3$ is close packing. The pressure diverges there, as it must.

**Equate pressure and chemical potential** with those of the Carnahan-Starling fluid. The result is the figure: freezing at $\eta = 0.49$ and melting at $\eta = 0.56$, against 0.494 and 0.545 in simulations. The agreement is better than a model this simple deserves, since it neglects the correlated motion of neighbors. What it gets right is the reason for freezing: near close packing the cage of the crystal is larger than the room left in the fluid.
:::

:::{note} **Example: where does argon freeze?**

Treat liquid argon at 84 K as hard spheres. The repulsive part of the Lennard-Jones potential reaches out to the minimum at $1.12\sigma$, and matching it to a hard sphere gives the diameter $d = 1.03\sigma = 3.50$ Å. At which mass density does the fluid begin to freeze?

**Solution.** Freezing begins at $\eta = 0.494$, which is $nd^3 = 6\eta/\pi = 0.943$:

$$
n = \frac{0.943}{(3.50\times10^{-8}\ \mathrm{cm})^3} = 2.20\times10^{22}\ \mathrm{cm^{-3}}
$$

$$
\rho = \frac{2.20\times10^{22}\times39.95\ \mathrm{g/mol}}{6.022\times10^{23}\ \mathrm{mol^{-1}}} = 1.46\ \mathrm{g/cm^3}
$$

Liquid argon at its triple point has 1.42 g/cm$^3$. The liquid that coexists with the crystal is a hard-sphere fluid on the point of freezing. The attraction does not pick the structure. It supplies the pressure, $11.6\,k_BT/d^3 \approx 3000$ bar, that the hard spheres would need from outside.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - radial distribution
  - $dN = n\,g(r)\,4\pi r^2dr$
  - neighbors at distance $r$, relative to a uniform fluid
* - mean force
  - $g(r) = e^{-w(r)/k_BT}$
  - the free energy of a pair inside the fluid
* - energy and pressure
  - $\frac{E}{N} = \frac32k_BT + 2\pi n\int u\,g\,r^2dr$
  - for pair potentials, $g(r)$ carries the thermodynamics
* - scattering
  - $S(k) = 1 + n\int[g - 1]\,e^{-i\mathbf{k}\cdot\mathbf{r}}d^3r$
  - experiments measure the Fourier transform of $g(r)$
* - compressibility
  - $S(0) = \langle\delta N^2\rangle/\langle N\rangle = nk_BT\kappa_T$
  - number fluctuations, with no potential in sight
* - perturbation theory
  - $F \approx F_{\rm ref} + \frac{Nn}{2}\int u_{\rm att}\,g_{\rm ref}\,d^3r$
  - repulsion sets the structure, attraction is a background
:::

Further reading: D. Chandler, *Introduction to Modern Statistical Mechanics*, chapter 7; J.-P. Hansen and I. R. McDonald, *Theory of Simple Liquids*, chapters 2 and 5; U. Schwarz, *Theoretical Statistical Physics*, sections 7.4 and 7.5. The neutron data for argon are from J. L. Yarnell and coworkers, Phys. Rev. A 7, 2130 (1973). The role of the repulsive forces is from J. D. Weeks, D. Chandler and H. C. Andersen, J. Chem. Phys. 54, 5237 (1971).

Lecture 5.3 adds charge. Between ions the potential is long-ranged, the virial coefficients of Lecture 5.1 diverge, and the potential of mean force becomes the screened potential of Debye and Hückel.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The dilute limit

(a) Argue that $g(r) \to e^{-u(r)/k_BT}$ as $n \to 0$. (b) Put this into the pressure equation and recover the second virial coefficient of Lecture 5.1. (c) What does the energy equation give in the same limit?

:::{admonition} **Solution**
:class: dropdown solution

(a) In the integral for $g(r_{12})$, write $U = u(r_{12}) + U'$, where $U'$ holds every term that involves molecules 3 to $N$. At low density those molecules are almost never near the pair, so the integral over their positions is the same with the pair present or absent, and it cancels against $Q_N$. What is left is $e^{-\beta u(r_{12})}$.

(b) With $g = e^{-\beta u}$, note that $u'\,e^{-\beta u} = -k_BT\,\frac{d}{dr}\big(e^{-\beta u} - 1\big)$. Integrate by parts; the boundary terms vanish because $e^{-\beta u} - 1$ falls off faster than $r^{-3}$:

$$
\int_0^\infty u'\,e^{-\beta u}\,r^3\,dr = 3k_BT\int_0^\infty\big(e^{-\beta u} - 1\big)\,r^2\,dr
$$

Then

$$
p = nk_BT - 2\pi n^2k_BT\int_0^\infty\big(e^{-\beta u} - 1\big)\,r^2\,dr = nk_BT\,(1 + B_2n)
$$

(c) $\langle U\rangle/N = 2\pi n\int u\,e^{-\beta u}r^2dr$. This equals $-nk_BT^2\,dB_2/dT$, as it must: the energy is the temperature derivative of the free energy $Nk_BT\,B_2n$.
:::

#### Problem 2: The pressure of hard spheres from contact

For hard spheres $u'(r)$ is infinite at $r = \sigma$ and the pressure equation seems useless. (a) Write $g(r) = e^{-\beta u(r)}y(r)$, where $y(r)$ is continuous at $\sigma$, and show that $p/nk_BT = 1 + 4\eta\,g(\sigma^+)$, with $g(\sigma^+)$ the value at contact. (b) Use the Carnahan-Starling equation to find $g(\sigma^+)$ as a function of $\eta$, and evaluate it at $\eta = 0.1$ and $0.45$.

:::{admonition} **Solution**
:class: dropdown solution

(a) As in Problem 1, $u'\,e^{-\beta u} = -k_BT\,\frac{d}{dr}e^{-\beta u}$. For hard spheres $e^{-\beta u}$ is a step from 0 to 1 at $\sigma$, and its derivative is a delta function there:

$$
\int_0^\infty u'\,g\,r^3\,dr = -k_BT\int_0^\infty\delta(r - \sigma)\,y(r)\,r^3\,dr = -k_BT\,\sigma^3\,y(\sigma)
$$

Since $y(\sigma) = g(\sigma^+)$,

$$
\frac{p}{nk_BT} = 1 + \frac{2\pi n\sigma^3}{3}\,g(\sigma^+) = 1 + 4\eta\,g(\sigma^+)
$$

The pressure of hard spheres is the rate of collisions, and that is set by the density of pairs at contact.

(b) Setting this equal to $(1 + \eta + \eta^2 - \eta^3)/(1 - \eta)^3$ and solving,

$$
g(\sigma^+) = \frac{1 - \eta/2}{(1 - \eta)^3}
$$

At $\eta = 0.1$ this is 1.30, and at $\eta = 0.45$ it is 4.66. In the dilute limit $g(\sigma^+) \to 1$ and $p/nk_BT \to 1 + 4\eta = 1 + bn$.
:::

#### Problem 3: Structure factors of an ideal gas and of a crystal

Use $S(\mathbf{k}) = \frac1N\langle|\sum_je^{-i\mathbf{k}\cdot\mathbf{r}_j}|^2\rangle$. (a) Show that $S = 1$ for an ideal gas at every $\mathbf{k} \neq 0$. (b) For a perfect crystal, show that $S(\mathbf{k}) = N$ when $\mathbf{k}\cdot\mathbf{r}_j$ is a multiple of $2\pi$ for every site. What is $S$ at a generic $\mathbf{k}$? (c) Where does a liquid stand between the two?

:::{admonition} **Solution**
:class: dropdown solution

(a) Expand the square into terms $j = l$ and $j \neq l$. The first give $N$. In an ideal gas the positions are independent and uniform, so for $j \neq l$

$$
\big\langle e^{-i\mathbf{k}\cdot(\mathbf{r}_j - \mathbf{r}_l)}\big\rangle = \big\langle e^{-i\mathbf{k}\cdot\mathbf{r}_j}\big\rangle\big\langle e^{i\mathbf{k}\cdot\mathbf{r}_l}\big\rangle = 0
$$

because the average of a plane wave over the box vanishes for $\mathbf{k} \neq 0$. So $S = N/N = 1$: the waves from different molecules add with random phases, and intensities add.

(b) If every phase is a multiple of $2\pi$, each term of the sum is 1, the amplitude is $N$ and $S = N^2/N = N$. These $\mathbf{k}$ are the reciprocal lattice vectors, and the peaks are Bragg peaks: the waves add in phase and amplitudes add. At a generic $\mathbf{k}$ the phases run evenly around the circle and the sum cancels: $S \approx 0$.

(c) A liquid has a peak of height 2 to 3, not $N$, at the $k$ of the first Bragg peak, and broad oscillations beyond. Its order extends over a few diameters, so a few shells of neighbors scatter in phase, and no more. The width of the peak is the inverse of the distance over which $g(r)$ oscillates.
:::

#### Problem 4: Attraction without attraction

Two hard spheres in a fluid of hard spheres. (a) Using Problem 2, find the potential of mean force at contact, $w(\sigma^+)$, at $\eta = 0.45$. (b) There is no attractive force between hard spheres. Where does the well come from? (c) A solution contains large colloidal particles and small polymer coils that cannot enter a layer around each colloid. Explain why the colloids attract each other, and how the strength of the attraction can be tuned.

:::{admonition} **Solution**
:class: dropdown solution

(a) $w(\sigma^+) = -k_BT\ln g(\sigma^+) = -k_BT\ln4.66 = -1.54\,k_BT$.

(b) From the other spheres. When the two are in contact, no third sphere fits between them, so they are struck from the outside only and pushed together. In terms of free energy: each sphere excludes the centers of the others from a volume of radius $\sigma$ around it. When two spheres touch, their excluded volumes overlap, and the rest of the fluid gains that volume. The well is the entropy of the other molecules.

(c) Each colloid is surrounded by a layer, as thick as a coil, from which the centers of the coils are excluded. When two colloids come close the layers overlap, and the coils gain the overlap volume $V_{\rm ov}$. Treating the coils as an ideal gas of osmotic pressure $\Pi = c\,k_BT$,

$$
w = -\Pi\,V_{\rm ov} = -c\,k_BT\,V_{\rm ov}
$$

This is the **depletion attraction**. Its depth is set by the concentration of polymer and its range by the size of the coils, so both can be chosen. It drives the phase separation of colloid-polymer mixtures and contributes to the crowding effects inside cells.
:::

#### Problem 5: The compressibility of liquid argon

The simulated liquid at 85 K and $n\sigma^3 = 0.84$ has $S(k) = 0.05$ at small $k$. (a) Find $\kappa_T$, with $\sigma = 3.405$ Å. (b) Compare with an ideal gas of the same density and temperature, and with argon gas at 1 bar and 85 K. (c) A sphere of radius 2 nm is drawn in the liquid. What are the mean and the standard deviation of the number of atoms inside?

:::{admonition} **Solution**
:class: dropdown solution

(a) $n = 0.84/(3.405\times10^{-10}\ \mathrm{m})^3 = 2.13\times10^{28}$ m$^{-3}$ and $k_BT = 1.17\times10^{-21}$ J, so $nk_BT = 2.5\times10^7$ Pa:

$$
\kappa_T = \frac{S(0)}{nk_BT} = \frac{0.05}{2.5\times10^7\ \mathrm{Pa}} = 2.0\times10^{-9}\ \mathrm{Pa^{-1}}
$$

The measured value for liquid argon near its triple point is also about $2\times10^{-9}$ Pa$^{-1}$.

(b) An ideal gas has $S(0) = 1$ and $\kappa_T = 1/nk_BT = 1/p$. At the density of the liquid that is $4\times10^{-8}$ Pa$^{-1}$, 20 times softer. At 1 bar it is $10^{-5}$ Pa$^{-1}$. The liquid is nearly incompressible because the cores are in contact.

(c) The volume is $\tfrac43\pi(2\ \mathrm{nm})^3 = 33.5$ nm$^3$, so $\langle N\rangle = 2.13\times10^{28}\times33.5\times10^{-27} = 714$. The variance is $S(0)\langle N\rangle = 36$:

$$
\sigma_N = \sqrt{36} = 6
$$

An ideal gas would have $\sqrt{714} = 27$. The estimate uses the bulk value of $S(0)$ and ignores the surface of the sphere, which matters when the sphere is only a few diameters across.
:::

#### Problem 6: Water is not argon

In liquid water at 25 °C the oxygen-oxygen distribution function has its first peak at 2.8 Å and its first minimum at 3.3 Å. The area under the first peak gives a coordination number of about 4.5. The density is 33.4 molecules per nm$^3$. (a) What would the coordination number be if water molecules were packed like argon atoms? (b) Estimate the packing fraction of water, taking 2.8 Å as the diameter, and compare with $\eta = 0.45$ for liquid argon. (c) Ice has exactly four neighbors and is less dense than the liquid. What do these numbers say about the structure of liquid water and about the potential that sets it?

#### Problem 7: Two dimensions

(a) Derive the energy and pressure equations for a fluid in two dimensions, where the shell is a ring of area $2\pi r\,dr$. (b) The widget of this lecture simulates such a fluid. For hard disks, show that $p/nk_BT = 1 + 2\eta\,g(\sigma^+)$ with $\eta = \pi n\sigma^2/4$. (c) What is the second virial coefficient of hard disks, and what is the coordination number of the triangular crystal?

#### Problem 8: Project: melting a crystal

Use the simulation code of this page.

1. Start from the face-centered cubic lattice at $n\sigma^3 = 0.95$ with `melt=False`, and run at $k_BT/\varepsilon = 0.6$, 0.8, 1.0, 1.2, 1.5 and 2.0. Plot $g(r)$ for each.
2. Find a number that tells crystal from liquid: the height of the peak near $r = \sqrt2\,a_{\rm nn}$, or the structure factor at the first Bragg peak divided by $N$. Plot it against temperature.
3. Now start each run from a configuration melted at high temperature. Do you get the same states? What does the difference say about the two phases near the transition?
4. Plot the pressure and the energy against temperature along both paths. Estimate the latent heat from the jump in the energy.
5. The Lindemann rule says that a crystal melts when the root mean square displacement of an atom from its site reaches about a tenth of the neighbor distance. Test it.
