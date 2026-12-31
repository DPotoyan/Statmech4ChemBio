---
kernelspec:
  name: python3
  display_name: Python 3
---

# Simulating a Fluid

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/05_lj_fluid.html)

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

- A simulation of a Lennard-Jones fluid is done in **reduced units** of $\sigma$, $\varepsilon$ and $m$. One run describes argon, krypton and methane at corresponding states.
- **Periodic boundary conditions** let a few hundred atoms stand in for a bulk liquid. The **minimum image convention** says which copy of a neighbor to use, and the cutoff may not exceed half the box.
- A run has phases: start on a lattice, melt and **equilibrate** with a thermostat, then **produce** data. The first thing to plot is the temperature and the energy against time.
- Temperature, pressure, energy and $g(r)$ are averages over the production run. Their errors come from **block averages**, and the part of the potential beyond the cutoff is added as a **tail correction**.
- The **mean squared displacement** grows as $t^2$ at short times and as $6Dt$ at long times. Its slope gives the diffusion coefficient $D$.
- **Monte Carlo** of the same fluid gives the same structure and thermodynamics with no forces and no clock. Only molecular dynamics gives $D$.

:::

### From one oscillator to liquid argon

[Lecture 5.4](04_MD.md) integrated one particle in one dimension. The same integrator moves 500 atoms that interact through the Lennard-Jones potential, and the result is a liquid. The run below starts from a crystal lattice, melts it, cools the melt to the state of liquid argon near its triple point, and then follows the liquid for 130 ps.

```{code-cell} python
:tags: [hide-input]
from numba import njit

@njit
def lj_forces(pos, L, rc):
    """Forces, potential energy and virial of the Lennard-Jones fluid, in units sigma = epsilon = 1."""
    N = pos.shape[0]
    f = np.zeros_like(pos); U = 0.0; W = 0.0
    for i in range(N - 1):
        for j in range(i + 1, N):
            dx = pos[i, 0] - pos[j, 0]; dy = pos[i, 1] - pos[j, 1]; dz = pos[i, 2] - pos[j, 2]
            dx -= L * np.round(dx / L)                       # minimum image: the nearest copy of j
            dy -= L * np.round(dy / L)
            dz -= L * np.round(dz / L)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rc * rc:                                 # cutoff
                inv2 = 1.0 / r2; inv6 = inv2 * inv2 * inv2
                fr = 24.0 * inv6 * (2.0 * inv6 - 1.0) * inv2 # force divided by distance
                f[i, 0] += fr * dx; f[i, 1] += fr * dy; f[i, 2] += fr * dz
                f[j, 0] -= fr * dx; f[j, 1] -= fr * dy; f[j, 2] -= fr * dz
                U += 4.0 * inv6 * (inv6 - 1.0)               # pair energy
                W += fr * r2                                 # virial: r . F
    return f, U, W

@njit
def md_run(pos, vel, L, rc, dt, n_steps, kT, gamma, every, seed):
    """Velocity Verlet (gamma = 0) or Langevin dynamics with BAOAB. Positions are not folded into the box."""
    np.random.seed(seed)
    N = pos.shape[0]
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(kT * (1 - c1 * c1))
    n_out = n_steps // every
    kin = np.empty(n_out); pot = np.empty(n_out); vir = np.empty(n_out)
    frames = np.empty((n_out, N, 3))
    f, U, W = lj_forces(pos, L, rc)
    for step in range(n_steps):
        vel += 0.5 * dt * f                                  # half kick
        if gamma > 0:
            pos += 0.5 * dt * vel                            # half drift
            vel = c1 * vel + c2 * np.random.standard_normal((N, 3))   # thermostat
            pos += 0.5 * dt * vel                            # half drift
        else:
            pos += dt * vel                                  # drift
        f, U, W = lj_forces(pos, L, rc)
        vel += 0.5 * dt * f                                  # half kick
        if (step + 1) % every == 0:
            k = (step + 1) // every - 1
            kin[k] = 0.5 * np.sum(vel * vel); pot[k] = U; vir[k] = W; frames[k] = pos
    return pos, vel, kin, pot, vir, frames

def fcc(m, n):
    """4 m^3 atoms on a face-centered cubic lattice at number density n, and the side of the box."""
    L = (4 * m**3 / n) ** (1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
    return ((cells[:, None, :] + base[None]) * L / m).reshape(-1, 3), L

DENSITY, T_TARGET, RC, DT = 0.84, 0.71, 2.5, 0.005
lattice, L = fcc(5, DENSITY)
N = len(lattice)

def run(pos, vel, n_steps, kT=0.0, gamma=0.0, every=10, seed=0):
    out = md_run(pos.copy(), vel.copy(), L, RC, DT, n_steps, kT, gamma, every, seed)
    return dict(zip(("pos", "vel", "K", "U", "W", "frames"), out), every=every)

rng = np.random.default_rng(1)
v0 = rng.standard_normal((N, 3)) * np.sqrt(2.0)
melt = run(lattice, v0, 2000, kT=2.0, gamma=2.0, every=20, seed=1)              # melt at T = 2
cool = run(melt["pos"], melt["vel"], 4000, kT=T_TARGET, gamma=2.0, every=20, seed=2)
E_TARGET = -4.566                                           # energy per atom at T* = 0.71, from a trial run
v1 = cool["vel"] - cool["vel"].mean(axis=0)                 # remove the drift of the whole box
v1 *= np.sqrt((E_TARGET * N - cool["U"][-1]) / (0.5 * np.sum(v1**2)))   # set the total energy
prod = run(cool["pos"], v1, 12000, every=10, seed=3)        # no thermostat: constant energy
print(f"N = {N}, box side L = {L:.2f}, cutoff {RC} (L/2 = {L / 2:.2f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: lj_melt
from matplotlib.collections import EllipseCollection

def draw_cut(ax, pos, z0):
    """The plane z = z0 through the box: each atom of diameter sigma that it cuts appears as a disk."""
    pos = pos % L
    dz = pos[:, 2] - z0
    dz -= L * np.round(dz / L)
    cut = np.abs(dz) < 0.5
    d = 2 * np.sqrt(0.25 - dz[cut]**2)
    ax.add_collection(EllipseCollection(widths=d, heights=d, angles=0.0, units="x",
                                        offsets=pos[cut][:, :2], offset_transform=ax.transData,
                                        facecolor=TEAL, edgecolor="none"))
    ax.set(xlim=(0, L), ylim=(0, L), aspect="equal", xticks=[], yticks=[])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True); ax.spines[side].set_color(GRAY)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), gridspec_kw={"wspace": 0.08})
stages = ((lattice, "start: a lattice"), (melt["frames"][3], r"after $0.4\,\tau$ at $T^* = 2$"),
          (prod["pos"], "the liquid"))
for ax, (pos, name) in zip(axes, stages):
    draw_cut(ax, pos, 0.2)
    ax.set_xlabel(name, labelpad=6); ax.xaxis.set_label_position("top")
plt.show()
```

Fig. A plane cut through the periodic box of 500 Lennard-Jones atoms at three moments of the run. Each atom that the plane cuts appears as a disk. Left: the starting lattice. Middle: 80 time steps later, in contact with a hot thermostat. Right: the liquid at the end of the run.

- **The lattice is only a way to start without overlaps.** It is gone within a picosecond.
- **How can 500 atoms stand for a bulk liquid?** In a droplet of this size half of the atoms would sit at the surface.
- **How is a run set up, equilibrated and checked?**
- **What can be measured, and with what error?**
- **When is Monte Carlo the better tool, and what can only molecular dynamics give?**

### The Lennard-Jones fluid in reduced units

The model is the pair potential of [Lecture 5.1](01_virial.md), $u(r) = 4\varepsilon\big[(\sigma/r)^{12} - (\sigma/r)^{6}\big]$. A program does not work with joules and meters. It measures lengths in $\sigma$, energies in $\varepsilon$ and masses in $m$, and every other unit follows from these three.

:::{important} **Reduced units**

$$
T^* = \frac{k_BT}{\varepsilon}, \qquad n^* = n\sigma^3, \qquad p^* = \frac{p\,\sigma^3}{\varepsilon}, \qquad t^* = \frac{t}{\tau}, \quad \tau = \sigma\sqrt{\frac{m}{\varepsilon}}
$$

- $\sigma$, $\varepsilon$: the diameter and the well depth of the Lennard-Jones potential. $m$: the mass of an atom.
- $\tau$: the unit of time. It is of the order of the period of a pair vibrating in the well.
- In reduced units the potential is $u(r) = 4(r^{-12} - r^{-6})$, with no parameter left.
- One simulation at $(T^*, n^*)$ describes every Lennard-Jones substance at the corresponding state, which is the law of corresponding states of Lecture 5.1.

:::

:::{list-table}
:header-rows: 1
:widths: 30 35 35

* - quantity
  - unit
  - for argon
* - length
  - $\sigma$
  - 0.3405 nm
* - energy
  - $\varepsilon$
  - $119.8\ \mathrm{K}\times k_B$, or 0.996 kJ/mol
* - time
  - $\tau = \sigma\sqrt{m/\varepsilon}$
  - 2.16 ps
* - density
  - $m/\sigma^3$
  - 1.68 g/cm³
* - pressure
  - $\varepsilon/\sigma^3$
  - 419 bar
* - diffusion coefficient
  - $\sigma^2/\tau$
  - $5.4\times10^{-4}\ \mathrm{cm^2/s}$
:::

:::{note} **Example: liquid argon in reduced units**

Liquid argon near its triple point has a temperature of 85 K and a density of 1.41 g/cm³. Find the reduced state point, and the usual time step $\Delta t = 0.005\,\tau$ in femtoseconds.

**Solution.** With the units of the table,

$$
\begin{gathered}
T^* = \frac{85}{119.8} = 0.71, \qquad n^* = \frac{1.41}{1.68} = 0.84 \\[1ex]
\Delta t = 0.005\times2.16\ \mathrm{ps} = 11\ \mathrm{fs}
\end{gathered}
$$

This is the state point of [Lecture 5.2](02_liquids.md) and of the run on this page. The time step is ten times longer than for a molecule with C-H bonds: argon atoms are heavy and their collisions are soft. A run of 12 000 steps covers 130 ps.
:::

### Periodic boundaries and the minimum image

A cube of 1000 atoms has 488 of them on its faces. To simulate the inside of a liquid, the box is surrounded by copies of itself in all directions. An atom that leaves through one face enters through the opposite one, and there are no walls and no surface.

```{code-cell} python
:tags: [hide-input]
# fig: lj_pbc
pts = np.array([(0.15, 0.20), (0.45, 0.12), (0.80, 0.25), (0.30, 0.50), (0.62, 0.55),
                (0.90, 0.62), (0.18, 0.82), (0.55, 0.88), (0.85, 0.90)])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.06})
for a in (ax, bx):
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            central = ix == 0 and iy == 0
            a.add_patch(plt.Rectangle((ix, iy), 1, 1, fill=False, edgecolor=GRAY,
                                      lw=2.0 if central else 0.8, zorder=2 if central else 1))
            a.scatter(pts[:, 0] + ix, pts[:, 1] + iy, s=110, color=TEAL, lw=0,
                      alpha=1.0 if central else 0.3, zorder=3)
    a.set_xlim(-0.75, 1.75); a.set_ylim(-0.75, 1.75)
    a.set_aspect("equal"); a.axis("off")

arrow = dict(arrowstyle="-|>", color=CARDINAL, lw=2, mutation_scale=16)
ax.annotate("", xy=(1.16, 0.62), xytext=(0.90, 0.62), arrowprops=arrow, zorder=4)
ax.annotate("", xy=(0.16, 0.62), xytext=(-0.10, 0.62), arrowprops=arrow, zorder=4)
ax.text(1.03, 0.70, "leaves", color=CARDINAL, ha="center", fontsize=12)
ax.text(0.03, 0.70, "enters", color=CARDINAL, ha="center", fontsize=12)
ax.annotate("", xy=(1, 1.07), xytext=(0, 1.07), arrowprops=dict(arrowstyle="<->", color="k", lw=1), zorder=6)
ax.text(0.66, 1.10, "$L$", ha="center", fontsize=13)

i, r_cut = 0, 0.45
bx.scatter(*pts[i], s=130, color=CARDINAL, lw=0, zorder=5)
bx.add_patch(plt.Circle(pts[i], r_cut, fill=False, edgecolor=CARDINAL, lw=1.6, ls="--", zorder=4))
bx.add_patch(plt.Rectangle(pts[i] - 0.5, 1, 1, fill=False, edgecolor=ORANGE, lw=1.8, ls=":", zorder=4))
for j in range(1, len(pts)):
    d = pts[j] - pts[i]
    d -= np.round(d)                                          # minimum image, in units of L
    if np.hypot(*d) < r_cut:
        bx.plot([pts[i, 0], pts[i, 0] + d[0]], [pts[i, 1], pts[i, 1] + d[1]], color=CARDINAL,
                lw=1.4, zorder=4)
bx.text(pts[i, 0] - 0.30, pts[i, 1] + 0.24, "$r_c$", color=CARDINAL, fontsize=13)
bx.text(pts[i, 0], pts[i, 1] - 0.62, "nearest images", color=ORANGE, fontsize=12, ha="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=6)
plt.show()
```

Fig. Periodic boundary conditions in two dimensions. The central box (heavy outline) is surrounded by copies of itself (faint). Left: an atom that leaves through the right face enters through the left one. Right: the red atom interacts with the nearest copy of every other atom, which lies in the dotted box of side $L$ centered on it, and only if that copy is inside the cutoff $r_c$ (dashed circle).

- **The number of atoms in the box never changes**, and neither does the density.
- **Some neighbors of the red atom are copies.** Their distances are computed across the faces of the box.
- **The dashed circle must fit inside the dotted box.** Otherwise an atom would interact with two copies of the same neighbor.

:::{important} **Minimum image convention**

$$
\mathbf r_{ij} \;\to\; \mathbf r_{ij} - L\,\mathrm{round}\!\Big(\frac{\mathbf r_{ij}}{L}\Big), \qquad r_c \le \frac{L}{2}
$$

- $\mathbf r_{ij}$: the vector from atom $j$ to atom $i$. $L$: the side of the cubic box. The rounding is done for each component.
- Each component of the separation ends up between $-L/2$ and $L/2$: the nearest copy.
- $r_c$: the **cutoff**. Pairs farther apart than $r_c$ are skipped.
- Distances, and with them $g(r)$, are meaningful only up to $L/2$.

:::

In the function `lj_forces` above, the minimum image is three lines and the cutoff is one. Periodic boundaries remove the surface. They do not remove every effect of the small size: a fluctuation with a wavelength longer than the box cannot occur, which matters near a critical point ([Lecture 4.1](../4_ising/00_phase_transitions.md)).

### The cutoff and what it leaves out

The Lennard-Jones potential at $2.5\,\sigma$ is 1.6% of the well depth. Cutting it off there makes the sum over pairs short. The atoms beyond the cutoff are many, though, and their weak attraction adds up. Since the liquid has no structure at that distance, their contribution can be computed with $g(r) = 1$ and added at the end.

:::{important} **Tail corrections**

$$
\frac{U_{\rm tail}}{N\varepsilon} = \frac{8\pi n^*}{3}\Big[\frac{1}{3r_c^{9}} - \frac{1}{r_c^{3}}\Big], \qquad p^*_{\rm tail} = \frac{16\pi n^{*2}}{3}\Big[\frac{2}{3r_c^{9}} - \frac{1}{r_c^{3}}\Big]
$$

- $r_c$: the cutoff in units of $\sigma$. $n^*$: the reduced density.
- Both corrections are negative: the missing interactions are attractive.
- They are added to the averages of the run. The forces, and with them the trajectory, are those of the truncated potential.

:::

:::{tip} **Going further: the tail correction from the energy equation**
:class: dropdown

**Step 1: the energy equation of Lecture 5.2.** For a pair potential, the potential energy per atom is an integral over $g(r)$:

$$
\frac{U}{N} = \frac{n}{2}\int_0^\infty u(r)\,g(r)\,4\pi r^2\,dr
$$

**Step 2: split the integral at the cutoff.** The simulation measures the part below $r_c$. Beyond it the liquid is uniform, $g(r) \simeq 1$:

$$
\frac{U_{\rm tail}}{N} = 2\pi n\int_{r_c}^\infty u(r)\,r^2\,dr
$$

**Step 3: integrate the Lennard-Jones potential**, in reduced units:

$$
\frac{U_{\rm tail}}{N} = 8\pi n\int_{r_c}^\infty\big(r^{-10} - r^{-4}\big)\,dr = 8\pi n\Big[\frac{1}{9r_c^{9}} - \frac{1}{3r_c^{3}}\Big]
$$

- The term in $r_c^{-3}$ is the attraction. It falls off slowly, so the correction is not small even when $u(r_c)$ is.
- The pressure follows in the same way from the pressure equation (Problem 3).
- A potential that falls off as $1/r$ has no convergent tail at all. For charges the sum over copies has to be done in full, by Ewald summation.

:::

:::{note} **Example: how large is the tail?**

Evaluate the tail corrections for liquid argon, $n^* = 0.84$, with $r_c = 2.5\,\sigma$.

**Solution.** With $r_c^{-3} = 0.0640$ and $r_c^{-9} = 0.00026$,

$$
\begin{aligned}
\frac{U_{\rm tail}}{N\varepsilon} &= \frac{8\pi(0.84)}{3}\big[0.00009 - 0.0640\big] = -0.45 \\[1ex]
p^*_{\rm tail} &= \frac{16\pi(0.84)^2}{3}\big[0.00017 - 0.0640\big] = -0.75
\end{aligned}
$$

The energy correction is 8% of the energy of the liquid, $-5.63\,\varepsilon$ per atom. The pressure correction is as large as the pressure itself. For argon it is $-320$ bar. Forgetting it is the most common error in a first simulation of a liquid.
:::

### One run, start to finish

The run at the top of the page has three phases.

- **Melt.** The atoms start on a face-centered cubic lattice with random velocities, in contact with a Langevin thermostat at $T^* = 2$, far above the melting point. This erases the lattice in 2000 steps.
- **Equilibrate.** The thermostat is set to the target, $T^* = 0.71$, for 4000 steps.
- **Produce.** The thermostat is switched off, and the velocities are scaled once so that the total energy per atom is $-4.566\,\varepsilon$, the energy of this liquid at the target temperature as found in a trial run. The next 12 000 steps are Newton's equations at constant energy, and every measurement below is taken from them.

```{code-cell} python
:tags: [hide-input]
# fig: lj_run
DOF = 3 * N - 3                                              # the total momentum is fixed
phases = (melt, cool, prod)
t_end = np.cumsum([len(ph["K"]) * ph["every"] * DT for ph in phases])
t_all = np.concatenate([t1 - len(ph["K"]) * ph["every"] * DT + ph["every"] * DT * np.arange(1, len(ph["K"]) + 1)
                        for ph, t1 in zip(phases, t_end)])
kin = np.concatenate([ph["K"] for ph in phases]) / N
pot = np.concatenate([ph["U"] for ph in phases]) / N
temp = 2 * kin * N / DOF

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for a in (ax, bx):
    a.axvspan(0, t_end[1], color=ORANGE, alpha=0.13, lw=0)
    a.set_xlabel(r"time $t/\tau$")
ax.plot(t_all, temp, color=TEAL, lw=1.2)
ax.axhline(T_TARGET, color=GRAY, lw=1, ls="--")
ax.text(2, 2.35, "thermostat on", color=ORANGE)
ax.text(40, 0.95, "constant energy", color="black")
ax.set_ylabel(r"temperature $T^*$"); ax.set_ylim(0.4, 2.6)

bx.plot(t_all, pot, color=TEAL, lw=1.2)
bx.plot(t_all, kin, color=ORANGE, lw=1.2)
bx.plot(t_all, kin + pot, color="black", lw=1.4)
bx.text(60, -3.9, "total", color="black"); bx.text(60, -6.4, "potential", color=TEAL)
bx.text(60, 0.3, "kinetic", color=ORANGE)
bx.set_ylabel(r"energy per atom $/\varepsilon$"); bx.set_ylim(-7.2, 3.6)
plt.show()

T_run = 2 * prod["K"] / DOF
E_run = (prod["K"] + prod["U"]) / N
print(f"production: T* = {T_run.mean():.3f}, fluctuating by {T_run.std():.3f}"
      f" ({100 * T_run.std() / T_run.mean():.1f}%)")
print(f"energy per atom {E_run.mean():.4f}, constant to {E_run.std():.4f}")
```

Fig. The whole run. Left: the instantaneous temperature, with the target as the dashed line. Right: kinetic, potential and total energy per atom. The thermostat is on in the shaded part: first at $T^* = 2$ to melt the lattice, then at the target. After that the run is at constant energy.

- **Plot this first, for every run.** It shows whether the system has equilibrated, whether the energy is conserved, and whether the temperature is the one that was asked for.
- **The thermostat is a heat bath.** While it is on, the total energy changes: up as the lattice melts, down as the melt cools.
- **Without the thermostat the energy is constant** to two parts in ten thousand, and the temperature fluctuates.
- **At constant energy the temperature is measured, and it is not set.** Switching off the thermostat alone would fix the energy at whatever value it had at that instant, in the middle of a fluctuation, and the temperature would miss the target by 2 to 3%. That is why the energy was set first. The run then settles at $T^* = 0.71$.

The temperature fluctuates by 2.3 to 2.4%, depending on the run. For 500 atoms in contact with a heat bath the result of Lecture 5.4 gives $\sqrt{2/3N} = 3.7\%$. At constant energy the kinetic energy can only change at the expense of the potential energy, which makes its fluctuations smaller, by an amount that measures the heat capacity.

:::{tip} **Going further: temperature fluctuations at constant energy and the heat capacity**
:class: dropdown

**Step 1: in a heat bath** the kinetic and the potential energy fluctuate independently, each as a Gaussian ([Appendix A1](../appendix_a/a1_gaussian.md)). Their variances are set by the two parts of the heat capacity, the kinetic part $\tfrac32Nk_B$ and the rest, $C_V^{\rm ex}$ ([Lecture 3.2](../3_ensembles/nvt.md)):

$$
\sigma_K^2 = \tfrac32N(k_BT)^2, \qquad \sigma_U^2 = k_BT^2\,C_V^{\rm ex}
$$

**Step 2: fix the total energy.** Now $\delta U = -\delta K$. The probability of a fluctuation $\delta K$ is the product of the two Gaussians with this condition:

$$
P(\delta K) \propto \exp\Big[-\frac{\delta K^2}{2\sigma_K^2} - \frac{\delta K^2}{2\sigma_U^2}\Big]
$$

**Step 3: read off the variance.** The inverse variances add:

$$
\begin{gathered}
\frac{1}{\sigma_{K,E}^2} = \frac{1}{\sigma_K^2} + \frac{1}{\sigma_U^2} \\[1ex]
\sigma_{K,E}^2 = \sigma_K^2\,\frac{C_V^{\rm ex}}{C_V^{\rm ex} + \tfrac32Nk_B} = \sigma_K^2\Big(1 - \frac{3Nk_B}{2C_V}\Big)
\end{gathered}
$$

**Step 4: in terms of the temperature**, with $c_V = C_V/N$ the heat capacity per atom:

$$
\frac{\sigma_T^2}{T^2} = \frac{2}{3N}\Big(1 - \frac{3k_B}{2c_V}\Big)
$$

- For an ideal gas $c_V = \tfrac32k_B$ and the temperature does not fluctuate at all: all the energy is kinetic.
- The exponent in step 2 is the sum of two entropies expanded to second order. It is the Gaussian approximation of a large deviation function ([Appendix A6](../appendix_a/a6_large_deviations.md)).
- Read backward, the formula gives the heat capacity from the fluctuations of one run. Lebowitz, Percus and Verlet derived it in 1967. Problem 5 applies it.

:::

### Averages and error bars

The energy, the pressure and $g(r)$ are averages over the production run. Lecture 5.4 gave the error of a time average in terms of the correlation time. In practice the error is estimated without knowing that time, by cutting the run into blocks.

:::{important} **Block averages**

$$
\bar A = \frac{1}{n_b}\sum_{b=1}^{n_b}\bar A_b, \qquad \sigma_{\bar A} = \frac{s_b}{\sqrt{n_b}}
$$

- $\bar A_b$: the average of $A$ over block $b$, one of $n_b$ equal pieces of the run.
- $s_b$: the standard deviation of the block averages.
- The blocks must be longer than the correlation time. Their averages are then independent, and the rule for independent samples applies.
- Test: the estimate must not change when the blocks are made longer.

:::

```{code-cell} python
:tags: [hide-input]
# fig: lj_gr
@njit
def pair_histogram(frames, L, n_bins, r_max):
    """Count the pair distances below r_max in a set of frames."""
    h = np.zeros(n_bins); dr = r_max / n_bins
    for k in range(frames.shape[0]):
        pos = frames[k]
        for i in range(pos.shape[0] - 1):
            for j in range(i + 1, pos.shape[0]):
                dx = pos[i, 0] - pos[j, 0]; dy = pos[i, 1] - pos[j, 1]; dz = pos[i, 2] - pos[j, 2]
                dx -= L * np.round(dx / L); dy -= L * np.round(dy / L); dz -= L * np.round(dz / L)
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                if r < r_max:
                    h[int(r / dr)] += 1
    return h

def radial_distribution(frames, r_max=4.0, n_bins=160):
    dr = r_max / n_bins
    r = (np.arange(n_bins) + 0.5) * dr
    h = pair_histogram(frames, L, n_bins, r_max)
    return r, 2 * h / (len(frames) * N * DENSITY * 4 * np.pi * r**2 * dr)

def block_average(a, n_blocks=10):
    means = np.array([b.mean() for b in np.array_split(np.asarray(a), n_blocks)])
    return means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)

U_TAIL = 8 * np.pi * DENSITY / 3 * (1 / (3 * RC**9) - 1 / RC**3)
P_TAIL = 16 * np.pi * DENSITY**2 / 3 * (2 / (3 * RC**9) - 1 / RC**3)
p_run = DENSITY * T_run + prod["W"] / (3 * L**3)
t_run = prod["every"] * DT * np.arange(1, len(p_run) + 1)
r_md, g_md = radial_distribution(prod["frames"][::20])
md = {"T": block_average(T_run), "U": block_average(prod["U"] / N), "p": block_average(p_run)}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.plot(r_md, g_md, color=TEAL)
ax.axhline(1, color=GRAY, lw=1)
ax.set_xlabel(r"distance $r/\sigma$"); ax.set_ylabel("$g(r)$")
ax.set_xlim(0, 4)

bx.plot(t_run, p_run, color=TEAL, lw=0.7, alpha=0.6)
edges = np.array_split(np.arange(len(p_run)), 10)
for e in edges:
    bx.plot(t_run[e[[0, -1]]], [p_run[e].mean()] * 2, color=CARDINAL, lw=2.6)
bx.set_ylim(p_run.mean() - 0.5, p_run.mean() + 0.6)
bx.text(0.03, 0.93, "instantaneous", color=TEAL, transform=bx.transAxes)
bx.text(0.97, 0.05, "block averages", color=CARDINAL, transform=bx.transAxes, ha="right")
bx.set_xlabel(r"time $t/\tau$"); bx.set_ylabel(r"pressure $p\sigma^3/\varepsilon$")
plt.show()
print(f"U/N = {md['U'][0]:.3f} +- {md['U'][1]:.3f}    with tail {md['U'][0] + U_TAIL:.2f}")
print(f"p   = {md['p'][0]:.3f} +- {md['p'][1]:.3f}     with tail {md['p'][0] + P_TAIL:.2f}")
print(f"first peak of g(r): {g_md.max():.2f} at r = {r_md[g_md.argmax()]:.2f}")
```

Fig. Measurements on the production run. Left: the radial distribution function. Right: the instantaneous pressure (teal) and its averages over ten blocks of $6\,\tau$ (red bars), without the tail correction.

- **$g(r)$ is the liquid of Lecture 5.2**: a first peak of height 3 at $1.1\,\sigma$, a second shell, and no trace of the lattice. Monte Carlo with 864 atoms gave the same curve there.
- **The instantaneous pressure swings between 0.4 and 1.1**, around a mean of 0.74. The block averages scatter by a few percent, and the error of the mean is under 1%.
- **With the tail correction the pressure is zero to within a few hundredths of $\varepsilon/\sigma^3$**, about 10 bar for argon, on the scale of $nk_BT = 250$ bar. A liquid next to its vapor at the triple point is at almost zero pressure, so the model has found the density of liquid argon by itself.

The widget runs a small Lennard-Jones system in two dimensions with the same integrator and periodic boundaries. Press **crystal**, then raise the temperature.

```{anywidget} ../widgets/lj_fluid.mjs
{"T": 0.4, "rho": 0.9, "N": 64}
```

- **The peaks of $g(r)$ wash out as the lattice melts**, from the outer ones inward.
- **Atoms leave through one side and come back through the other.** The number in the box stays the same.
- **Lower the density at low temperature**: the fluid breaks into a droplet and a vapor, which is the coexistence of Lecture 5.1.

[Appendix C1](../appendix_c/01_md_fluid.md) has a version with more knobs: the attraction, the heat bath and the time step.

### Diffusion from the mean squared displacement

In a liquid no atom stays where it is. The **mean squared displacement** measures how far the atoms have moved after a time $t$, and it is the first property on this page that Monte Carlo cannot give.

:::{important} **Mean squared displacement**

$$
\big\langle|\mathbf r(t) - \mathbf r(0)|^2\big\rangle \simeq
\begin{cases}
\dfrac{3k_BT}{m}\,t^2 & \text{short times: free flight} \\[2ex]
6Dt & \text{long times: diffusion}
\end{cases}
$$

- The average runs over all atoms and over all starting times along the trajectory.
- At short times an atom flies straight with its thermal velocity. After many collisions it performs a random walk ([Lecture 1.3](../1_stats/RandomWalk.md)).
- $D$: the **self-diffusion coefficient**, one sixth of the slope at long times (Einstein).
- The positions must not be folded back into the box: a jump across the box is not a displacement.

:::

```{code-cell} python
:tags: [hide-input]
# fig: lj_msd
def mean_squared_displacement(frames, max_lag):
    """Average over atoms and over time origins, for lags of 1 to max_lag - 1 frames."""
    return np.array([np.mean(np.sum((frames[lag:] - frames[:-lag])**2, axis=-1))
                     for lag in range(1, max_lag)])

coarse = prod["frames"][::2]                                 # a frame every 0.1 tau
msd = mean_squared_displacement(coarse, 300)
t_msd = 0.1 * np.arange(1, 300)
fit = (t_msd > 5) & (t_msd < 25)
slope, offset = np.polyfit(t_msd[fit], msd[fit], 1)
D_md = slope / 6
fine = mean_squared_displacement(prod["frames"][:400], 12)   # short times: every 0.05 tau
t_fine = 0.05 * np.arange(1, 12)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.plot(t_msd, msd, color=TEAL)
ax.plot(t_msd, slope * t_msd + offset, color=CARDINAL, lw=1.4, ls="--")
ax.text(0.97, 0.08, rf"slope $6D$, $D = {D_md:.3f}\,\sigma^2/\tau$", color=CARDINAL,
        transform=ax.transAxes, ha="right")
ax.set_xlabel(r"time $t/\tau$"); ax.set_ylabel(r"mean squared displacement $/\sigma^2$")

t_log = np.concatenate([t_fine[:1], t_msd])
m_log = np.concatenate([fine[:1], msd])
bx.loglog(t_log, m_log, color=TEAL)
short = np.array([0.03, 0.3]); late = np.array([0.5, 30.0])
bx.loglog(short, 3 * T_run.mean() * short**2, color=ORANGE, lw=1.4, ls="--")
bx.loglog(late, 6 * D_md * late, color=CARDINAL, lw=1.4, ls="--")
bx.text(0.2, 0.004, r"$3k_BT\,t^2/m$", color=ORANGE)
bx.text(1.2, 0.07, "$6Dt$", color=CARDINAL)
bx.set_xlabel(r"time $t/\tau$"); bx.set_ylabel(r"mean squared displacement $/\sigma^2$")
plt.show()
print(f"D = {D_md:.4f} sigma^2/tau = {D_md * 5.38e-4:.1e} cm^2/s for argon")
```

Fig. The mean squared displacement of the atoms in the production run. Left: linear axes, with the straight-line fit between $5\,\tau$ and $25\,\tau$ (red dashed). Right: logarithmic axes, with free flight (orange dashed) and diffusion (red dashed).

- **Two regimes, two slopes.** On logarithmic axes the curve bends from slope 2 to slope 1.
- **The crossover is at $0.1\,\tau$**, about 0.2 ps. By then an atom has moved an eighth of its diameter and has met the cage of its neighbors.
- **$D = 0.03\,\sigma^2/\tau$**, with a statistical error near 10% for a run of this length. In 130 ps an atom moves about three diameters from where it started.

:::{note} **Example: the diffusion coefficient of liquid argon**

Convert the result of the simulation to laboratory units and compare with experiment. How far does an argon atom move in one nanosecond?

**Solution.** The unit of the diffusion coefficient is $\sigma^2/\tau = 5.4\times10^{-4}\ \mathrm{cm^2/s}$, so

$$
D = 0.030\times5.4\times10^{-4}\ \mathrm{cm^2/s} = 1.6\times10^{-5}\ \mathrm{cm^2/s}
$$

Tracer measurements in liquid argon near the triple point give about $2\times10^{-5}\ \mathrm{cm^2/s}$. A potential with two parameters, fitted to the gas, gives the transport in the liquid to within 20%. This was the result of the first molecular dynamics simulation of a liquid with a realistic potential, by Rahman in 1964, with 864 atoms. In one nanosecond the root mean squared displacement is

$$
\sqrt{6Dt} = \sqrt{6\times1.6\times10^{-9}\ \mathrm{m^2/s}\times10^{-9}\ \mathrm{s}} = 3.1\ \mathrm{nm}
$$

which is nine diameters.
:::

:::{tip} **Going further: the Einstein relation and the velocity correlation function**
:class: dropdown

**Step 1: a displacement is an integral of the velocity.** With $\mathbf r(t) - \mathbf r(0) = \int_0^t\mathbf v(s)\,ds$,

$$
\big\langle|\mathbf r(t) - \mathbf r(0)|^2\big\rangle = \int_0^t\!\!\int_0^t\langle\mathbf v(s)\cdot\mathbf v(s')\rangle\,ds\,ds'
$$

**Step 2: at equilibrium** the correlation depends only on the time difference, $C_v(s) = \langle\mathbf v(0)\cdot\mathbf v(s)\rangle$. Collecting the pairs of times with the same difference,

$$
\big\langle|\mathbf r(t) - \mathbf r(0)|^2\big\rangle = 2\int_0^t(t - s)\,C_v(s)\,ds
$$

**Step 3: short times.** The velocity has not changed yet, $C_v \simeq \langle v^2\rangle = 3k_BT/m$:

$$
\big\langle|\mathbf r(t) - \mathbf r(0)|^2\big\rangle \simeq \frac{3k_BT}{m}\,t^2
$$

**Step 4: long times.** $C_v$ has decayed long before $t$, and the term in $t$ dominates:

$$
\begin{gathered}
\big\langle|\mathbf r(t) - \mathbf r(0)|^2\big\rangle \simeq 2t\int_0^\infty C_v(s)\,ds = 6Dt \\[1ex]
D = \frac13\int_0^\infty\langle\mathbf v(0)\cdot\mathbf v(s)\rangle\,ds
\end{gathered}
$$

- The diffusion coefficient is the integral of the velocity correlation function. This is a **Green-Kubo relation**, the subject of Lecture 6.3.
- The steps are those of the error of a time average in Lecture 5.4, with the velocity in place of $\delta A$.
- In a dense liquid $C_v$ turns negative after the first collision: the atom bounces back from its cage. That lowers $D$ below the value for uncorrelated collisions.

:::

### Monte Carlo of the same fluid

The Metropolis algorithm of [Lecture 4.3](../4_ising/02_MCMC.md) needs no forces, no velocities and no time step. Pick an atom, move it by a random amount of up to $\delta$ in each direction, and accept the move with a probability that depends on the change in energy.

:::{important} **Metropolis rule for a fluid**

$$
p_{\rm acc} = \min\big(1,\ e^{-\Delta U/k_BT}\big)
$$

- $\Delta U$: the change of the potential energy when one atom is moved. It involves only the pairs that contain this atom.
- The temperature is an input, and the chain samples the canonical ensemble.
- $\delta$, the largest trial displacement, is the one parameter to tune.
- One **sweep** is $N$ trial moves, one per atom on average.

:::

```{code-cell} python
:tags: [hide-input]
@njit
def energy_of(i, x, y, z, pos, L, rc):
    """Energy and virial of atom i, placed at (x, y, z), with all other atoms."""
    u = 0.0; w = 0.0
    for j in range(pos.shape[0]):
        if j != i:
            dx = x - pos[j, 0]; dy = y - pos[j, 1]; dz = z - pos[j, 2]
            dx -= L * np.round(dx / L); dy -= L * np.round(dy / L); dz -= L * np.round(dz / L)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rc * rc:
                inv6 = 1.0 / (r2 * r2 * r2)
                u += 4.0 * inv6 * (inv6 - 1.0); w += 24.0 * inv6 * (2.0 * inv6 - 1.0)
    return u, w

@njit
def mc_run(pos, L, rc, kT, delta, n_sweeps, every, seed):
    """Metropolis Monte Carlo with single-atom moves. Returns energy, virial, frames and the acceptance."""
    np.random.seed(seed)
    N = pos.shape[0]
    U = 0.0; W = 0.0
    for i in range(N):
        u, w = energy_of(i, pos[i, 0], pos[i, 1], pos[i, 2], pos, L, rc)
        U += 0.5 * u; W += 0.5 * w
    n_out = n_sweeps // every
    pot = np.empty(n_out); vir = np.empty(n_out); frames = np.empty((n_out, N, 3)); accepted = 0
    for sweep in range(n_sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            u0, w0 = energy_of(i, pos[i, 0], pos[i, 1], pos[i, 2], pos, L, rc)
            x = pos[i, 0] + delta * (2 * np.random.random() - 1)
            y = pos[i, 1] + delta * (2 * np.random.random() - 1)
            z = pos[i, 2] + delta * (2 * np.random.random() - 1)
            u1, w1 = energy_of(i, x, y, z, pos, L, rc)
            if np.random.random() < np.exp(-(u1 - u0) / kT):          # Metropolis
                pos[i, 0] = x; pos[i, 1] = y; pos[i, 2] = z
                U += u1 - u0; W += w1 - w0; accepted += 1
        if (sweep + 1) % every == 0:
            k = (sweep + 1) // every - 1
            pot[k] = U; vir[k] = W; frames[k] = pos
    return pot, vir, frames, accepted / (n_sweeps * N)

T_MC = T_run.mean()                                          # the temperature the MD run had
start = prod["pos"].copy()                                   # an equilibrated liquid
mc_U, mc_W, mc_frames, mc_acc = mc_run(start.copy(), L, RC, T_MC, 0.1, 2000, 5, 4)
mc_p = DENSITY * T_MC + mc_W / (3 * L**3)
r_mc, g_mc = radial_distribution(mc_frames[::8])
mc = {"U": block_average(mc_U[40:] / N), "p": block_average(mc_p[40:])}
print(f"Monte Carlo at T* = {T_MC:.3f}: 2000 sweeps, {100 * mc_acc:.0f}% of moves accepted")
print("       U/N               p")
print(f"MD   {md['U'][0]:.3f} +- {md['U'][1]:.3f}   {md['p'][0]:.2f} +- {md['p'][1]:.2f}")
print(f"MC   {mc['U'][0]:.3f} +- {mc['U'][1]:.3f}   {mc['p'][0]:.2f} +- {mc['p'][1]:.2f}")
```

The chain is started from the last configuration of the molecular dynamics run and uses the temperature that this run had. The energy and the pressure agree within the errors.

```{code-cell} python
:tags: [hide-input]
# fig: lj_tagged
x_md = prod["frames"][:, 0, 0] - prod["frames"][0, 0, 0]
x_mc = mc_frames[:, 0, 0] - mc_frames[0, 0, 0]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"wspace": 0.38})
ax, bx, cx = axes
ax.plot(r_md, g_md, color=TEAL, label="molecular dynamics")
ax.plot(r_mc[::3], g_mc[::3], "o", color=ORANGE, ms=4, label="Monte Carlo")
ax.axhline(1, color=GRAY, lw=1)
ax.set_xlim(0.8, 4); ax.set_xlabel(r"distance $r/\sigma$"); ax.set_ylabel("$g(r)$")
ax.legend(loc="lower center", bbox_to_anchor=(1.8, 1.0), ncol=2)

bx.plot(t_run[:400], x_md[:400], color=TEAL, lw=1.4)
bx.set_xlabel(r"time $t/\tau$"); bx.set_ylabel(r"$x - x_0$ of one atom $/\sigma$")
cx.plot(5 * np.arange(1, 81), x_mc[:80], color=ORANGE, lw=1.4, drawstyle="steps-post")
cx.set_xlabel("sweeps"); cx.set_ylabel(r"$x - x_0$ of one atom $/\sigma$")
plt.show()
```

Fig. Molecular dynamics (teal) and Monte Carlo (orange) of the same liquid. Left: the radial distribution functions. Middle: one coordinate of one atom along the molecular dynamics trajectory. Right: the same coordinate along the Monte Carlo chain, recorded every five sweeps.

- **The two $g(r)$ fall on top of each other.** Time averages and chain averages sample the same distribution.
- **The trajectory is smooth.** The atom has a velocity, rattles in its cage and drifts.
- **The chain is a staircase.** The atom stays put until a move is accepted. The horizontal axis counts sweeps, and no rule turns it into a time or its spreading into a diffusion coefficient.

How large should the trial displacement be? Small moves are almost always accepted and lead nowhere. Large moves end on top of a neighbor and are rejected.

```{code-cell} python
:tags: [hide-input]
# fig: lj_step
deltas = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
accept, moved = [], []
for d in deltas:
    _, _, fr, acc = mc_run(start.copy(), L, RC, T_MC, d, 400, 5, 5)
    accept.append(acc)
    moved.append(np.mean(np.sum((fr[20:] - fr[:-20])**2, axis=-1)))     # after 100 sweeps

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.semilogx(deltas, accept, "o-", color=TEAL)
ax.set_xlabel(r"largest trial displacement $\delta/\sigma$"); ax.set_ylabel("fraction of moves accepted")
ax.set_ylim(0, 1)
bx.semilogx(deltas, moved, "o-", color=TEAL)
bx.set_xlabel(r"largest trial displacement $\delta/\sigma$")
bx.set_ylabel(r"$\langle\Delta r^2\rangle$ after 100 sweeps $/\sigma^2$")
bx.set_ylim(0, None)
for a in (ax, bx):
    a.set_xticks(deltas); a.set_xticklabels([f"{d:g}" for d in deltas]); a.minorticks_off()
plt.show()
print("delta     " + "  ".join(f"{d:5.2f}" for d in deltas))
print("accepted  " + "  ".join(f"{a:5.2f}" for a in accept))
```

Fig. Tuning the Monte Carlo move in the liquid. Left: the fraction of accepted moves against the largest trial displacement. Right: how far the atoms have moved after 100 sweeps.

- **Acceptance falls steadily with the size of the move**, from nearly all to nearly none.
- **The distance covered has a maximum** near $\delta = 0.1$ to $0.2\,\sigma$, where 15 to 40% of the moves are accepted.
- **A high acceptance is not the goal.** The goal is to move through configuration space with the least computing.

### Molecular dynamics or Monte Carlo?

:::{list-table}
:header-rows: 1
:widths: 20 40 40

* - property
  - molecular dynamics
  - Monte Carlo
* - what it produces
  - a trajectory in real time
  - a chain of configurations with no time
* - ensemble
  - constant energy; a thermostat gives constant temperature
  - constant temperature by construction
* - what it needs
  - forces, an integrator, a time step
  - energies and a rule for trial moves
* - what it gives
  - structure, thermodynamics and dynamics: diffusion, viscosity, rates
  - structure and thermodynamics
* - its freedom
  - all atoms move together, which suits dense liquids and large molecules
  - any move that obeys detailed balance: swaps, insertions, cluster moves
:::

For this liquid the two methods cost about the same per independent configuration. The choice is made by the question. Dynamics needs molecular dynamics. Problems in which the natural motion is too slow, such as mixing two species, the coexistence of phases or an open system, are often easier with moves that no molecule could make.

:::{tip} **Going further: forces from the energy alone**
:class: dropdown

The Lennard-Jones force above was written out by hand from the potential. For a complicated energy function this is laborious, and it is not needed. **Automatic differentiation** computes exact derivatives of any function that a program can evaluate, at a cost comparable to one evaluation. Given only $U(\mathbf r^N; \theta)$ it supplies the forces $-\partial U/\partial\mathbf r_i$, the pressure through $\partial U/\partial V$, and the derivatives of averages with respect to the parameters $\theta$ of the model. This is the basis of differentiable simulation and of the machine-learned potentials of [Theoretical Biophysics 2.5](https://dpotoyan.github.io/TheoBiophys/coarse-graining/).

:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - reduced units
  - $T^* = k_BT/\varepsilon$, $\ \tau = \sigma\sqrt{m/\varepsilon}$
  - one run for all Lennard-Jones substances
* - minimum image
  - $\mathbf r_{ij} \to \mathbf r_{ij} - L\,\mathrm{round}(\mathbf r_{ij}/L)$, $\ r_c \le L/2$
  - each atom sees the nearest copy of every other
* - tail corrections
  - $U_{\rm tail}/N\varepsilon = \tfrac83\pi n^*\big[\tfrac{1}{3r_c^9} - \tfrac{1}{r_c^3}\big]$
  - the attraction beyond the cutoff, with $g = 1$
* - block averages
  - $\sigma_{\bar A} = s_b/\sqrt{n_b}$
  - an error bar without knowing the correlation time
* - mean squared displacement
  - $\langle\lvert\mathbf r(t) - \mathbf r(0)\rvert^2\rangle \to 6Dt$
  - free flight, then diffusion
* - Metropolis rule
  - $p_{\rm acc} = \min(1, e^{-\Delta U/k_BT})$
  - the same averages, with no forces and no clock
:::

Further reading: D. Frenkel and B. Smit, *Understanding Molecular Simulation*, chapters 3 and 4; M. P. Allen and D. J. Tildesley, *Computer Simulation of Liquids*, chapters 1 to 3; A. Rahman, Phys. Rev. **136**, A405 (1964); J. K. Johnson, J. A. Zollweg and K. E. Gubbins, Mol. Phys. **78**, 591 (1993), for the equation of state of the Lennard-Jones fluid.

Every average so far was a mechanical quantity, something that has a value in each configuration. A free energy does not, since it is a property of the whole distribution. Lecture 5.6 shows how to compute free-energy differences.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Krypton for free

For krypton, $\sigma = 0.363$ nm, $\varepsilon/k_B = 164$ K and $m = 83.8$ u. The simulation on this page ran at $T^* = 0.71$, $n^* = 0.84$ and gave $D^* = 0.030$. Which state of krypton is this, and what is the diffusion coefficient there?

:::{admonition} **Solution**
:class: dropdown solution

The temperature is $T = 0.71\times164\ \mathrm{K} = 116$ K. The number density is $n = 0.84/\sigma^3 = 0.84/(0.0478\ \mathrm{nm^3}) = 17.6\ \mathrm{nm^{-3}}$. An atom has a mass of $83.8\ \mathrm{u} = 1.39\times10^{-25}$ kg, so the mass density is

$$
17.6\times10^{27}\ \mathrm{m^{-3}}\times1.39\times10^{-25}\ \mathrm{kg} = 2.44\ \mathrm{g/cm^3}
$$

This is liquid krypton at its triple point (116 K, 2.45 g/cm³). The unit of time is

$$
\tau = \sigma\sqrt{\frac{m}{\varepsilon}} = 3.63\times10^{-10}\ \mathrm{m}\,\sqrt{\frac{1.39\times10^{-25}\ \mathrm{kg}}{2.26\times10^{-21}\ \mathrm{J}}} = 2.85\ \mathrm{ps}
$$

so $\sigma^2/\tau = 4.6\times10^{-8}\ \mathrm{m^2/s}$ and

$$
D = 0.030\times4.6\times10^{-8}\ \mathrm{m^2/s} = 1.4\times10^{-9}\ \mathrm{m^2/s}
$$

which is $1.4\times10^{-5}\ \mathrm{cm^2/s}$.
No new simulation was needed. The reduced state is the same, so every reduced result carries over.
:::

#### Problem 2: How small can the box be?

(a) What is the smallest number of atoms on a face-centered cubic lattice that allows a cutoff of $2.5\,\sigma$ at $n^* = 0.84$? (b) Without periodic boundaries, what fraction of the atoms of a cube of $10\times10\times10$ atoms is at the surface? (c) Name one property that a periodic box of 108 atoms cannot give correctly.

:::{admonition} **Solution**
:class: dropdown solution

(a) The cutoff requires $L \ge 2r_c = 5\,\sigma$, so $N = n^*L^3 \ge 0.84\times125 = 105$. A face-centered cubic lattice of $m^3$ cells holds $4m^3$ atoms: 32, 108, 256, 500, 864. The smallest that fits is 108. That is why so many early simulations used 108 atoms.

(b) The inner atoms form a cube of $8\times8\times8 = 512$. The surface holds $1000 - 512 = 488$ atoms, 49%. Even $10^6$ atoms would have 6% at the surface. Periodic boundaries bring this to zero.

(c) Anything with a length scale beyond $L/2 = 2.5\,\sigma$: the decay of $g(r)$ at large distance, the structure factor at small wave vector, and with it the compressibility from the fluctuation formula of Lecture 5.2. Close to a critical point, where the correlation length grows, the box is always too small.
:::

#### Problem 3: The tail of the pressure

Starting from the pressure equation of Lecture 5.2, $p = nk_BT - \tfrac{n^2}{6}\int_0^\infty r\,u'(r)\,g(r)\,4\pi r^2dr$, derive the tail correction of the pressure for the Lennard-Jones potential.

:::{admonition} **Solution**
:class: dropdown solution

Beyond the cutoff $g = 1$, so the missing part is

$$
p_{\rm tail} = -\frac{2\pi n^2}{3}\int_{r_c}^\infty r^3u'(r)\,dr
$$

In reduced units $u'(r) = 4(-12r^{-13} + 6r^{-7})$, so $r^3u' = -48r^{-10} + 24r^{-4}$ and

$$
\int_{r_c}^\infty r^3u'(r)\,dr = -\frac{48}{9r_c^{9}} + \frac{24}{3r_c^{3}} = -\frac{16}{3r_c^{9}} + \frac{8}{r_c^{3}}
$$

Multiplying by $-2\pi n^2/3$,

$$
p_{\rm tail} = \frac{16\pi n^2}{3}\Big[\frac{2}{3r_c^{9}} - \frac{1}{r_c^{3}}\Big]
$$

The correction grows as the square of the density, since it counts pairs. At $n^* = 0.84$ and $r_c = 2.5$ it is $-0.75$, and at the density of the gas, $n^* = 0.05$, only $-0.003$.
:::

#### Problem 4: When does flight become diffusion?

For the liquid of this page, $T^* = 0.71$ and $D^* = 0.030$. (a) Find the time at which the two limiting forms of the mean squared displacement are equal. (b) How far has an atom moved by then? (c) Convert both numbers to argon.

:::{admonition} **Solution**
:class: dropdown solution

(a) In reduced units $m = 1$ and $k_BT = T^*$. Setting $3T^*t^2 = 6D^*t$,

$$
t_c = \frac{2D^*}{T^*} = \frac{2\times0.030}{0.71} = 0.085\,\tau
$$

(b) The displacement at that time is $\sqrt{6D^*t_c} = \sqrt{6\times0.030\times0.085} = 0.124\,\sigma$.

(c) For argon, $t_c = 0.085\times2.16\ \mathrm{ps} = 0.18$ ps and the distance is $0.124\times0.34\ \mathrm{nm} = 0.04$ nm. An atom in the liquid flies freely for an eighth of its own diameter. The gap between neighbors is that small: the first peak of $g(r)$ is at $1.1\,\sigma$, and the cores touch at about $1.0\,\sigma$. In the gas at 1 bar the same atom would fly 70 nm between collisions.
:::

#### Problem 5: A heat capacity from the wobble of the temperature

In one production run of 500 atoms the temperature fluctuated by 2.3% of its mean. Use the formula of Lebowitz, Percus and Verlet to estimate the heat capacity of the liquid, and compare with liquid argon, whose $C_V$ near the triple point is about 2.4 $R$.

:::{admonition} **Solution**
:class: dropdown solution

From $\sigma_T^2/T^2 = (2/3N)(1 - 3k_B/2c_V)$,

$$
\begin{gathered}
1 - \frac{3k_B}{2c_V} = \frac{3N}{2}\,\frac{\sigma_T^2}{T^2} = 750\times(0.023)^2 = 0.40 \\[1ex]
c_V = \frac{1.5\,k_B}{1 - 0.40} = 2.5\,k_B
\end{gathered}
$$

The estimate agrees with the measured value to within 5%, which is as well as the statistics allow: a variance converges more slowly than a mean, and a 5% error in $\sigma_T$ becomes 7% in $c_V$ after the subtraction. Of the 2.4 $k_B$ per atom, 1.5 is kinetic, and the rest is the potential energy that the liquid takes up as it expands its cages. A harmonic solid would have 3 and an ideal gas 1.5.
:::

#### Problem 6: A thermostat and the diffusion coefficient

Repeat the production run with the Langevin thermostat left on, with friction rates $\gamma = 0.1$, 1 and 10 in units of $1/\tau$. (a) Compare the mean temperature, the energy and $g(r)$ with the run at constant energy. (b) Measure $D$ for each $\gamma$ and compare with the estimate of Lecture 5.4, Problem 5. (c) Which run would you report for the structure, and which for the diffusion coefficient?

#### Problem 7: Hard spheres by Monte Carlo

For hard spheres the Metropolis rule is: reject a move that creates an overlap, accept every other. (a) Change `mc_run` to simulate hard spheres of diameter $\sigma$ at packing fractions 0.2, 0.3 and 0.4. (b) Measure $g(r)$ and extrapolate it to contact. (c) Obtain the pressure from the contact value, $p/nk_BT = 1 + 4\eta\,g(\sigma^+)$, and compare with the Carnahan-Starling equation of Lecture 5.2. (d) Why can this system not be simulated with the velocity Verlet integrator?

#### Problem 8: Project: what does the diffusion coefficient depend on?

Use the functions of this page.

(a) **Temperature.** At $n^* = 0.84$, measure $D$ at five temperatures between $T^* = 0.7$ and 1.5. Plot $\ln D$ against $1/T^*$. Is there an activation energy, and how does it compare with $\varepsilon$?

(b) **Density.** At $T^* = 1.5$, measure $D$ from $n^* = 0.1$ to 0.9. At low density compare with the kinetic theory of a dilute gas, in which $D \propto 1/n$.

(c) **Box size.** At the state point of this page, repeat the run with 108, 256 and 500 atoms. Plot $D$ against $1/L$ and extrapolate to an infinite box.

(d) **Error bars.** Give each $D$ an error from the scatter over blocks of the trajectory, and state which of the trends above are significant.
