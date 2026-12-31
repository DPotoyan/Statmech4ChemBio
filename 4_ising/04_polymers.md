---
kernelspec:
  name: python3
  display_name: Python 3
---

# Polymers and Phase Separation

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/04_polymers.html)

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

- A magnet, a lattice gas, a mixture and a polymer solution are **one lattice model**. In a mixture the composition $\phi$ is conserved, and the chemical potential takes the place of the field $h$.
- The **Flory-Huggins free energy** is the mean-field free energy of chains of $N$ segments on a lattice. Connecting the segments divides the mixing entropy of the polymer by $N$.
- The slope of $f(\phi)$ is the **exchange chemical potential** and the intercept of its tangent is minus the **osmotic pressure**. Two phases coexist when both are equal: the **common tangent**.
- The **binodal** bounds the region where two phases are the equilibrium state. The **spinodal**, $f'' = 0$, bounds the region where the uniform mixture is unstable.
- Long chains demix easily: $\chi_c = \tfrac12(1 + 1/\sqrt N)^2$ at $\phi_c = 1/(1 + \sqrt N)$, and the dilute phase is emptied exponentially in $N$.
- Inside the spinodal a mixture separates everywhere at once, by **spinodal decomposition**. Between binodal and spinodal it must wait for a **nucleus**.

:::

### Why chains demix so easily

Two small molecules that dislike each other a little still mix, because the entropy of mixing wins. String the same molecules into chains and they separate. Small molecules demix when the cost of an unlike contact, measured by a parameter $\chi$, exceeds 2. Two polymers of a thousand segments each demix at a thousandth of that. Proteins and RNA in a cell condense into droplets through attractions much weaker than $k_BT$ per residue.

```{code-cell} python
:tags: [hide-input]
# fig: pol_binodals
from scipy.optimize import brentq

def f_fh(phi, chi, N):
    """Flory-Huggins free energy of mixing per site, in units of k_B T."""
    return phi / N * np.log(phi) + (1 - phi) * np.log1p(-phi) + chi * phi * (1 - phi)

def slope(u, chi, N):
    """f'(phi), the exchange chemical potential, as a function of u = ln(phi)."""
    phi = np.exp(u)
    return (u + 1) / N - np.log1p(-phi) - 1 + chi * (1 - 2 * phi)

def intercept(u, chi, N):
    """f - phi f', minus the osmotic pressure, as a function of u = ln(phi)."""
    phi = np.exp(u)
    return np.log1p(-phi) + phi * (1 - 1 / N) + chi * phi**2

def critical_point(N):
    return 1 / (1 + np.sqrt(N)), 0.5 * (1 + 1 / np.sqrt(N))**2

def spinodal(chi, N):
    """The two roots of f'' = 1/(N phi) + 1/(1 - phi) - 2 chi = 0."""
    b = 2 * chi * N + 1 - N
    root = np.sqrt(b * b - 8 * chi * N)
    return (b - root) / (4 * chi * N), (b + root) / (4 * chi * N)

def binodal(chi, N):
    """Common tangent above the critical chi: returns ln(phi_dilute) and phi_dense."""
    s1, s2 = spinodal(chi, N)
    def partner(p2):                       # the dilute composition with the same slope as p2
        target = slope(np.log(p2), chi, N)
        low = N * (target + 1 - chi + np.log1p(-s1)) - 2
        g = lambda u: slope(u, chi, N) - target
        return brentq(g, low, np.log(s1), maxiter=500) if g(np.log(s1)) > 0 else np.log(s1)
    top = brentq(lambda p: slope(np.log(p), chi, N) - slope(np.log(s1), chi, N), s2, 1 - 1e-13)
    p2 = brentq(lambda p: intercept(np.log(p), chi, N) - intercept(partner(p), chi, N),
                s2 * (1 + 1e-12), top * (1 - 1e-12))
    return partner(p2), p2

N_list = (1, 10, 100, 1000)
N_colors = dict(zip(N_list, (TEAL, PURPLE, ORANGE, CARDINAL)))
curves = {}
for N in N_list:
    phi_c, chi_c = critical_point(N)
    chi_grid = chi_c * (1 + np.geomspace(2e-4, 3.2 / chi_c - 1, 90))
    coex = np.array([binodal(chi, N) for chi in chi_grid])
    spin = np.array([spinodal(chi, N) for chi in chi_grid])
    curves[N] = (chi_grid, np.exp(coex[:, 0]), coex[:, 1], spin[:, 0], spin[:, 1])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
for N in N_list:
    chi_grid, p1, p2, s1, s2 = curves[N]
    phi_c, chi_c = critical_point(N)
    ax.plot(np.r_[p1[::-1], phi_c, p2], np.r_[chi_grid[::-1], chi_c, chi_grid], color=N_colors[N], label=f"$N = {N}$")
    ax.plot(np.r_[s1[::-1], phi_c, s2], np.r_[chi_grid[::-1], chi_c, chi_grid], color=N_colors[N], lw=1.2, ls="--")
    ax.plot(phi_c, chi_c, "o", color="black", ms=4.5, zorder=5)
ax.axhline(0.5, color=GRAY, lw=1, ls=":")
ax.text(0.98, 0.42, "$\\chi = 1/2$", color=GRAY, fontsize=11, ha="right", va="top")
ax.text(0.55, 2.7, "two phases", fontsize=12, ha="center"); ax.text(0.45, 0.385, "one phase", fontsize=12, ha="center", va="center")
ax.set_xlim(0, 1); ax.set_ylim(0.3, 3.0)
ax.set_xlabel("polymer volume fraction, $\\phi$"); ax.set_ylabel("interaction parameter, $\\chi$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, columnspacing=0.9, handlelength=1.1, fontsize=11)
NN = np.geomspace(1, 1e4, 200)
bx.plot(NN, critical_point(NN)[1], color=CARDINAL); bx.plot(NN, critical_point(NN)[0], color=TEAL)
bx.axhline(0.5, color=GRAY, lw=1, ls=":")
bx.text(30, 0.78, "$\\chi_c$", color=CARDINAL, fontsize=13); bx.text(30, 0.25, "$\\phi_c$", color=TEAL, fontsize=13)
bx.set_xscale("log"); bx.set_ylim(0, 2.1); bx.set_xlabel("chain length, $N$"); bx.set_ylabel("critical point")
plt.show()
for N in N_list:
    print(f"N = {N:4d}: phi_c = {critical_point(N)[0]:.3f}, chi_c = {critical_point(N)[1]:.3f}")
```

Fig. Phase diagrams of chains of $N$ segments in a solvent, from the theory of this lecture. Left: binodals (solid) and spinodals (dashed) for four chain lengths. Black dots: critical points. Dotted: $\chi = 1/2$. Right: the critical interaction parameter $\chi_c$ (red) and the critical composition $\phi_c$ (teal) against chain length.

- **$\chi$ is the cost of a contact** between a segment and a solvent molecule, in units of $k_BT$. For most pairs it falls on heating, so up in the diagram is cooling.
- **Monomers need $\chi > 2$ to separate.** Chains of a thousand segments separate just above $\chi = 1/2$, almost four times less.
- **The diagram becomes lopsided.** The critical point moves toward pure solvent, and the dilute branch of the binodal runs into the axis.

The questions of this lecture:

- **What changes in the lattice theory of a mixture** when the molecules of one kind are connected into chains?
- **What decides the two compositions that coexist** when the free energy has no symmetry to help?
- **How does a mixture separate**, and why does it matter whether it is inside the spinodal?

### One lattice, four models

The Ising model of [Lecture 4.1](00_phase_transitions.md) has a variable with two values on every site. What the two values stand for is a matter of reading.

:::{list-table}
:header-rows: 1
:widths: 20 26 26 28

* - model
  - on each site
  - order parameter
  - its conjugate field
* - magnet
  - spin up or down
  - magnetization $m$
  - field $h$
* - lattice gas
  - a molecule, or nothing
  - density $\phi = (1 + m)/2$
  - chemical potential $\mu$
* - binary mixture
  - molecule A or B
  - composition $\phi$
  - exchange chemical potential
* - polymer solution
  - a chain segment, or solvent
  - volume fraction $\phi$
  - exchange chemical potential
:::

The mean-field free energy is the same in all four. [Lecture 4.4](03_MF.md) ended with it, written for a mixture:

$$
\frac{f(\phi)}{k_BT} = \phi\ln\phi + (1 - \phi)\ln(1 - \phi) + \chi\,\phi(1 - \phi)
$$

One thing does differ, and it decides how the phase transition looks.

- **In a magnet the field is set and the magnetization answers.** Below $T_c$ the magnetization jumps when $h$ changes sign.
- **In a mixture the composition is set.** Molecules are not created by cooling. A mixture prepared between the two minima of $f$ cannot jump to one of them. It splits into two phases, and the amounts of the two adjust so that the total composition is kept.
- **The chemical potential is the field of a mixture.** It is not set from outside. It takes whatever value makes the two phases agree.

A polymer brings one new thing to the lattice. A chain of $N$ segments occupies $N$ connected sites. As a shape it is a random walk on the lattice, of size $bN^{1/2}$ for segments of length $b$ ([Lecture 1.3](../1_stats/RandomWalk.md)). For the thermodynamics of a solution the shape matters less than the connection: $N$ segments now move as one object.

### The Flory-Huggins free energy

Fill a lattice of $M$ sites with $n_p$ chains of $N$ segments and $n_s$ solvent molecules, $M = n_s + Nn_p$. The chains fill the fraction $\phi = Nn_p/M$ of the sites. Flory and Huggins counted the arrangements in the mean-field way: every site is taken to be occupied by a segment with probability $\phi$, whatever its neighbors are.

:::{important} **Flory-Huggins free energy of mixing**

$$
\frac{f(\phi)}{k_BT} = \frac{\phi}{N}\ln\phi + (1 - \phi)\ln(1 - \phi) + \chi\,\phi(1 - \phi)
$$

$$
\chi = \frac{q}{k_BT}\Big[\varepsilon_{ps} - \frac{\varepsilon_{pp} + \varepsilon_{ss}}{2}\Big]
$$

- $f$: the free energy of mixing per lattice site. $\phi$: the volume fraction of polymer. $N$: the number of segments in a chain.
- $(\phi/N)\ln\phi$: the entropy of placing the chains. There are only $M\phi/N$ of them, so this term is $N$ times smaller than for free segments.
- $(1 - \phi)\ln(1 - \phi)$: the entropy of the solvent, unchanged.
- $\chi$: the **interaction parameter**. $\varepsilon_{ps}$, $\varepsilon_{pp}$, $\varepsilon_{ss}$ are the energies of the three kinds of contact and $q$ is the number of neighbors of a site.
:::

:::{tip} **Going further: counting chains on a lattice**
:class: dropdown

**Place the chains one at a time.** With $j$ chains on the lattice, $M - jN$ sites are free. The first segment of the next chain has $M - jN$ choices. Each later segment must sit next to the one before, on one of $q - 1$ sites, and that site is free with probability $(M - jN)/M$. This is the mean-field step: the occupied sites are taken to be spread evenly. The number of ways to place chain $j + 1$ is

$$
\nu_{j+1} = (M - jN)\Big[(q - 1)\frac{M - jN}{M}\Big]^{N - 1}
$$

**Multiply over the chains** and divide by $n_p!$, because the chains are identical. With $(M - jN)^N \approx (M - jN)!/(M - jN - N)!$ the product telescopes:

$$
\Omega = \frac{1}{n_p!}\prod_{j=0}^{n_p - 1}\nu_{j+1} = \Big(\frac{q - 1}{M}\Big)^{n_p(N - 1)}\frac{M!}{n_s!\,n_p!}
$$

**Subtract the unmixed state.** Pure solvent has one arrangement. Pure polymer is the same formula with $n_s = 0$ and $M = Nn_p$. Stirling's formula ([Appendix A1](../appendix_a/a1_gaussian.md)) and some cancellation leave

$$
\frac{\Delta S_{\rm mix}}{k_B} = \ln\frac{\Omega}{\Omega_{\rm pure}} = -n_p\ln\phi - n_s\ln(1 - \phi)
$$

The factor $q - 1$ and everything about the shape of a chain are the same in the solution and in the pure polymer, and drop out. Per site, with $n_p = M\phi/N$ and $n_s = M(1 - \phi)$, this is the entropy in the box.

**The energy.** A segment has about $q$ neighbors, and in a random mixture a fraction $1 - \phi$ of them are solvent. There are $Mq\,\phi(1 - \phi)$ contacts between segment and solvent. Each one was made from half a segment-segment contact and half a solvent-solvent contact, so

$$
\frac{\Delta E_{\rm mix}}{M} = q\,\phi(1 - \phi)\Big[\varepsilon_{ps} - \frac{\varepsilon_{pp} + \varepsilon_{ss}}{2}\Big] = k_BT\,\chi\,\phi(1 - \phi)
$$
:::

```{code-cell} python
:tags: [hide-input]
# fig: pol_free_energy
phi = np.linspace(1e-4, 1 - 1e-4, 800)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": 0.3})
for N, col, (x, y) in [(1, TEAL, (0.5, 0.72)), (10, PURPLE, (0.52, 0.47)), (100, ORANGE, (0.62, 0.26))]:
    ax.plot(phi, -f_fh(phi, 0.0, N), color=col)
    ax.text(x, y, f"$N = {N}$", color=col, fontsize=12, ha="center")
ax.set_xlabel("polymer volume fraction, $\\phi$"); ax.set_ylabel("mixing entropy per site, $s/k_B$"); ax.set_ylim(0, 0.8)
for chi, col in [(0.4, TEAL), (0.605, PURPLE), (0.8, CARDINAL)]:
    bx.plot(phi, f_fh(phi, chi, 100), color=col, label=f"$\\chi = {chi}$")
bx.set_xlabel("polymer volume fraction, $\\phi$"); bx.set_ylabel("$f/k_BT$")
bx.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, columnspacing=1.0, handlelength=1.2, fontsize=11)
plt.show()
```

Fig. Left: the entropy of mixing per site for monomers and for chains of 10 and 100 segments. Right: the Flory-Huggins free energy for $N = 100$ below, at and above the critical value of $\chi$.

- **Chains have little entropy to gain by mixing.** For $N = 100$ nearly all of it comes from the solvent, and the curve is lopsided.
- **A small $\chi$ is then enough** to bend the free energy the other way. The bend is hard to see on this scale. The construction of the next two sections makes it visible.

### Chemical potential and osmotic pressure

The magnet had a field conjugate to $m$. What is conjugate to $\phi$? Add one chain to the solution, or one solvent molecule, and ask how the free energy changes. Both answers are contained in the curve $f(\phi)$.

:::{important} **Reading $f(\phi)$**

$$
\mu_{\rm ex} = f'(\phi), \qquad \Pi\,v_0 = \phi\,f'(\phi) - f(\phi)
$$

- $\mu_{\rm ex}$: the **exchange chemical potential**, the free energy change when a segment replaces a solvent molecule. In terms of the chemical potentials of a chain and of the solvent, $\mu_{\rm ex} = \mu_p/N - \mu_s$.
- $\Pi$: the **osmotic pressure**, the pressure that must be put on the solution to keep pure solvent from flowing in through a membrane. $v_0$: the volume of a site.
- **In a picture:** $\mu_{\rm ex}$ is the slope of the tangent to $f$ at $\phi$, and $-\Pi v_0$ is where that tangent meets the axis $\phi = 0$.
- For the lattice gas, where the solvent is empty space, $\mu_{\rm ex}$ is the chemical potential and $\Pi$ is the pressure.
:::

For the Flory-Huggins free energy the osmotic pressure is

$$
\frac{\Pi v_0}{k_BT} = -\ln(1 - \phi) - \Big(1 - \frac1N\Big)\phi - \chi\phi^2 = \frac{\phi}{N} + \Big(\frac12 - \chi\Big)\phi^2 + \frac{\phi^3}{3} + \dots
$$

- **The first term is van 't Hoff's law**, the ideal gas law for the chains: $\phi/N$ is the number of chains per site.
- **The second is the interaction of pairs of segments.** Its coefficient vanishes at $\chi = 1/2$, the **theta point**. Below it the segments repel on balance (a good solvent). Above it they attract (a poor solvent).
- **The third keeps the solution from collapsing** when the second is negative.

:::{tip} **Going further: the chemical potentials from $F(n_s, n_p)$**
:class: dropdown

The free energy of mixing of the whole lattice is $F = M f(\phi)$ with $M = n_s + Nn_p$ and $\phi = Nn_p/M$.

**Add a solvent molecule.** $M$ grows by 1 and $\phi$ changes by $-\phi/M$:

$$
\mu_s - \mu_s^\circ = \frac{\partial F}{\partial n_s} = f - \phi f'
$$

**Add a chain.** $M$ grows by $N$ and $\phi$ changes by $N(1 - \phi)/M$:

$$
\mu_p - \mu_p^\circ = \frac{\partial F}{\partial n_p} = N\big[f + (1 - \phi)f'\big]
$$

**Combine.** Dividing the second by $N$ and subtracting the first gives $\mu_p/N - \mu_s = f'$, up to a constant. The first is the osmotic pressure: the solvent in the solution has a lower chemical potential than pure solvent, and a pressure $\Pi$ on the solution raises it by $\Pi v_0$ to restore the balance, so $\Pi v_0 = -(\mu_s - \mu_s^\circ) = \phi f' - f$.

**For Flory-Huggins**, in units of $k_BT$:

$$
\mu_s - \mu_s^\circ = \ln(1 - \phi) + \Big(1 - \frac1N\Big)\phi + \chi\phi^2
$$

$$
\mu_p - \mu_p^\circ = \ln\phi - (N - 1)(1 - \phi) + \chi N(1 - \phi)^2
$$

The chain's chemical potential has $\ln\phi$ for one object and an interaction term $N$ times that of a segment. This is why long chains are so sensitive to $\chi$.
:::

### Coexistence: the common tangent

Two phases in contact exchange solvent and polymer until neither gains by moving. Each chemical potential must then be the same in both phases.

:::{important} **Coexistence of two phases**

$$
f'(\phi_1) = f'(\phi_2), \qquad f(\phi_1) - \phi_1f'(\phi_1) = f(\phi_2) - \phi_2f'(\phi_2)
$$

- The first equation: equal exchange chemical potential. The second: equal osmotic pressure.
- Together they say that **one straight line is tangent to $f$ at both compositions**, the common tangent.
- $\phi_1$ and $\phi_2$ as functions of $\chi$ trace the **binodal**.
- **Lever rule:** a mixture of overall composition $\phi$ between them puts the fraction $(\phi - \phi_1)/(\phi_2 - \phi_1)$ of its volume in phase 2.
:::

```{code-cell} python
:tags: [hide-input]
# fig: pol_common_tangent
N, chi = 10, 1.1
u1, p2 = binodal(chi, N); p1 = np.exp(u1); s1, s2 = spinodal(chi, N)
mu_coex, pi_coex = slope(u1, chi, N), -intercept(u1, chi, N)
phi = np.linspace(1e-4, 0.85, 1500)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"wspace": 0.4})
ax, bx, cx = axes
ax.plot(phi, f_fh(phi, chi, N), color=TEAL)
ax.plot([0, 0.85], [-pi_coex, -pi_coex + mu_coex * 0.85], color=GRAY, lw=1.3)
ax.plot([p1, p2], [f_fh(p1, chi, N), f_fh(p2, chi, N)], "o", color=CARDINAL, ms=6)
ax.axvspan(s1, s2, color=CARDINAL, alpha=0.1, lw=0)
ax.text(0.295, -0.19, "unstable", color=CARDINAL, fontsize=11, ha="center")
ax.set_xlabel("$\\phi$"); ax.set_ylabel("$f/k_BT$"); ax.set_xlim(0, 0.85)
bx.plot(phi, slope(np.log(phi), chi, N), color=TEAL)
bx.axhline(mu_coex, color=GRAY, lw=1.3)
bx.plot([p1, p2], [mu_coex, mu_coex], "o", color=CARDINAL, ms=6)
loop = (phi >= p1) & (phi <= p2)
bx.fill_between(phi[loop], slope(np.log(phi[loop]), chi, N), mu_coex, color=ORANGE, alpha=0.25, lw=0)
bx.set_xlabel("$\\phi$"); bx.set_ylabel("$\\mu_{\\rm ex}/k_BT$"); bx.set_xlim(0, 0.85); bx.set_ylim(mu_coex - 0.12, mu_coex + 0.12)
cx.plot(phi, -intercept(np.log(phi), chi, N), color=TEAL)
cx.axhline(pi_coex, color=GRAY, lw=1.3)
cx.plot([p1, p2], [pi_coex, pi_coex], "o", color=CARDINAL, ms=6)
cx.set_xlabel("$\\phi$"); cx.set_ylabel("$\\Pi v_0/k_BT$"); cx.set_xlim(0, 0.85); cx.set_ylim(-0.04, 0.05)
plt.show()
print(f"N = {N}, chi = {chi}: coexisting phases at phi = {p1:.4f} and {p2:.3f}")
print(f"  exchange chemical potential {mu_coex:.4f} k_BT in both")
print(f"  osmotic pressure {pi_coex:.5f} k_BT/v0 in both")
print(f"  spinodal at phi = {s1:.3f} and {s2:.3f}")
```

Fig. Coexistence for $N = 10$ and $\chi = 1.1$. Left: the free energy (teal) and its common tangent (gray). Red dots: the two coexisting compositions. Shaded: the unstable region between the spinodal points. Middle: the exchange chemical potential. Gray: its value at coexistence. The two orange areas are equal. Right: the osmotic pressure.

- **Between the dots the tangent lies below the curve.** A mixture there lowers its free energy by splitting into the two compositions at the dots.
- **The chemical potential makes a loop**, as the pressure of the van der Waals fluid did in [Lecture 2.3](../2_thermo/03_Potentials.md). The coexistence value cuts it into equal areas. This is Maxwell's construction, and it is the common tangent in another form.
- **The dilute phase is nearly pure solvent**, 2% polymer against 65%, and its osmotic pressure is close to zero.

:::{tip} **Going further: why the tangent, and what it says about $f$**
:class: dropdown

**Split the mixture.** Put a fraction $x$ of the sites into a phase of composition $\phi_2$ and the rest into a phase of composition $\phi_1$. The polymer is conserved:

$$
\phi = (1 - x)\,\phi_1 + x\,\phi_2
$$

**The free energy per site of the split mixture** is the same average of the two free energies:

$$
f_{\rm split} = (1 - x)\,f(\phi_1) + x\,f(\phi_2)
$$

Both are linear in $x$. So $f_{\rm split}$ against $\phi$ is the straight line from $(\phi_1, f(\phi_1))$ to $(\phi_2, f(\phi_2))$: the chord.

**Minimize.** Splitting pays wherever a chord passes below the curve. The lowest chord is the one that cannot be lowered by moving either end, and that is the line tangent to the curve at both ends. Setting the derivatives of $f_{\rm split}$ with respect to $\phi_1$ and $\phi_2$ to zero at fixed $\phi$ gives the two equations in the box. Solving the conservation law for $x$ gives the lever rule.

**The equilibrium free energy is the convex envelope.** Between $\phi_1$ and $\phi_2$ the free energy of the system is the tangent line, not the mean-field curve. The curve with its hump is the free energy of a mixture that is forced to stay uniform. In the language of [Appendix A6](../appendix_a/a6_large_deviations.md), $M[f(\phi) - f_{\rm tangent}(\phi)]/k_BT$ is the rate function for the composition of a uniform region of $M$ sites. It vanishes at the two coexisting compositions, and the probability of anything between them is exponentially small in $M$ unless the region splits. Taking the convex envelope is the Legendre transform done twice ([Appendix A5](../appendix_a/a5_legendre.md)).
:::

### Spinodal and critical point

The common tangent says where separation pays. It does not say whether a uniform mixture can find its way there. That is decided by the curvature. Where $f'' > 0$ a small ripple in composition raises the free energy and dies out. Where $f'' < 0$ it lowers the free energy and grows.

:::{important} **Spinodal and critical point**

$$
\chi_s(\phi) = \frac12\Big[\frac{1}{N\phi} + \frac{1}{1 - \phi}\Big]
$$

$$
\phi_c = \frac{1}{1 + \sqrt N}, \qquad \chi_c = \frac12\Big(1 + \frac{1}{\sqrt N}\Big)^2
$$

- $\chi_s(\phi)$: the **spinodal**, where $f''(\phi) = 0$. For $\chi > \chi_s$ the uniform mixture is unstable.
- $(\phi_c, \chi_c)$: the **critical point**, the lowest point of the spinodal. Binodal and spinodal touch there.
- **Between binodal and spinodal** the mixture is metastable. Separation pays, and small ripples still die out.
- $N = 1$ gives $\phi_c = \tfrac12$ and $\chi_c = 2$, the symmetric mixture of Lecture 4.4.
:::

:::{tip} **Going further: finding the critical point**
:class: dropdown

**The curvature** of the Flory-Huggins free energy is

$$
\frac{f''(\phi)}{k_BT} = \frac{1}{N\phi} + \frac{1}{1 - \phi} - 2\chi
$$

Setting it to zero and solving for $\chi$ gives $\chi_s(\phi)$.

**The lowest point of the spinodal** is where $d\chi_s/d\phi = 0$, which is the same as $f''' = 0$:

$$
-\frac{1}{N\phi^2} + \frac{1}{(1 - \phi)^2} = 0 \qquad\Longrightarrow\qquad \frac{1 - \phi_c}{\phi_c} = \sqrt N
$$

**Insert** $1/N\phi_c = (1 + \sqrt N)/N$ and $1/(1 - \phi_c) = (1 + \sqrt N)/\sqrt N$ into $\chi_s$:

$$
\chi_c = \frac{1 + \sqrt N}{2}\Big[\frac1N + \frac{1}{\sqrt N}\Big] = \frac12\Big(1 + \frac{1}{\sqrt N}\Big)^2
$$

**Near the critical point** the free energy, expanded in $\phi - \phi_c$, has the Landau form of Lecture 4.4, with $\chi_c - \chi$ in the place of $t$. A term linear in $\phi - \phi_c$ is allowed and changes nothing, because the composition is fixed. So the binodal opens as $(\chi - \chi_c)^{1/2}$: the mean-field exponent $\beta = \tfrac12$ again.
:::

:::{note} **Example: the critical point of a polymer solution**

A polymer of $N = 100$ segments is dissolved in a solvent with $\chi = \Theta/2T$, so that $\chi = \tfrac12$ at the temperature $\Theta$. Where is the critical point?

**Solution.** With $\sqrt N = 10$:

$$
\phi_c = \frac{1}{11} = 0.091, \qquad \chi_c = \frac12(1.1)^2 = 0.605
$$

The critical temperature follows from $\chi_c = \Theta/2T_c$:

$$
T_c = \frac{\Theta}{(1 + 1/\sqrt N)^2} = 0.83\,\Theta
$$

The critical solution is 9% polymer. The same segments as free monomers have $\chi_c = 2$ and $T_c = 0.25\,\Theta$: connecting them raised the temperature of demixing more than threefold.
:::

Move the three sliders. The left panel is the free energy with the common tangent subtracted, so that the tangent is horizontal. The middle panel is the phase diagram. The right panel is the sample.

```{anywidget} ../widgets/flory_huggins.mjs
{"N": 100, "chi": 0.8, "phi": 0.1}
```

- **Move $\phi$ across the two-phase region** at fixed $\chi$. The compositions of the two phases stay where they are. Only their volumes change, by the lever rule.
- **Raise $N$** and watch the critical point move down and to the left.
- **Find a metastable state**, between the binodal and the spinodal. What would have to happen for a droplet to appear there?

### The dilute phase: saturation

On the left side of the phase diagram the binodal for long chains cannot be told from the axis. How dilute is the dilute phase? A chain moves between the phases as one object. Its entropy of translation, which favors the dilute phase, is that of one particle. Its gain from the contacts in the dense phase is $N$ times that of one segment.

:::{important} **Saturation concentration of long chains**

$$
\phi_{\rm dilute} \approx \frac{\phi_{\rm dense}}{e}\,e^{-N\Delta}, \qquad \Delta = \ln(1 - \phi_{\rm dense}) + 2\chi\,\phi_{\rm dense}
$$

- $\phi_{\rm dilute}$: the composition of the dilute phase, the **saturation concentration**. More polymer than this, and a dense phase appears.
- $\phi_{\rm dense}$: the composition of the dense phase for long chains, the solution of $\ln(1 - \phi) + \phi + \chi\phi^2 = 0$. It does not depend on $N$.
- $\Delta$: the free energy gained **per segment**, in units of $k_BT$, when a chain moves from the dilute into the dense phase.
- A Boltzmann factor with an energy proportional to $N$: many weak contacts on one connected object act as one strong one.
:::

:::{tip} **Going further: where the exponential comes from**
:class: dropdown

**The dense phase.** For long chains the dilute phase is nearly pure solvent, with osmotic pressure close to zero. The dense phase must have the same osmotic pressure. With $1/N \to 0$:

$$
\ln(1 - \phi_{\rm dense}) + \phi_{\rm dense} + \chi\,\phi_{\rm dense}^2 = 0
$$

Near the theta point the solution is $\phi_{\rm dense} \approx 3(\chi - \tfrac12)$.

**The chemical potential of a chain** must be equal in the two phases. From the dropdown above, in the dilute phase $\mu_p/k_BT \approx \ln\phi_{\rm dilute} - (N - 1) + \chi N$. In the dense phase all terms count. Setting the two equal and using the first equation to remove $\chi\phi_{\rm dense}^2$:

$$
\ln\phi_{\rm dilute} = \ln\phi_{\rm dense} - N\big[\ln(1 - \phi_{\rm dense}) + 2\chi\,\phi_{\rm dense}\big]
$$

**The factor $1/e$.** The composition of the dense phase is shifted by a term of order $1/N$ when the small osmotic pressure of the dilute phase is kept. Multiplied by $N$ in the exponent, that shift contributes exactly $-1$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: pol_csat
chi_demo = 0.8
N_grid = np.array([25, 35, 50, 70, 100, 140, 200, 280, 400])
coex_N = np.array([binodal(chi_demo, N) for N in N_grid])                  # ln(phi_dilute), phi_dense
phi_inf = brentq(lambda p: np.log1p(-p) + p + chi_demo * p**2, 1e-6, 1 - 1e-9)
Delta = np.log1p(-phi_inf) + 2 * chi_demo * phi_inf
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": 0.32})
NN = np.linspace(20, 410, 100)
ax.semilogy(NN, phi_inf / np.e * np.exp(-NN * Delta), color=GRAY, lw=1.4)
ax.semilogy(N_grid, np.exp(coex_N[:, 0]), "o", color=TEAL)
ax.semilogy(N_grid, coex_N[:, 1], "s", color=CARDINAL, ms=5)
ax.text(230, 3e-2, "dense phase", color=CARDINAL, fontsize=12); ax.text(150, 1e-13, "dilute phase", color=TEAL, fontsize=12, ha="right")
ax.set_xlabel("chain length, $N$"); ax.set_ylabel("volume fraction, $\\phi$"); ax.set_ylim(1e-18, 3)
for N, col in [(10, TEAL), (30, PURPLE), (100, ORANGE), (300, CARDINAL)]:
    chis = critical_point(N)[1] * (1 + np.geomspace(1e-3, 1.5 / critical_point(N)[1] - 1, 70))
    bx.semilogy(chis, [np.exp(binodal(c, N)[0]) for c in chis], color=col, label=f"$N = {N}$")
bx.set_xlabel("interaction parameter, $\\chi$"); bx.set_ylabel("saturation, $\\phi_{\\rm dilute}$"); bx.set_ylim(1e-12, 1)
bx.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, columnspacing=0.9, handlelength=1.1, fontsize=11)
plt.show()
print(f"chi = {chi_demo}: phi_dense = {phi_inf:.3f}, gain per segment = {Delta:.4f} k_BT")
for N in (100, 200):
    print(f"N = {N}: phi_dilute = {np.exp(binodal(chi_demo, N)[0]):.2e}, formula {phi_inf / np.e * np.exp(-N * Delta):.2e}")
```

Fig. Left: the two coexisting compositions at $\chi = 0.8$ against chain length. Circles and squares: from the common tangent. Gray line: the formula in the box. Right: the saturation concentration against $\chi$ for four chain lengths.

- **The dense phase hardly notices the chain length.** The dilute phase falls by sixteen orders of magnitude.
- **A small change of $\chi$ moves the saturation concentration by decades** for long chains. A cell can switch a condensate on and off with a modest change in the interactions.

:::{note} **Example: how much polymer stays in solution?**

At $\chi = 0.8$ each segment gains $\Delta = 0.094\,k_BT$ in the dense phase, which has $\phi_{\rm dense} = 0.53$. Find the saturation concentration for $N = 100$ and for $N = 200$.

**Solution.** For $N = 100$ the exponent is $N\Delta = 9.4$:

$$
\phi_{\rm dilute} = \frac{0.53}{2.72}\,e^{-9.4} = 1.7\times 10^{-5}
$$

For $N = 200$ the exponent doubles:

$$
\phi_{\rm dilute} = \frac{0.53}{2.72}\,e^{-18.7} = 1.5\times 10^{-9}
$$

A gain of a tenth of $k_BT$ per segment is nothing for a monomer, which stays mixed up to $\chi = 2$. For a chain of 100 segments it leaves two parts in $10^5$ in solution, and doubling the length lowers that by another factor of $10^4$.
:::

### How a mixture separates

Thermodynamics gives the end state. The path to it depends on where the mixture starts. The composition is conserved, so material can only move by diffusion, and what it diffuses down is the chemical potential, not the concentration.

:::{important} **Cahn-Hilliard equation**

$$
\frac{\partial\phi}{\partial t} = \Gamma\,\nabla^2\mu, \qquad \mu = f'(\phi) - \kappa\,\nabla^2\phi
$$

- $\Gamma$: a mobility. $\mu$: the exchange chemical potential, now of a mixture that is not uniform.
- $\kappa\nabla^2\phi$: the cost of a gradient of composition. It gives an interface a width and a tension.
- For small variations the equation is a diffusion equation with diffusion coefficient $\Gamma f''(\phi)$. **Inside the spinodal that coefficient is negative**: material flows from dilute to concentrated regions.
- The ripple that grows fastest has the wavelength $\lambda^* = 2\pi\sqrt{2\kappa/|f''|}$.
:::

:::{tip} **Going further: which ripples grow**
:class: dropdown

**Linearize** about a uniform mixture, $\phi = \phi_0 + \delta\phi$, with $f'(\phi) \approx f'(\phi_0) + f''(\phi_0)\,\delta\phi$:

$$
\frac{\partial\,\delta\phi}{\partial t} = \Gamma\big[f''(\phi_0)\,\nabla^2\delta\phi - \kappa\,\nabla^4\delta\phi\big]
$$

**Try a ripple** $\delta\phi \propto e^{ikx + \omega t}$. Each derivative brings down a factor $ik$:

$$
\omega(k) = -\Gamma k^2\big[f''(\phi_0) + \kappa k^2\big]
$$

**Outside the spinodal**, $f'' > 0$: $\omega < 0$ for every $k$, and all ripples decay.

**Inside the spinodal**, $f'' < 0$: ripples with $k < k_c = \sqrt{|f''|/\kappa}$ grow. Short wavelengths cost too much gradient energy, and long ones grow slowly because material has far to go. The fastest is at $d\omega/dk = 0$:

$$
k^* = \sqrt{\frac{|f''|}{2\kappa}}, \qquad \lambda^* = \frac{2\pi}{k^*}
$$

At the spinodal $f'' \to 0$, so the wavelength diverges and the growth rate vanishes.
:::

```{code-cell} python
:tags: [hide-input]
# fig: pol_cahn_hilliard
from matplotlib.colors import LinearSegmentedColormap

def cahn_hilliard(mean, times, n=128, dt=0.2, seed=0):
    """Cahn-Hilliard with f = -psi^2/2 + psi^4/4, kappa = Gamma = 1, on a periodic grid.
    Semi-implicit Fourier steps: the gradient term implicit, the rest explicit."""
    rng = np.random.default_rng(seed)
    psi = mean + 0.05 * rng.standard_normal((n, n))
    k = 2 * np.pi * np.fft.fftfreq(n)
    k2 = k[:, None]**2 + k[None, :]**2
    wanted = {round(t / dt): t for t in times}
    frames = {0: psi.copy()}
    for step in range(1, max(wanted) + 1):
        rhs = np.fft.fft2(psi) - dt * k2 * np.fft.fft2(psi**3 - psi)
        psi = np.fft.ifft2(rhs / (1 + dt * k2**2)).real
        if step in wanted:
            frames[wanted[step]] = psi.copy()
    return frames

times = (10, 30, 100, 400)
runs_ch = {mean: cahn_hilliard(mean, times) for mean in (0.0, -0.4, -0.7)}
cmap = LinearSegmentedColormap.from_list("pol", [TEAL, "white", CARDINAL])
fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), gridspec_kw={"wspace": 0.05, "hspace": 0.08})
for row, mean in enumerate((0.0, -0.4)):
    for col, t in enumerate(times):
        ax = axes[row, col]
        ax.imshow(runs_ch[mean][t], cmap=cmap, vmin=-1.1, vmax=1.1)
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_xlabel(f"$t = {t}$", labelpad=6); ax.xaxis.set_label_position("top")
    axes[row, 0].set_ylabel(f"mean $\\psi = {mean}$".replace("0.0$", "0$"))
plt.show()
for mean in (0.0, -0.4, -0.7):
    f0, f1 = runs_ch[mean][0], runs_ch[mean][times[-1]]
    print(f"mean {mean:+.1f}: spread of psi {f0.std():.3f} at t = 0, {f1.std():.3f} at t = {times[-1]}")
```

Fig. The Cahn-Hilliard equation on a $128\times 128$ grid, started from a uniform mixture with small noise. The free energy is the Landau form $f = -\psi^2/2 + \psi^4/4$, with $\psi$ the composition measured from the critical one. The coexisting phases are $\psi = -1$ (teal) and $+1$ (red), and the spinodal is at $\psi = \pm 0.58$. Top: a mixture at the critical composition. Bottom: one with less of the red component.

- **Inside the spinodal the noise grows everywhere at once**, into a pattern with one wavelength. This is **spinodal decomposition**. At the critical composition the two phases are both connected. Off it, the minority phase forms droplets.
- **Then the pattern coarsens.** Interfaces cost free energy, so large domains grow and small ones vanish.
- **A mixture at $\psi = -0.7$ does nothing.** It lies between spinodal and binodal, and the same noise dies out: its spread, printed under the figure, falls to zero. It is metastable, and separates only once a droplet larger than a critical size has formed: **nucleation**.

:::{tip} **Going further: the barrier to a droplet**
:class: dropdown

**The free energy of a droplet** of the dense phase with radius $R$ in a metastable mixture has two terms, a gain from the volume and a cost from the surface:

$$
\Delta G(R) = -\frac{4\pi}{3}R^3\,\Delta g + 4\pi R^2\,\gamma
$$

Here $\Delta g$ is the free energy gained per volume, the distance of the mean-field curve above the common tangent, and $\gamma$ is the interfacial tension.

**The maximum** is at $d\Delta G/dR = 0$:

$$
R^* = \frac{2\gamma}{\Delta g}, \qquad \Delta G^* = \frac{16\pi}{3}\frac{\gamma^3}{\Delta g^2}
$$

A smaller droplet shrinks and a larger one grows. Droplets of the critical size appear by fluctuation, at a rate proportional to $e^{-\Delta G^*/k_BT}$.

**Reading it on the phase diagram.** At the binodal $\Delta g = 0$ and the barrier is infinite. It falls on going deeper into the two-phase region, and at the spinodal the mean-field barrier is gone. Close to the binodal a mixture can stay uniform for a very long time. This is the same barrier that kept the magnetization from reversing in Lecture 4.4.
:::

### What Flory-Huggins leaves out

Flory-Huggins theory is mean-field theory, and it fails where Lecture 4.4 said mean field fails, and in one more place that is special to chains.

- **A dilute solution is not uniformly mixed.** The segments sit inside separate coils with empty solvent between them. Random mixing is a poor description there, and the dilute branch of the binodal is the least reliable part of the theory. It is at its best in concentrated solutions and melts, where the coils overlap.
- **The exponents near the critical point are wrong**, as for the magnet. Real mixtures have $\beta = 0.326$, not $\tfrac12$.
- **$\chi$ is not one number.** It depends on temperature, and in real solutions on composition. With $\chi = A + B/T$ and $B < 0$ a solution demixes on heating.
- **Real chains have a sequence.** Charges, patches that stick and spacers between them decide which proteins condense in a cell.

The last point is taken up in the optional [Appendix B3](../appendix_b/03_condensates.md) on biomolecular condensates, together with the collapse of a single chain. Why the exponents are universal is the subject of [Appendix B2](../appendix_b/02_RG.md) on the renormalization group.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - one lattice model
  - $\phi = (1 + m)/2$
  - composition is conserved, and $\mu$ plays the part of $h$
* - Flory-Huggins
  - $\frac{f}{k_BT} = \frac{\phi}{N}\ln\phi + (1 - \phi)\ln(1 - \phi) + \chi\phi(1 - \phi)$
  - chains have $1/N$ of the mixing entropy
* - chemical potential
  - $\mu_{\rm ex} = f'$, $\;\Pi v_0 = \phi f' - f$
  - slope and intercept of the tangent
* - coexistence
  - equal $\mu_{\rm ex}$ and equal $\Pi$
  - the common tangent gives the binodal
* - spinodal
  - $\chi_s = \frac12\big[\frac{1}{N\phi} + \frac{1}{1 - \phi}\big]$
  - beyond it the uniform mixture is unstable
* - critical point
  - $\phi_c = \frac{1}{1 + \sqrt N}$, $\;\chi_c = \frac12\big(1 + \frac{1}{\sqrt N}\big)^2$
  - long chains demix just above $\chi = \tfrac12$
* - saturation
  - $\phi_{\rm dilute} \approx (\phi_{\rm dense}/e)\,e^{-N\Delta}$
  - weak contacts add up along a chain
* - dynamics
  - $\partial_t\phi = \Gamma\nabla^2\mu$
  - spinodal decomposition, or nucleation
:::

This closes the module. Module 5 leaves the lattice for fluids, where molecules have positions and momenta and the liquid has a structure of its own.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The critical temperature and the chain length

For many polymer solutions $\chi = \Theta/2T$, where $\Theta$ is the theta temperature. (a) Find the critical temperature $T_c$ as a function of $N$. (b) Evaluate $T_c/\Theta$ for $N = 100$, $1000$ and $10^4$. (c) Critical temperatures are measured for several chain lengths. What should be plotted against what to obtain $\Theta$ from a straight line?

:::{admonition} **Solution**
:class: dropdown solution

(a) Set $\chi_c = \Theta/2T_c$:

$$
\frac{\Theta}{2T_c} = \frac12\Big(1 + \frac{1}{\sqrt N}\Big)^2 \qquad\Longrightarrow\qquad T_c = \frac{\Theta}{(1 + 1/\sqrt N)^2}
$$

(b) $1/1.1^2 = 0.83$, $1/1.032^2 = 0.94$ and $1/1.01^2 = 0.98$. The critical temperature rises toward $\Theta$ as the chains grow.

(c) Expanding the square, $1/T_c = (1/\Theta)(1 + 2/\sqrt N + 1/N)$. A plot of $1/T_c$ against $1/\sqrt N + 1/2N$ is a straight line with intercept $1/\Theta$. This is how theta temperatures are measured. An infinitely long chain demixes at the temperature at which a single chain stops being swollen.
:::

#### Problem 2: When does van 't Hoff's law fail?

(a) Expand the Flory-Huggins osmotic pressure to third order in $\phi$. (b) For chains of $N = 1000$ in a solvent with $\chi = 0$, find the ratio of the second term to the first at $\phi = 0.01$. (c) Find the composition at which the two are equal, for general $N$ and $\chi < \tfrac12$. (d) What is different at $\chi = \tfrac12$?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $-\ln(1 - \phi) = \phi + \phi^2/2 + \phi^3/3 + \dots$:

$$
\frac{\Pi v_0}{k_BT} = \frac{\phi}{N} + \Big(\frac12 - \chi\Big)\phi^2 + \frac{\phi^3}{3}
$$

(b) The first term is $\phi/N = 10^{-5}$ and the second $\phi^2/2 = 5\times 10^{-5}$. The correction is five times the ideal term in a 1% solution.

(c) $\phi/N = (\tfrac12 - \chi)\phi^2$ at $\phi = 1/[N(\tfrac12 - \chi)]$. For $N = 1000$ and $\chi = 0$ that is $\phi = 0.002$. Long chains are ideal only at extreme dilution: there are few of them, so the ideal term is small, while every segment takes part in the interaction term.

(d) The pair term vanishes, and van 't Hoff's law holds until the term $\phi^3/3$ matters, at $\phi \approx \sqrt{3/N} = 0.055$ for $N = 1000$. At the theta point the attraction between segments cancels their excluded volume, as the Boyle temperature does for a gas.
:::

#### Problem 3: The lever rule

For $N = 100$ and $\chi = 0.8$ the coexisting phases have $\phi_1 = 1.7\times 10^{-5}$ and $\phi_2 = 0.51$. (a) A solution with $\phi = 0.10$ is prepared. What fraction of its volume is dense phase? (b) What fraction of all chains is in the dilute phase? (c) More polymer is added, up to $\phi = 0.30$. What changes?

:::{admonition} **Solution**
:class: dropdown solution

(a) The lever rule gives $x = (\phi - \phi_1)/(\phi_2 - \phi_1) = 0.10/0.51 = 0.20$.

(b) The dilute phase has 80% of the volume at $\phi_1 = 1.7\times 10^{-5}$, so it holds $0.80\times 1.7\times 10^{-5}/0.10 = 1.4\times 10^{-4}$ of the polymer. All but one chain in seven thousand are in the dense phase.

(c) $x = 0.30/0.51 = 0.59$. The compositions of the two phases are the same as before. Only the volume of the dense phase has grown. The concentration in the dilute phase stays at saturation however much polymer is added, which is how a condensate buffers the concentration around it.
:::

#### Problem 4: Why two polymers rarely mix

A blend of two polymers with $N_A$ and $N_B$ segments has

$$
\frac{f}{k_BT} = \frac{\phi}{N_A}\ln\phi + \frac{1 - \phi}{N_B}\ln(1 - \phi) + \chi\,\phi(1 - \phi)
$$

(a) Find the spinodal. (b) Find the critical point for $N_A = N_B = N$. (c) Two chemically similar polymers have $\chi = 0.001$. How long must the chains be to demix? (d) Compare with the polymer solution.

:::{admonition} **Solution**
:class: dropdown solution

(a) $f''/k_BT = 1/N_A\phi + 1/N_B(1 - \phi) - 2\chi = 0$, so

$$
\chi_s = \frac12\Big[\frac{1}{N_A\phi} + \frac{1}{N_B(1 - \phi)}\Big]
$$

(b) By symmetry the minimum is at $\phi_c = \tfrac12$, where $\chi_c = 2/N$.

(c) $N > 2/\chi = 2000$ segments. Even a pair that differs as little as this demixes at ordinary chain lengths.

(d) In a solution the solvent keeps its full entropy of mixing, and $\chi_c$ stops falling at $\tfrac12$. In a blend both entropy terms are divided by $N$, and $\chi_c$ falls to zero. There is no entropy left to pay for unfavorable contacts.
:::

#### Problem 5: The wavelength of spinodal decomposition

A symmetric mixture of small molecules ($N = 1$) with $\phi = \tfrac12$ is quenched to $\chi = 2.5$. Take $\kappa = k_BT\,b^2$ with $b$ the lattice spacing. (a) Find the wavelength of the fastest-growing ripple. (b) Repeat for a quench to $\chi = 2.1$. (c) A mixture with $\phi = 0.2$ is quenched to $\chi = 2.5$, where the binodal is at $\phi = 0.145$. What happens?

:::{admonition} **Solution**
:class: dropdown solution

(a) $f''/k_BT = 1/\phi + 1/(1 - \phi) - 2\chi = 4 - 5 = -1$. Then $k^* = \sqrt{|f''|/2\kappa} = 1/(\sqrt2\,b)$ and

$$
\lambda^* = \frac{2\pi}{k^*} = 2\pi\sqrt2\,b = 8.9\,b
$$

(b) $f''/k_BT = 4 - 4.2 = -0.2$, so $\lambda^* = 2\pi\sqrt{10}\,b = 20\,b$. A shallow quench gives a coarser pattern, and one that grows more slowly.

(c) $f''/k_BT = 5 + 1.25 - 5 = +1.25$. The curvature is positive: the mixture is outside the spinodal, and small ripples decay. It is inside the binodal, so it is metastable and separates by nucleation of droplets of the phase rich in the minority component.
:::

#### Problem 6: Sorting chains by length

A polymer sample contains chains of two lengths, $N$ and $2N$. (a) Using the chemical potential of a chain from the dropdown in this lecture, argue how the two lengths divide between a dilute and a dense phase. (b) Estimate the ratio of the two concentrations in the dilute phase for $\chi = 0.8$ and $N = 100$. (c) Explain how cooling a solution in steps can be used to separate a sample by chain length.

#### Problem 7: Demixing on heating

Let $\chi = A + B/T$. (a) Sketch the phase diagram in the plane of composition and temperature for $B > 0$ and for $B < 0$, with $N = 100$. (b) For $B < 0$, find the temperature above which the solution separates, in terms of $A$, $B$ and $N$. (c) What must be true of the entropy and the energy of a contact for $B$ to be negative? Give a molecular example.

#### Problem 8: Project: the lattice gas against Flory-Huggins

(a) Simulate a two-dimensional lattice gas at fixed density with moves that exchange a molecule and a neighboring empty site, using the Metropolis rule of Lecture 4.3. Quench it from high temperature into the two-phase region and follow the pattern. (b) Measure the size of the domains against time and compare with the Cahn-Hilliard pictures of this lecture. (c) Prepare a slab of dense phase next to a slab of dilute phase, let them equilibrate, and measure the two densities at several temperatures. (d) Compare the measured binodal with the mean-field one for $N = 1$ and with the exact one from Onsager's magnetization, $\phi = (1 \pm m_0)/2$. Where is mean field worst, and why?
