---
kernelspec:
  name: python3
  display_name: Python 3
---

# B6. Learning Energy Functions: Coarse-Graining and Machine-Learned Potentials

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/06_coarse_graining.html)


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

- The right energy function for a model with fewer coordinates is the **many-body potential of mean force**. It is a free energy: it contains the entropy of everything that was removed, and it depends on temperature.
- **Force matching** fits the forces of the coarse model to the forces of the detailed one by least squares. Least squares returns a conditional average, so the fit converges to the mean force, the gradient of the potential of mean force.
- **Relative entropy minimization** is maximum likelihood for an ensemble. Its gradient is a data average minus a model average, the learning rule of Appendix B3, and for pair potentials it stops when the pair distributions agree.
- $-k_BT\ln g(r)$ is not the pair potential. **Iterative Boltzmann inversion** removes the indirect correlations and recovers the potential from the structure.
- A **machine-learned potential** is a regression of quantum energies and forces on descriptors of atomic environments that have the symmetries of the energy. Forces supply most of the data.
- Every fitted energy function is trusted only in the ensemble it was trained on. Coarse-grained potentials change with the state point, and machine-learned ones fail outside their training data.

:::

### Where do energy functions come from?

Every simulation in this course started from an energy function: the couplings of the Ising model, the Lennard-Jones potential, a force field. Each of them stands for a more detailed description. A Lennard-Jones atom stands for a nucleus and its electrons, a bead of a coarse-grained polymer for a group of atoms, a continuum solvent for the water molecules. Every time, degrees of freedom were removed, and an energy function for the ones that remain had to be found.

The smallest example is a particle in a channel. Along the channel, in the direction $x$, it sees the double well $u_0(x) = (x^2 - 1)^2$. Across the channel, in the direction $y$, it is held by a spring whose stiffness changes along the way, so that the channel is narrow on the left and four times wider on the right:

$$
u(x, y) = (x^2 - 1)^2 + \frac12k(x)\,y^2 \qquad k(x) = k_0\,e^{-2ax}
$$

The two wells have the same energy. The coarse-grained model keeps $x$ and removes $y$.

```{code-cell} python
:tags: [hide-input]
a_ch, k0 = 0.5 * np.log(4.0), 20.0                 # the channel is 4 times wider at x = +1 than at x = -1
u0 = lambda x: (x**2 - 1)**2
k_y = lambda x: k0 * np.exp(-2 * a_ch * x)
u_xy = lambda x, y: u0(x) + 0.5 * k_y(x) * y**2
xg = np.linspace(-2.2, 2.2, 4401); dxg = xg[1] - xg[0]

def pmf(kT):
    """Potential of mean force W(x) = -kT ln of the integral of exp(-u/kT) over y, with its minimum at zero."""
    W = u0(xg) + 0.5 * kT * np.log(k_y(xg))
    return W - W.min()

def sample_channel(kT, n, rng):
    """Exact samples of (x, y) from the Boltzmann distribution of the channel."""
    p = np.exp(-pmf(kT) / kT); cdf = np.cumsum(p); cdf /= cdf[-1]
    x = np.interp(rng.random(n), cdf, xg)
    return x, np.sqrt(kT / k_y(x)) * rng.normal(size=n)

for kT in (0.3, 0.6):
    p = np.exp(-pmf(kT) / kT)
    print(f"kT = {kT}: W(-1) - W(+1) = {np.interp(-1, xg, pmf(kT)) - np.interp(1, xg, pmf(kT)):.3f}"
          f" = {(np.interp(-1, xg, pmf(kT)) - np.interp(1, xg, pmf(kT))) / kT:.2f} kT,"
          f"  probability of the right well {p[xg > 0].sum() / p.sum():.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: cg_channel
# A channel with a double well along x and a width that grows with x, and the potential of mean force of x at two temperatures
rng = np.random.default_rng(1)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
X, Y = np.meshgrid(np.linspace(-1.9, 1.9, 300), np.linspace(-1.0, 1.0, 200))
ax[0].contourf(X, Y, u_xy(X, Y), levels=[0, 0.3, 0.6, 1.0, 1.5, 2.5], cmap="Blues_r", alpha=0.75, extend="max")
xs, ys = sample_channel(0.3, 500, rng)
ax[0].plot(xs, ys, ".", color=CARDINAL, ms=3.5)
ax[0].set(xlabel="$x$, kept", ylabel="$y$, removed", xlim=(-1.9, 1.9), ylim=(-1.0, 1.0))
for sp in ax[0].spines.values(): sp.set_visible(True)

ax[1].plot(xg, u0(xg), "--", color="k", lw=1.6)
ax[1].plot(xg, pmf(0.3), color=TEAL)
ax[1].plot(xg, pmf(0.6), color=ORANGE)
ax[1].text(0.0, 0.42, "bare energy", ha="center", fontsize=11)
ax[1].text(0.78, 1.12, r"$k_BT = 0.3$", color=TEAL, ha="center", fontsize=11)
ax[1].text(0.0, 1.6, r"$W(x)$ at $k_BT = 0.6$", color=ORANGE, ha="center", fontsize=11)
ax[1].set(xlabel="$x$", ylabel="energy", xlim=(-1.8, 1.8), ylim=(-0.05, 2.0))
fig.tight_layout()
plt.show()
```

Fig. Left: the energy $u(x, y)$ of a particle in a channel (shading, darker is lower) and 500 configurations from its Boltzmann distribution at $k_BT = 0.3$ (red). Right: the bare energy $u_0(x)$ along the floor of the channel (dashed), and the effective potential $W(x)$ of $x$ alone at $k_BT = 0.3$ (teal) and $0.6$ (orange).

- **The two wells have the same energy, and the particle prefers the wide one.** Nearly four out of five configurations are on the right.
- **The effective potential of $x$ is tilted** toward the wide side, and the tilt grows with temperature.
- **An energy function for $x$ alone must contain this tilt.** It is an entropy, the logarithm of the room that $y$ has.

The lecture answers three questions.

- **What is the right energy function for a model with fewer coordinates?** A free energy, the potential of mean force.
- **How is it found from a simulation of the detailed model?** By matching forces, or by matching distributions.
- **How is an energy function learned from quantum chemistry?** By regression on descriptors that respect the symmetries of the energy.

### The coarse-grained potential is a free energy

Let $\mathbf r$ be the coordinates of the detailed model, with the energy $u(\mathbf r)$, and let $\mathbf R = M(\mathbf r)$ be the coordinates that are kept. In the channel $M$ returns $x$. For a molecule it returns the centers of mass of groups of atoms, and for a solute in water the coordinates of the solute. The coarse-grained model should visit each $\mathbf R$ as often as the detailed model does.

:::{important} **The many-body potential of mean force**

$$
U(\mathbf R) = -k_BT\ln\int d\mathbf r\;e^{-\beta u(\mathbf r)}\,\delta\big(M(\mathbf r) - \mathbf R\big) + \text{const}
$$

- $U(\mathbf R)$: the free energy of the detailed model with the kept coordinates held at $\mathbf R$.
- With this $U$ the coarse model has the distribution of the mapped detailed model, $e^{-\beta U(\mathbf R)}/Z = \langle\delta(M(\mathbf r) - \mathbf R)\rangle$, and with it every equilibrium average of functions of $\mathbf R$.
- It depends on temperature, because it contains the entropy of the removed coordinates.
- It is a function of all kept coordinates at once. It is not a sum of pair terms, even when $u$ is.
:::

For one or two coordinates this is the free energy profile of [Lecture 5.6](../5_fluids/06_free_energy.md), and for the distance between two particles of a liquid it is $-k_BT\ln g(r)$ of [Lecture 5.2](../5_fluids/02_liquids.md). The new step is to take it as the energy function of a model.

:::{note} **Example: the potential of mean force of the channel**

Find the effective potential of $x$ for the channel, and the difference between the two wells for a channel that is four times wider at $x = 1$ than at $x = -1$.

**Solution.** The integral over $y$ is a Gaussian integral ([Appendix A1](../appendix_a/a1_gaussian.md)), $\int e^{-\beta ky^2/2}\,dy = \sqrt{2\pi k_BT/k}$:

$$
\begin{aligned}
W(x) &= (x^2 - 1)^2 + \frac{k_BT}{2}\ln k(x) + \text{const} \\
&= (x^2 - 1)^2 - a\,k_BT\,x + \text{const}
\end{aligned}
$$

The width of the channel is $\sqrt{k_BT/k}$, so a ratio of four between $x = 1$ and $x = -1$ means $e^{2a} = 4$. The wells differ by

$$
W(-1) - W(1) = 2a\,k_BT = k_BT\ln4 = 1.39\,k_BT
$$

The wide well is more probable by a factor close to four at any temperature well below the barrier. The second term of $W$ is $-TS(x)$ with $S(x) = k_B\ln(\text{width})$: a force $a\,k_BT$ pushes the particle toward the wide side, and it is proportional to $T$, like the force of a stretched polymer in [Lecture 4.5](../4_ising/04_polymers.md).
:::

Three consequences follow from the fact that $U$ is a free energy, and they limit what any coarse-grained model can do.

- **It changes with the state point.** A potential fitted at one temperature or density is not the potential at another. The tilt of the channel doubles when the temperature doubles.
- **Its average is not the energy.** The energy of the detailed model follows from $U$ as from any free energy, by a derivative with respect to temperature. The same holds for the pressure and the density.
- **It says nothing about dynamics.** The removed coordinates also exert friction and random forces on the kept ones ([Lecture 6.1](../6_kinetics/01_langevin.md)). A coarse model that moves on $U$ alone is too fast.

:::{tip} **Going further: the energy of a coarse-grained model**
:class: dropdown

**Step 1: the partition function is the same.** Integrating the definition of $U$ over $\mathbf R$ removes the delta function:

$$
\int d\mathbf R\;e^{-\beta U(\mathbf R)} = \int d\mathbf r\;e^{-\beta u(\mathbf r)} = Z
$$

if the constant is chosen as zero. The two models have the same free energy.

**Step 2: the energy is a derivative of $\ln Z$** ([Lecture 3.2](../3_ensembles/nvt.md)). In the coarse model $U$ itself depends on $\beta$:

$$
\langle u\rangle = -\frac{\partial\ln Z}{\partial\beta} = \Big\langle\frac{\partial(\beta U)}{\partial\beta}\Big\rangle = \Big\langle U - T\frac{\partial U}{\partial T}\Big\rangle
$$

**Step 3: the channel.** With $U = W(x) = u_0(x) + \tfrac12k_BT\ln[\beta k(x)/2\pi]$:

$$
\frac{\partial(\beta W)}{\partial\beta} = u_0(x) + \frac{k_BT}{2}
$$

- The average of $W$ misses the energy $\tfrac12k_BT$ of the removed spring, which is equipartition.
- The term $-T\,\partial U/\partial T$ is $T$ times the entropy of the removed coordinates. A coarse-grained potential is a free energy surface, and its average is a free energy, not an energy.
- The pressure has the same problem: $U$ depends on the volume, and the virial of the coarse potential alone is not the pressure. This is called the representability problem.
:::

### Force matching

The definition of $U$ is an integral over all removed coordinates for every value of the kept ones. It cannot be done for a molecule. What a simulation of the detailed model does give, at every step, is a configuration and the forces on its atoms. **Force matching** uses them as the data of a regression: choose a force function $\mathbf F_\theta(\mathbf R)$ with parameters $\theta$, and fit it to the forces that the detailed model exerts on the kept coordinates.

:::{important} **Force matching**

$$
\chi^2(\theta) = \Big\langle\big|\mathbf F_\theta\big(M(\mathbf r)\big) - \mathbf f(\mathbf r)\big|^2\Big\rangle
$$

$$
\min_\theta\chi^2:\qquad \mathbf F_\theta(\mathbf R) \to \langle\mathbf f\rangle_{\mathbf R} = -\nabla U(\mathbf R)
$$

- $\mathbf f(\mathbf r)$: the force of the detailed model on the kept coordinates. For a center of mass it is the sum of the forces on its atoms.
- The average is over configurations of the detailed simulation.
- $\langle\mathbf f\rangle_{\mathbf R}$: the **mean force**, the average of $\mathbf f$ over the removed coordinates at fixed $\mathbf R$. It is minus the gradient of the potential of mean force.
- A model that is flexible enough converges to the many-body potential of mean force, without a single free energy calculation.
:::

Two facts are behind the box. The mean force is the gradient of $U$, and least squares returns a conditional mean.

:::{tip} **Going further: the mean force is the gradient of the free energy**
:class: dropdown

Take the channel, where the kept coordinate is $x$ itself.

**Step 1: differentiate the definition.**

$$
W(x) = -k_BT\ln\int dy\;e^{-\beta u(x, y)}
$$

$$
-\frac{dW}{dx} = \frac{\int dy\,\big(-\partial u/\partial x\big)\,e^{-\beta u}}{\int dy\;e^{-\beta u}}
$$

**Step 2: read the right side.** It is the average of the force $-\partial u/\partial x$ over the Boltzmann distribution of $y$ at fixed $x$:

$$
-\frac{dW}{dx} = \Big\langle-\frac{\partial u}{\partial x}\Big\rangle_x
$$

**Step 3: the channel.** The force along the channel is $-\partial u/\partial x = -u_0'(x) + a\,k(x)\,y^2$, and $\langle y^2\rangle_x = k_BT/k(x)$:

$$
\Big\langle-\frac{\partial u}{\partial x}\Big\rangle_x = -u_0'(x) + a\,k_BT
$$

- This agrees with the derivative of $W(x) = u_0(x) - a\,k_BT\,x$ from the example.
- The name potential of mean force says exactly this, and it is the argument of [Lecture 5.2](../5_fluids/02_liquids.md) for two particles in a liquid.
- For kept coordinates that are centers of mass of groups of atoms, the same steps give the mean of the total force on each group. Thermodynamic integration along a coordinate ([Lecture 5.6](../5_fluids/06_free_energy.md)) uses the same identity.
:::

:::{tip} **Going further: least squares returns the conditional mean**
:class: dropdown

Write $\bar{\mathbf f}(\mathbf R) = \langle\mathbf f\rangle_{\mathbf R}$ for the mean force.

**Step 1: add and subtract the mean force** inside the square:

$$
\chi^2 = \Big\langle\big|\mathbf F_\theta - \bar{\mathbf f}\big|^2\Big\rangle
+ 2\Big\langle\big(\mathbf F_\theta - \bar{\mathbf f}\big)\cdot\big(\bar{\mathbf f} - \mathbf f\big)\Big\rangle
+ \Big\langle\big|\bar{\mathbf f} - \mathbf f\big|^2\Big\rangle
$$

**Step 2: the cross term vanishes.** Average first over the removed coordinates at fixed $\mathbf R$. The first factor depends on $\mathbf R$ only, and the average of the second is zero by the definition of $\bar{\mathbf f}$.

**Step 3: two terms remain.**

$$
\chi^2(\theta) = \Big\langle\big|\mathbf F_\theta(\mathbf R) - \bar{\mathbf f}(\mathbf R)\big|^2\Big\rangle + \Big\langle\big|\mathbf f - \bar{\mathbf f}\big|^2\Big\rangle
$$

- The second term does not depend on $\theta$. It is the variance of the force around its mean, a floor that no model can go below.
- The first term is the distance of the model from the mean force, weighted by how often each $\mathbf R$ occurs. Minimizing $\chi^2$ minimizes it.
- The fluctuating part $\mathbf f - \bar{\mathbf f}$ is what the removed coordinates do to the kept ones beyond the mean. In the dynamics it reappears as friction and noise.
- For a force that is linear in its parameters, $\mathbf F_\theta = \sum_a\theta_a\mathbf G_a(\mathbf R)$, the minimum is the solution of linear equations, as in any linear regression.
:::

The channel shows both facts. The cell draws 20 000 configurations, records the force along $x$ in each, and fits a force function that is piecewise linear between 19 knots.

```{code-cell} python
:tags: [hide-input]
kT = 0.3
rng = np.random.default_rng(2)
xs, ys = sample_channel(kT, 20000, rng)
f_inst = -4 * xs * (xs**2 - 1) + a_ch * k_y(xs) * ys**2          # force along x in each configuration
f_mean = lambda x: -4 * x * (x**2 - 1) + a_ch * kT               # exact mean force, -dW/dx

knots = np.linspace(-1.8, 1.8, 19)
hats = np.stack([np.interp(xs, knots, np.eye(len(knots))[k]) for k in range(len(knots))], axis=1)
theta, *_ = np.linalg.lstsq(hats, f_inst, rcond=None)            # force matching: linear least squares
chi2 = np.mean((hats @ theta - f_inst)**2)
used = (knots > xs.min()) & (knots < xs.max())
print(f"chi^2 at the minimum {chi2:.4f};  variance of the force around its mean, 2 (a kT)^2 = {2 * (a_ch * kT)**2:.4f}")
print(f"largest error of the fitted force at the knots with data: {np.abs(theta - f_mean(knots))[used].max():.3f}"
      f"   (the forces range over {f_mean(knots)[used].min():.1f} to {f_mean(knots)[used].max():.1f})")

U_fm = -np.concatenate([[0], np.cumsum(0.5 * (theta[1:] + theta[:-1]) * np.diff(knots))])   # integrate the fitted force
U_fm -= U_fm[used].min()
hist, edges = np.histogram(xs, bins=45, range=(-1.8, 1.8))
mid = 0.5 * (edges[1:] + edges[:-1]); seen = hist > 5
W_hist = -kT * np.log(hist[seen]); W_hist -= W_hist.min()
```

```{code-cell} python
:tags: [hide-input]
# fig: cg_force_matching
# Force matching for the channel: instantaneous forces and the fitted force against x, and the potential obtained from the fit
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
show = rng.choice(len(xs), 2500, replace=False)
ax[0].plot(xs[show], f_inst[show], ".", color=GRAY, ms=2.5, alpha=0.6)
ax[0].plot(xg, -4 * xg * (xg**2 - 1), "--", color=ORANGE, lw=1.8)
ax[0].plot(xg, f_mean(xg), color="k", lw=1.6)
ax[0].plot(knots[used], theta[used], "o", color=TEAL, ms=6)
ax[0].text(-0.55, 1.15, "gray: single\nconfigurations", ha="center", fontsize=11)
ax[0].text(-0.05, -1.75, "force of the\nbare energy", color=ORANGE, ha="left", fontsize=11)
ax[0].text(-0.3, 2.35, "fit (dots) and\nexact mean force (line)", color=TEAL, ha="center", fontsize=11)
ax[0].set(xlabel="$x$", ylabel="force along $x$", xlim=(-1.6, 1.6), ylim=(-2.6, 3.2))

ax[1].plot(xg, u0(xg), "--", color=ORANGE, lw=1.8)
ax[1].plot(xg, pmf(kT), color="k", lw=1.6)
ax[1].plot(knots[used], U_fm[used], "o", color=TEAL, ms=6)
ax[1].plot(mid[seen], W_hist, "s", color=CARDINAL, ms=4, mfc="white")
ax[1].text(0.0, 0.58, "bare energy", color=ORANGE, ha="center", fontsize=11)
ax[1].text(0.0, 1.5, "force matching (dots)", color=TEAL, ha="center", fontsize=11)
ax[1].text(0.0, 1.38, r"$-k_BT\ln$ histogram (squares)", color=CARDINAL, ha="center", fontsize=11)
ax[1].set(xlabel="$x$", ylabel="potential", xlim=(-1.6, 1.6), ylim=(-0.05, 1.62))
fig.tight_layout()
plt.show()
```

Fig. Force matching for the channel at $k_BT = 0.3$. Left: the force along $x$ in 2500 of the 20 000 configurations (gray), the fitted force at its knots (teal), the exact mean force (black) and the force of the bare energy (orange, dashed). Right: the integral of the fitted force (teal), the exact potential of mean force (black), minus $k_BT$ times the logarithm of the histogram of $x$ (red squares) and the bare energy (orange, dashed).

- **Each configuration gives a force that scatters around the mean**, because the force depends on where $y$ happens to be. The fit goes through the middle of the scatter.
- **The fitted force is the mean force, not the force of the bare energy.** The two differ by the entropic force $a\,k_BT$, and the fitted potential has the tilt.
- **The residual does not go to zero.** The minimum of $\chi^2$ is 0.090. The variance of the force around its mean is $2(a\,k_BT)^2 = 0.087$.
- **Counting configurations gives the same potential** in one dimension. In many dimensions a histogram cannot be filled, and the forces can still be fitted.

The widget draws configurations of the same channel and fits their forces.

```{anywidget} ../widgets/coarse_grain.mjs
{"kT": 0.3, "ratio": 4, "n": 2000}
```

- **Raise the temperature.** The tilt of the potential of mean force grows in proportion to $T$, and the fraction of configurations in the wide well hardly changes. This is the signature of an entropic force.
- **Change the width ratio.** With a ratio of 1 there is no tilt, and the forces have no scatter.
- **Lower the temperature or the number of configurations $N$** until no configuration is near the barrier. The fit then comes in two pieces, and the forces do not say how high one piece lies above the other.

Force matching came from two directions. Ercolessi and Adams fitted classical potentials for metals to forces from electronic structure calculations in 1994, and Izvekov and Voth turned the idea into a method of coarse-graining in 2005. In practice the coarse force is a sum of pair, angle and torsion terms with tabulated shapes, so the fit is a large linear least-squares problem.

### Relative entropy minimization

Force matching compares forces. The second route compares distributions. The detailed simulation gives samples of the kept coordinates, with the distribution $p(\mathbf R)$. The coarse model with the potential $U_\theta$ has the distribution $q_\theta(\mathbf R) = e^{-\beta U_\theta(\mathbf R)}/Z_\theta$. The distance between them is the relative entropy of [Appendix B5](05_variational.md), in the direction that averages over the data.

:::{important} **Relative entropy minimization**

$$
D\big(p\,\|\,q_\theta\big) = \beta\,\langle U_\theta\rangle_{\rm data} + \ln Z_\theta + \text{const}
$$

$$
\frac{\partial D}{\partial\theta_a} = \beta\,\Big(\Big\langle\frac{\partial U_\theta}{\partial\theta_a}\Big\rangle_{\rm data} - \Big\langle\frac{\partial U_\theta}{\partial\theta_a}\Big\rangle_{\rm model}\Big)
$$

- $\langle\cdot\rangle_{\rm data}$: an average over the mapped configurations of the detailed simulation.
- $\langle\cdot\rangle_{\rm model}$: an average over the coarse model with the present parameters. It needs a simulation of the coarse model at every step.
- $D$ is minus the log-likelihood per configuration, up to a constant. Minimizing it is maximum likelihood ([Appendix B1](01_bayes_maxent.md)).
- $D = 0$ only for $U_\theta = U$, the many-body potential of mean force. In a restricted family the minimum is the model closest to it.
:::

The gradient is a data average minus a model average. This is the learning rule of the Boltzmann machine in [Appendix B3](03_boltzmann_machines.md), with a molecular simulation in place of the Gibbs sampler. Shell introduced it for coarse-graining in 2008.

:::{tip} **Going further: the gradient of the relative entropy**
:class: dropdown

**Step 1: write out the relative entropy** with $\ln q_\theta = -\beta U_\theta - \ln Z_\theta$:

$$
\begin{aligned}
D\big(p\,\|\,q_\theta\big) &= \int d\mathbf R\;p\ln p - \int d\mathbf R\;p\ln q_\theta \\
&= \int d\mathbf R\;p\ln p + \beta\,\langle U_\theta\rangle_p + \ln Z_\theta
\end{aligned}
$$

The first term does not contain $\theta$.

**Step 2: differentiate the partition function** $Z_\theta = \int d\mathbf R\,e^{-\beta U_\theta}$:

$$
\frac{\partial\ln Z_\theta}{\partial\theta_a} = -\beta\,\Big\langle\frac{\partial U_\theta}{\partial\theta_a}\Big\rangle_{q_\theta}
$$

Together with the derivative of $\beta\langle U_\theta\rangle_p$ this is the gradient of the box.

**Step 3: a potential that is linear in its parameters,** $U_\theta = \sum_a\theta_a\phi_a(\mathbf R)$. A second derivative gives

$$
\frac{\partial^2D}{\partial\theta_a\,\partial\theta_b} = \beta^2\Big(\langle\phi_a\phi_b\rangle_{q_\theta} - \langle\phi_a\rangle_{q_\theta}\langle\phi_b\rangle_{q_\theta}\Big)
$$

- The matrix of second derivatives is a covariance matrix, which has no negative eigenvalues. $D$ is convex and has one minimum.
- At the minimum the model reproduces the data averages of every $\phi_a$. This is the exponential family of [Appendix B1](01_bayes_maxent.md): the model of maximum entropy with those averages.
- The same covariance matrix is the Fisher information of [Appendix B3](03_boltzmann_machines.md). Its inverse gives the error bars of the parameters, and its small eigenvalues mark the combinations of parameters that the data do not determine.
:::

The two methods answer different questions when the family of potentials cannot represent the potential of mean force.

- **The same limit.** With a family that contains the potential of mean force, both return it.
- **Different data.** Force matching needs the forces of the detailed model and solves one least-squares problem. Relative entropy needs configurations only, and a simulation of the coarse model at every step.
- **Different errors.** Force matching compares gradients of $\ln p$, point by point, and does not see the relative weight of two regions that are separated by a barrier. Relative entropy compares $\ln p$ itself and reproduces the averages that are conjugate to its parameters.
- **A second life.** Fitting gradients of $\ln p$ by least squares, with noisy targets whose conditional mean is the right answer, is also how the diffusion models of [Appendix B9](09_diffusion_models.md) are trained.

### Pair potentials from pair distributions

The most common coarse-grained potential is a sum over pairs, $U_\theta = \sum_{i<j}u(r_{ij})$. Let the function $u(r)$ be a table, one value $u_a$ for each bin of the distance. Then $U_\theta = \sum_au_a\,n_a(\mathbf R)$, where $n_a$ counts the pairs with a distance in bin $a$, and the average of $n_a$ is proportional to the radial distribution function $g(r_a)$ of [Lecture 5.2](../5_fluids/02_liquids.md). The relative entropy is at its minimum when the pair distribution of the model equals that of the data.

So the problem is to find the pair potential that produces a given $g(r)$. The potential of mean force $w(r) = -k_BT\ln g(r)$ is not that potential. It contains the pair potential and, in addition, the effect of all other particles on the pair. A simulation with $w(r)$ as the pair potential counts that effect twice.

:::{important} **Iterative Boltzmann inversion**

$$
u_0(r) = -k_BT\ln g_{\rm ref}(r)
\qquad\qquad
u_{k+1}(r) = u_k(r) + k_BT\ln\frac{g_k(r)}{g_{\rm ref}(r)}
$$

- $g_{\rm ref}(r)$: the pair distribution of the detailed simulation. $g_k(r)$: the pair distribution of a simulation of the coarse model with the potential $u_k$.
- The start is the potential of mean force, which is the pair potential at low density.
- Where the model has too many pairs, $g_k > g_{\rm ref}$, the potential is raised.
- The iteration stops when $g_k = g_{\rm ref}$, the minimum of the relative entropy for pair potentials.
- **Henderson's theorem:** at a given density and temperature, two pair potentials with the same $g(r)$ differ by a constant at most.
:::

:::{tip} **Going further: one pair potential for each pair distribution**
:class: dropdown

**Step 1: the condition of the minimum.** For the tabulated potential $\partial U_\theta/\partial u_a = n_a$, so the gradient of the relative entropy vanishes when

$$
\langle n_a\rangle_{\rm data} = \langle n_a\rangle_{\rm model}\;\;\text{for every bin}
\qquad\Longleftrightarrow\qquad
g_{\rm model}(r) = g_{\rm ref}(r)
$$

**Step 2: suppose two pair potentials give the same $g(r)$.** Call their total energies $U_1$ and $U_2$ and their free energies $F_1$ and $F_2$. The Gibbs-Bogoliubov inequality of [Appendix B5](05_variational.md), used in both directions, reads

$$
F_2 \le F_1 + \langle U_2 - U_1\rangle_1
\qquad\qquad
F_1 \le F_2 + \langle U_1 - U_2\rangle_2
$$

**Step 3: the two averages are the same number.** The average of a sum over pairs needs only the pair distribution:

$$
\langle U_2 - U_1\rangle = \frac{N\rho}{2}\int d\mathbf r\;\big[u_2(r) - u_1(r)\big]\,g(r) \equiv \Delta
$$

and $g$ is the same in both ensembles. The two inequalities become $F_2 - F_1 \le \Delta$ and $F_2 - F_1 \ge \Delta$, so both hold as equalities.

**Step 4: equality means equal distributions.** The gap of the Gibbs-Bogoliubov inequality is a relative entropy between the two Boltzmann distributions. It vanishes only if they are the same, that is, if $U_2 - U_1$ is the same constant for every configuration. Then $u_2(r) - u_1(r)$ is a constant.

- This is Henderson's argument of 1974. In the language of step 3 of the previous derivation: the relative entropy is convex in the table $u_a$, so its minimum is unique.
- The update of the box treats each bin on its own, with the response of a dilute gas, $\delta\ln g = -\beta\,\delta u$. Newton's method with the full covariance matrix of the counts $n_a$ is called inverse Monte Carlo.
- Unique does not mean well determined. Where a large change of $u$ changes $g$ only a little, the potential comes out with large errors.
- This is the inverse Ising problem of [Appendix B3](03_boltzmann_machines.md) in continuous space. The pair distribution plays the role of the correlations and the pair potential the role of the couplings.
:::

A test needs a case where the answer is known. The cell simulates a two-dimensional Lennard-Jones fluid at the density $\rho\sigma^2 = 0.5$ and the temperature $k_BT/\varepsilon = 1$, with the Langevin dynamics of [Lecture 6.1](../6_kinetics/01_langevin.md), and keeps only its pair distribution. The iteration then has to find the Lennard-Jones potential again.

```{code-cell} python
:tags: [hide-input]
N_p, B_rep, rho, kT_f = 64, 6, 0.5, 1.0                    # particles, independent replicas, density, temperature
L_box, RC = np.sqrt(N_p / rho), 3.0
n_tab = 1500
r_tab = (np.arange(n_tab) + 0.5) * RC / n_tab              # fine grid for the force table
bins = np.linspace(0, RC, 76); r_mid = 0.5 * (bins[1:] + bins[:-1])
iu = np.triu_indices(N_p, 1)
lj = lambda r: 4 * (np.maximum(r, 0.6)**-12 - np.maximum(r, 0.6)**-6) - 4 * (RC**-12 - RC**-6)

def simulate(u_mid, rng, n_steps=2000, burn=400, stride=8, dt=0.005, gamma=2.0):
    """Langevin dynamics of the replicas with a pair potential given on the bin centers. Returns g(r)."""
    f_tab = np.clip(-np.gradient(np.interp(r_tab, r_mid, u_mid), r_tab), -300, 300) / r_tab
    f_tab = np.append(f_tab, 0.0); f_tab[0] = 0.0          # no force beyond the cutoff, none of a particle on itself
    side = int(np.sqrt(N_p))
    grid = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2) + 0.5) * L_box / side
    R = np.tile(grid, (B_rep, 1, 1)) + 0.02 * rng.normal(size=(B_rep, N_p, 2))
    V = np.sqrt(kT_f) * rng.normal(size=R.shape)
    def force(R):
        d = R[:, :, None, :] - R[:, None, :, :]
        d -= L_box * np.rint(d / L_box)                    # nearest periodic image
        r = np.sqrt(np.einsum("bijk,bijk->bij", d, d))
        idx = np.minimum((r * (n_tab / RC)).astype(np.intp), n_tab)
        return np.einsum("bij,bijk->bik", f_tab[idx], d), r
    F, r = force(R)
    c1, c2 = np.exp(-gamma * dt), np.sqrt(kT_f * (1 - np.exp(-2 * gamma * dt)))
    hist = np.zeros(len(bins) - 1); n_frames = 0
    for step in range(n_steps):
        V += 0.5 * dt * F; R += 0.5 * dt * V
        V = c1 * V + c2 * rng.normal(size=V.shape)
        R += 0.5 * dt * V
        F, r = force(R)
        V += 0.5 * dt * F
        if step >= burn and step % stride == 0:
            hist += np.histogram(r[:, iu[0], iu[1]], bins)[0]; n_frames += 1
    shell = np.pi * (bins[1:]**2 - bins[:-1]**2)
    return hist / (n_frames * B_rep * (N_p * (N_p - 1) / 2) * shell / L_box**2)

rng = np.random.default_rng(1)
g_ref = simulate(lj(r_mid), rng, n_steps=5000)             # the detailed simulation; its potential is hidden from here on
seen = g_ref > 0.02
first = np.argmax(seen)
def with_core(u):
    """Continue the potential into the core, where g = 0, with the slope of its first points; zero at the cutoff."""
    u = u.copy()
    slope = (u[first + 1] - u[first]) / (r_mid[first + 1] - r_mid[first])
    u[:first] = u[first] + slope * (r_mid[:first] - r_mid[first])
    return u - u[-1]

u_pmf = with_core(np.where(seen, -kT_f * np.log(np.maximum(g_ref, 1e-12)), 0.0))
u_k, g_iter, err = u_pmf.copy(), [], []
for k in range(10):
    g_k = simulate(u_k, rng)
    g_iter.append(g_k); err.append(np.sqrt(np.mean((g_k - g_ref)[seen]**2)))
    both = seen & (g_k > 0.02)
    u_k = with_core(u_k + np.where(both, kT_f * np.log(np.maximum(g_k, 1e-12) / np.maximum(g_ref, 1e-12)), 0.0))
u_ibi = u_k
g_fin = simulate(u_ibi, rng)
tail = (r_mid > 1.0) & (r_mid < 2.9)
rms = lambda u: np.sqrt(np.mean((u - lj(r_mid))[tail]**2))
print("rms difference of g(r) from the reference, iterations 0 to 9:", np.round(err, 3))
print(f"after the last update: {np.sqrt(np.mean((g_fin - g_ref)[seen]**2)):.3f}")
print(f"second peak of g: reference {g_ref[r_mid > 1.6].max():.2f}, model with the potential of mean force {g_iter[0][r_mid > 1.6].max():.2f}")
print(f"rms difference from the true potential for r > 1: potential of mean force {rms(u_pmf):.3f}, after 10 iterations {rms(u_ibi):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: cg_ibi
# Iterative Boltzmann inversion for a two-dimensional Lennard-Jones fluid: pair distributions and pair potentials
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax[0].plot(r_mid, g_ref, color="k", lw=1.6)
ax[0].plot(r_mid, g_iter[0], color=ORANGE)
ax[0].plot(r_mid[::2], g_fin[::2], "o", color=TEAL, ms=4)
ax[0].axhline(1, color=GRAY, lw=0.8)
ax[0].text(1.45, 2.35, "model with\n$-k_BT\\ln g$ as potential", color=ORANGE, ha="left", fontsize=11)
ax[0].text(1.45, 1.75, "after 10 iterations (dots)\nand reference (line)", color=TEAL, ha="left", fontsize=11)
ax[0].set(xlabel=r"$r/\sigma$", ylabel="$g(r)$", xlim=(0.7, 3.0), ylim=(0, 2.9))

ax[1].plot(r_mid, lj(r_mid), color="k", lw=1.6)
ax[1].plot(r_mid[seen], u_pmf[seen], color=ORANGE)
ax[1].plot(r_mid[seen], u_ibi[seen], "o", color=TEAL, ms=4)
ax[1].axhline(0, color=GRAY, lw=0.8)
ax[1].text(1.6, 0.62, r"$-k_BT\ln g_{\rm ref}$", color=ORANGE, ha="left", fontsize=11)
ax[1].text(1.6, -0.75, "after 10 iterations (dots)\nand true potential (line)", color=TEAL, ha="left", fontsize=11)
ax[1].set(xlabel=r"$r/\sigma$", ylabel=r"pair potential $/\varepsilon$", xlim=(0.7, 3.0), ylim=(-1.25, 1.0))
fig.tight_layout()
plt.show()
```

Fig. Iterative Boltzmann inversion for a two-dimensional Lennard-Jones fluid at $\rho\sigma^2 = 0.5$ and $k_BT/\varepsilon = 1$. Left: the pair distribution of the reference simulation (black), of a model that uses the potential of mean force as its pair potential (orange) and of the model after 10 iterations (teal). Right: the Lennard-Jones potential (black), the potential of mean force (orange) and the potential after 10 iterations (teal).

- **The potential of mean force oscillates, and the true potential does not.** The barrier near $1.5\sigma$ and the second well near $2\sigma$ are the shells of neighbors. They are correlations that pass through third particles.
- **Used as a pair potential, the potential of mean force gives too much structure.** The shells are built once by the potential and once more by the packing.
- **The iteration removes the indirect part.** After 10 iterations the model has the pair distribution of the reference. Its potential differs from the Lennard-Jones potential by $0.06\,\varepsilon$ on average, against $0.21\,\varepsilon$ for the potential of mean force.
- **The tail is the least certain part.** A change of the potential at large distance changes $g(r)$ only a little, so the noise of $g$ is amplified there.

:::{note} **Example: one step of the inversion**

At some distance the reference has $g_{\rm ref} = 0.80$, and the model with the present potential has $g_k = 0.92$. The temperature is $k_BT = \varepsilon$. How is the potential changed there?

**Solution.** The model has too many pairs at this distance, so the potential is raised:

$$
u_{k+1} - u_k = k_BT\ln\frac{g_k}{g_{\rm ref}} = \varepsilon\ln\frac{0.92}{0.80} = 0.14\,\varepsilon
$$

In a dilute gas, where $g = e^{-\beta u}$, this change would lower $g$ by the factor $e^{-0.14} = 0.87$, to 0.80, and one step would be enough. In a liquid the change at one distance also moves $g$ at all other distances, so the step is repeated.
:::

In this test the detailed model had a pair potential, so the right answer existed. For a real coarse-grained model it does not.

- **The best pair potential is not the potential of mean force.** The many-body potential of mean force of a coarse-grained liquid is not a sum over pairs. The pair potential from the inversion reproduces $g(r)$ and nothing else: not the three-body correlations, the energy or the pressure.
- **It depends on the state.** A pair potential fitted at one density and temperature absorbs the many-body terms of that state. At another state it gives the wrong structure. This is the transferability problem.
- **Structure and forces give different pair potentials.** Force matching with pair functions as its basis returns the pair forces closest to the many-body mean force. They do not reproduce $g(r)$ exactly. Which is better depends on the property that the model is for.

### Machine-learned potentials

The same regression is done one level down. The detailed model is now quantum mechanics, with nuclei and electrons. The kept coordinates are the positions of the nuclei, and the removed ones are the electrons. In the Born-Oppenheimer approximation the electrons are in their ground state for every position of the nuclei, so the free energy of the removed coordinates is an energy: the ground-state energy $E(\mathbf R)$, the potential energy surface. An electronic structure calculation returns $E$ and the forces $-\nabla E$ for one configuration, at a cost that grows steeply with the number of electrons. A **machine-learned potential** is a fit to some thousands of such calculations, which is then evaluated millions of times in the molecular dynamics of [Lecture 5.4](../5_fluids/04_MD.md).

Three things differ from force matching for a coarse-grained model.

- **The labels have no thermal noise.** The removed coordinates do not fluctuate, and the force on a nucleus is the gradient of $E$. The floor of the least-squares error is zero, and the fit can be as accurate as the model is flexible.
- **Energies and forces are both available,** and both enter the fit.
- **The model must hold for any number of atoms,** since it is trained on small systems and used on large ones.

:::{important} **A machine-learned potential**

$$
E_\theta(\mathbf R) = \sum_{i=1}^N\varepsilon_\theta\big(\text{environment of atom } i\big)
$$

$$
\mathcal L(\theta) = \sum_{\rm configurations}\Big[\big(E_\theta - E\big)^2 + w\sum_{i=1}^N\big|-\nabla_iE_\theta - \mathbf F_i\big|^2\Big]
$$

- $\varepsilon_\theta$: the energy of one atom, a function of the positions of its neighbors within a cutoff. The sum makes the energy extensive and the cost proportional to $N$.
- The environment enters through **descriptors** that do not change when the system is translated or rotated, or when two atoms of the same element are exchanged. The model then has the symmetries of the energy exactly.
- $E$, $\mathbf F_i$: the energy and the forces of the reference calculation. $w$ sets the weight of the forces.
- The forces of the model are the gradient of $E_\theta$, so the dynamics conserves energy.
- One configuration gives one energy and $3N$ force components.
:::

:::{tip} **Going further: descriptors and body order**
:class: dropdown

The steps are written for atoms in a plane, as in the code below. In three dimensions spherical harmonics take the place of $e^{im\theta}$.

**Step 1: the neighbor density of atom $i$.**

$$
\rho_i(\mathbf r) = \sum_{j\ne i}\delta(\mathbf r - \mathbf r_{ij}) \qquad \mathbf r_{ij} = \mathbf r_j - \mathbf r_i
$$

It does not change under a translation, or under an exchange of two neighbors.

**Step 2: project it** on radial functions $\phi_k(r)$ and angular functions $e^{im\theta}$:

$$
c^{(i)}_{km} = \sum_{j\ne i}\phi_k(r_{ij})\,e^{im\theta_{ij}}
$$

A rotation of the system by the angle $\alpha$ multiplies $c_{km}$ by $e^{im\alpha}$.

**Step 3: invariants of first order.** The coefficients with $m = 0$ do not change at all. A model that is linear in them is

$$
\sum_i\sum_k\theta_k\,c^{(i)}_{k0} = \sum_i\sum_{j\ne i}u(r_{ij}) \qquad u(r) = \sum_k\theta_k\phi_k(r)
$$

a pair potential.

**Step 4: invariants of second order.** In the product $c_{km}c^*_{lm}$ the factors $e^{im\alpha}$ cancel:

$$
p^{(i)}_{kl,m} = {\rm Re}\,\big[c^{(i)}_{km}\,c^{(i)*}_{lm}\big] = \sum_{j,\,j'}\phi_k(r_{ij})\,\phi_l(r_{ij'})\cos m\big(\theta_{ij} - \theta_{ij'}\big)
$$

Each term depends on two neighbors and the angle between them: a three-body energy.

- These are the two kinds of symmetry functions of Behler and Parrinello, radial and angular. In three dimensions the coefficients carry the two indices $l$ and $m$ of a spherical harmonic, and the sum of $c_{klm}c^*_{k'lm}$ over $m$ is the power spectrum of the smooth overlap of atomic positions (SOAP).
- Products of three coefficients give four-body terms, and so on. The atomic cluster expansion organizes the series by body order.
- A neural network or a Gaussian process on these descriptors is a nonlinear function of them, which adds higher body orders without adding descriptors.
- Message-passing networks learn the radial functions, and pass the coefficients on to the neighbors. Equivariant networks keep the coefficients with $m \ne 0$ between the layers and form invariants only at the end.
:::

:::{tip} **Going further: a linear fit to energies and forces**
:class: dropdown

**Step 1: a model that is linear in the descriptors.** With the descriptors $D_a(\mathbf R)$ summed over atoms:

$$
E_\theta(\mathbf R) = \sum_a\theta_aD_a(\mathbf R) \qquad\qquad -\nabla_iE_\theta = -\sum_a\theta_a\nabla_iD_a(\mathbf R)
$$

Energies and forces are both linear in $\theta$. Each energy and each force component is one row of a matrix $X$, and the labels form a vector $y$.

**Step 2: least squares with a penalty.** Minimizing $|X\theta - y|^2 + \lambda|\theta|^2$ gives

$$
\theta = \big(X^{\rm T}X + \lambda\,\mathbb 1\big)^{-1}X^{\rm T}y
$$

**Step 3: the Bayesian reading** of [Appendix B1](01_bayes_maxent.md). The sum of squares is minus the logarithm of a Gaussian likelihood, and the penalty is minus the logarithm of a Gaussian prior for $\theta$. The solution is the maximum of the posterior, and the posterior is Gaussian with the covariance $\sigma^2(X^{\rm T}X + \lambda\mathbb 1)^{-1}$, where $\sigma^2$ is the variance of the labels around the model.

- The posterior gives an error bar for every prediction. It is large for configurations unlike those in the training set.
- Written in terms of the labels in place of the parameters, the same model is a Gaussian process, the form used by the Gaussian approximation potentials.
- A neural network replaces the linear function, and gradient descent on $\mathcal L$ replaces the matrix inverse. The forces are then obtained by automatic differentiation.
:::

:::{note} **Example: counting the labels**

A cluster of six atoms in a plane is described by a linear model with 117 parameters. How many configurations are needed to determine them from energies alone, and from energies and forces?

**Solution.** From energies alone there is one equation for each configuration, so at least 117 configurations are needed. With forces, each configuration adds $2\times6 = 12$ force components. Three combinations of them carry no information, because the total force and the total torque vanish for any energy that is invariant to translation and rotation. That leaves $1 + 9 = 10$ equations for each configuration, and 12 configurations are enough in principle.

For 100 atoms in three dimensions the ratio is one energy to $300 - 6 = 294$ independent force components. A reference calculation returns the forces at little extra cost, so most of the information in a training set is in its forces.
:::

The test is of the same kind as for the inversion. The cell defines a reference energy for six atoms in a plane, which plays the role of the quantum calculation. It has Morse pair terms and a three-body term that favors angles of 120 degrees between neighbors, so no pair potential represents it. Configurations are drawn at $k_BT = 0.15$ of the well depth with the Metropolis algorithm of [Lecture 4.3](../4_ising/02_MCMC.md).

```{code-cell} python
:tags: [hide-input]
N_at, RC_m = 6, 2.6
off = 1 - np.eye(N_at)

def geometry(R):
    """Distances r_ij and unit vectors n_ij for configurations R of shape (..., N_at, 2)."""
    d = R[..., :, None, :] - R[..., None, :, :]
    r = np.sqrt((d**2).sum(-1) + np.eye(N_at))             # ones on the diagonal, removed by the factor off
    return r, d / r[..., None]

def cut(r):
    """Smooth cutoff: 1 at r = 0, 0 beyond RC_m."""
    return (1 - np.clip(r / RC_m, 0, 1)**2)**2

def e_ref(R, lam=1.5):
    """Reference energy: Morse pairs plus a three-body term that favors angles of 120 degrees."""
    r, n = geometry(R)
    pair = ((1 - np.exp(-3.0 * (r - 1.0)))**2 - 1) * cut(r) * off
    h = np.exp(-(r - 1.0)**2 / 0.18) * cut(r) * off        # weight of a neighbor
    cosang = np.einsum("...ijd,...ikd->...ijk", n, n)      # cosine of the angle j-i-k
    three = np.einsum("...ij,...ik,...ijk->...", h, h, (cosang + 0.5)**2) - 2.25 * np.einsum("...ij,...ij->...", h, h)
    return 0.5 * pair.sum((-1, -2)) + 0.5 * lam * three

def forces(energy, R, h=1e-4):
    """Forces -dE/dR by central differences."""
    F = np.zeros_like(R)
    for i in range(N_at):
        for a in range(2):
            Rp = R.copy(); Rp[..., i, a] += h
            Rm = R.copy(); Rm[..., i, a] -= h
            F[..., i, a] = -(energy(Rp) - energy(Rm)) / (2 * h)
    return F

def sample_cluster(kT, n, rng, k_trap=0.3, n_rep=100, burn=300, stride=20, step=0.12):
    """Metropolis sampling of n_rep clusters in a weak trap, one atom at a time. Returns n configurations."""
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.arange(5) * 2 * np.pi / 5] + [[0, 0]])
    R = ring[None] + 0.05 * rng.normal(size=(n_rep, N_at, 2))
    total = lambda R: e_ref(R) + 0.5 * k_trap * (R**2).sum((-1, -2))
    E = total(R); out = []; sweep = 0
    while len(out) * n_rep < n:
        for i in range(N_at):
            Rn = R.copy(); Rn[:, i] += step * rng.normal(size=(n_rep, 2))
            En = total(Rn)
            acc = rng.random(n_rep) < np.exp(-(En - E) / kT)
            R[acc] = Rn[acc]; E[acc] = En[acc]
        sweep += 1
        if sweep > burn and sweep % stride == 0:
            out.append(R.copy())
    return np.concatenate(out)[:n]

rng = np.random.default_rng(0)
R_train = sample_cluster(0.15, 400, rng); E_train, F_train = e_ref(R_train), forces(e_ref, R_train)
R_test = sample_cluster(0.15, 300, rng);  E_test, F_test = e_ref(R_test), forces(e_ref, R_test)
print(f"training set at kT = 0.15: energies {E_train.mean():.2f} +/- {E_train.std():.2f}, force components +/- {F_train.std():.2f}")
```

The model is linear in the descriptors of the first derivation: eight radial functions, and the angular channels $m = 0, 1, 2$. One version keeps the two-body descriptors only, which makes it a pair potential.

```{code-cell} python
:tags: [hide-input]
K_rad, M_ang, width = 8, 2, 0.25
centers = np.linspace(0.7, 2.3, K_rad)
iuK = np.triu_indices(K_rad)

def features(R, body=3):
    """Descriptors of a configuration: sums over atoms of invariants of the neighbor density."""
    r, n = geometry(R)
    phi = np.exp(-(r[..., None] - centers)**2 / (2 * width**2)) * (cut(r) * off)[..., None]   # radial functions of each neighbor
    angle = np.arctan2(n[..., 1], n[..., 0])
    feats = [phi.sum(-2).sum(-2)]                                                             # two-body: sums over neighbors
    if body == 3:
        for m in range(M_ang + 1):
            c = np.einsum("...ijk,...ij->...ik", phi, np.exp(1j * m * angle))                 # density coefficients c_km of atom i
            p = np.einsum("...ik,...il->...ikl", c, c.conj()).real                            # power spectrum, invariant to rotation
            feats.append(p[..., iuK[0], iuK[1]].sum(-2))
    return np.concatenate(feats, -1)

def design(R, body, h=1e-4):
    """Rows of the linear model: one for the energy and one for each force component, by central differences."""
    rows = [np.concatenate([features(R, body), np.ones((len(R), 1))], 1)]
    for i in range(N_at):
        for a in range(2):
            Rp = R.copy(); Rp[:, i, a] += h
            Rm = R.copy(); Rm[:, i, a] -= h
            rows.append(np.concatenate([-(features(Rp, body) - features(Rm, body)) / (2 * h), np.zeros((len(R), 1))], 1))
    return rows

def fit(R, E, F, body, use_forces, ridge=1e-9):
    """Ridge regression of the energies, and of the forces if use_forces, on the descriptors."""
    rows = design(R, body)
    X, y = rows[0], E
    if use_forces:
        X = np.concatenate(rows); y = np.concatenate([E] + [F[:, i, a] for i in range(N_at) for a in range(2)])
    scale = np.abs(X).max(0) + 1e-12
    Xs = X / scale
    return np.linalg.solve(Xs.T @ Xs + ridge * len(y) * np.eye(Xs.shape[1]), Xs.T @ y) / scale

def predict(c, R, body):
    rows = design(R, body)
    return rows[0] @ c, np.stack([row @ c for row in rows[1:]], 1).reshape(len(R), N_at, 2)

def errors(c, R, E, F, body):
    Ep, Fp = predict(c, R, body)
    return np.sqrt(np.mean((Ep - E)**2)), np.sqrt(np.mean((Fp - F)**2))

print(f"parameters: {features(R_train[:1], 2).shape[1] + 1} in the two-body model, {features(R_train[:1], 3).shape[1] + 1} with three-body terms")
c2 = fit(R_train[:100], E_train[:100], F_train[:100], 2, True)
c3 = fit(R_train[:100], E_train[:100], F_train[:100], 3, True)
print("rms error on 300 test configurations, after training on 100 configurations with forces:")
print("   two-body model:   energy %.4f, force %.4f" % errors(c2, R_test, E_test, F_test, 2))
print("   three-body model: energy %.4f, force %.4f" % errors(c3, R_test, E_test, F_test, 3))
n_train = np.array([10, 20, 50, 100, 200, 400])
curve = {uf: np.array([errors(fit(R_train[:n], E_train[:n], F_train[:n], 3, uf), R_test, E_test, F_test, 3) for n in n_train])
         for uf in (False, True)}
print("training configurations:               ", n_train)
print("force error, trained on energies:      ", np.round(curve[False][:, 1], 3))
print("force error, trained on energies and forces:", np.round(curve[True][:, 1], 3))
```

```{code-cell} python
:tags: [hide-input]
# fig: cg_mlp
# A linear machine-learned potential for a six-atom cluster: predicted against reference forces, and learning curves
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
F2, F3 = predict(c2, R_test, 2)[1], predict(c3, R_test, 3)[1]
ax[0].plot([-6, 6], [-6, 6], color="k", lw=0.8)
ax[0].plot(F_test.ravel()[::3], F2.ravel()[::3], ".", color=ORANGE, ms=3)
ax[0].plot(F_test.ravel()[::3], F3.ravel()[::3], ".", color=TEAL, ms=3)
ax[0].text(-5.5, 4.6, "two-body model", color=ORANGE, ha="left", fontsize=11)
ax[0].text(-5.5, 3.6, "with three-body terms", color=TEAL, ha="left", fontsize=11)
ax[0].set(xlabel="reference force", ylabel="predicted force", xlim=(-6, 6), ylim=(-6, 6))

ax[1].loglog(n_train, curve[False][:, 1], "o-", color=CARDINAL)
ax[1].loglog(n_train, curve[True][:, 1], "o-", color=TEAL)
ax[1].axhline(errors(c2, R_test, E_test, F_test, 2)[1], color=ORANGE, ls="--")
ax[1].text(11, 0.45, "two-body model", color=ORANGE, ha="left", fontsize=11)
ax[1].text(60, 0.42, "energies\nonly", color=CARDINAL, ha="left", fontsize=11)
ax[1].text(11, 0.03, "energies and forces", color=TEAL, ha="left", fontsize=11)
ax[1].set(xlabel="training configurations", ylabel="rms force error", xlim=(8, 500), ylim=(0.015, 2))
fig.tight_layout()
plt.show()
```

Fig. A machine-learned potential for a cluster of six atoms. Left: predicted against reference force components on 300 test configurations, for the model with two-body descriptors (orange) and the model with three-body descriptors (teal), both trained on 100 configurations. Right: the error of the forces of the three-body model against the number of training configurations, trained on energies only (red) and on energies and forces (teal). The dashed line is the two-body model.

- **The two-body model has a floor.** Its force error is about half the spread of the forces, and more data do not lower it. The family does not contain the answer.
- **With three-body descriptors the error falls by a factor of about 25.** The body order of the descriptors has to match that of the physics.
- **Forces carry most of the information.** With forces, 20 configurations give an error within a factor of two of the final one. From energies alone the fit fails until the number of configurations exceeds the number of parameters, 117, as the example predicted.

#### A model is trusted only where it was trained

The training set came from one ensemble, $k_BT = 0.15$. The next cell tests the same model on configurations from other temperatures, and trains a second model with half of its configurations from $k_BT = 0.4$.

```{code-cell} python
:tags: [hide-input]
temps = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
R_hot = sample_cluster(0.4, 100, rng); E_hot, F_hot = e_ref(R_hot), forces(e_ref, R_hot)
c_mix = fit(np.concatenate([R_train[:50], R_hot[:50]]), np.concatenate([E_train[:50], E_hot[:50]]),
            np.concatenate([F_train[:50], F_hot[:50]]), 3, True)
rel, E_at = {"cold": [], "mixed": []}, {}
for T in temps:
    R_T = sample_cluster(T, 200, rng); E_T, F_T = e_ref(R_T), forces(e_ref, R_T); E_at[T] = E_T
    for name, c in (("cold", c3), ("mixed", c_mix)):
        rel[name].append(errors(c, R_T, E_T, F_T, 3)[1] / F_T.std())
print("temperature of the test set:               ", temps)
print("relative force error, trained at 0.15:     ", np.round(rel["cold"], 3))
print("relative force error, trained at 0.15 and 0.4:", np.round(rel["mixed"], 3))
```

```{code-cell} python
:tags: [hide-input]
# fig: cg_mlp_extrapolation
# Energies of the cluster at two temperatures, and the force error of two models against the temperature of the test set
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
for T, col in ((0.15, TEAL), (0.4, CARDINAL)):
    ax[0].hist(E_at[T], bins=28, range=(-4.6, -0.4), color=col, alpha=0.55, density=True)
ax[0].text(-4.5, 0.98, "$k_BT = 0.15$\n(training)", color=TEAL, ha="left", fontsize=11)
ax[0].text(-1.5, 0.98, "$k_BT = 0.4$", color=CARDINAL, ha="left", fontsize=11)
ax[0].set(xlabel="energy of the cluster", ylabel="probability density", xlim=(-4.7, -0.4), ylim=(0, 1.25))

ax[1].semilogy(temps, rel["cold"], "o-", color=TEAL)
ax[1].semilogy(temps, rel["mixed"], "s-", color=PURPLE)
ax[1].axvline(0.15, color=GRAY, lw=0.8, ls=":")
ax[1].text(0.31, 0.085, "trained at 0.15", color=TEAL, ha="right", fontsize=11)
ax[1].text(0.33, 0.027, "trained at\n0.15 and 0.4", color=PURPLE, ha="left", fontsize=11)
ax[1].set(xlabel="$k_BT$ of the test set", ylabel="relative force error", xlim=(0.03, 0.52), ylim=(0.008, 0.2))
fig.tight_layout()
plt.show()
```

Fig. Left: the energies of the cluster at the temperature of the training set (teal) and at $k_BT = 0.4$ (red). Right: the force error, relative to the spread of the forces, against the temperature of the test set, for the model trained at $k_BT = 0.15$ (teal circles) and for a model trained on the same number of configurations, half from each temperature (purple squares). The dotted line marks the training temperature.

- **The hot cluster visits configurations that the cold one never does.** Most of their energies lie above the range of the training set.
- **The relative error grows by a factor of 7 between the training temperature and $k_BT = 0.5$.** Nothing in the fit warns of this. The error on a test set from the training ensemble stays small.
- **Training data from the new ensemble help,** at some cost at low temperature, since the model has a fixed number of parameters.
- **In practice the training set is grown where the model is uncertain.** A simulation with the model runs until a measure of uncertainty, such as the disagreement between several fitted models, becomes large. The reference calculation is done for that configuration, and the model is fitted again. This is called active learning.

#### From this model to current ones

The linear model of the cell has the structure of all machine-learned potentials. The families differ in the descriptors and in the function of them.

- **Neural networks on fixed descriptors.** Behler and Parrinello (2007) wrote the energy as a sum of atomic energies, each a neural network of radial and angular symmetry functions. Deep potential molecular dynamics is of this kind.
- **Kernels.** Gaussian approximation potentials (2010) use a Gaussian process on the power spectrum of the neighbor density, and come with error bars.
- **Message passing.** SchNet learns its descriptors by passing messages between neighboring atoms. The equivariant networks NequIP and MACE pass vectors and tensors, and need far fewer training configurations.
- **Coarse-grained models.** A neural network for the coarse-grained potential, trained by force matching, represents the many-body potential of mean force that pair potentials cannot. Its labels are noisy, with the floor of the force-matching section.
- **The limits are those of this lecture.** Locality leaves out long-ranged electrostatics ([Lecture 5.3](../5_fluids/03_electrolytes.md)) unless it is added. The model is no better than its reference method, and it is reliable only near its training data.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Relation
  - Meaning
* - coarse-grained potential
  - $U(\mathbf R) = -k_BT\ln\int d\mathbf r\,e^{-\beta u}\,\delta(M(\mathbf r) - \mathbf R)$
  - a free energy; contains the entropy of the removed coordinates and depends on the state
* - mean force
  - $-\nabla U(\mathbf R) = \langle\mathbf f\rangle_{\mathbf R}$
  - the gradient of the potential of mean force is the average force at fixed $\mathbf R$
* - force matching
  - $\chi^2 = \langle|\mathbf F_\theta - \mathbf f|^2\rangle \to \min$
  - least squares returns the mean force; the floor is the variance of the force
* - relative entropy
  - $\partial D/\partial\theta_a = \beta\,(\langle\partial_aU_\theta\rangle_{\rm data} - \langle\partial_aU_\theta\rangle_{\rm model})$
  - maximum likelihood; the learning rule of the Boltzmann machine
* - Boltzmann inversion
  - $u_{k+1} = u_k + k_BT\ln(g_k/g_{\rm ref})$
  - removes indirect correlations; one pair potential for each $g(r)$
* - machine-learned potential
  - $E_\theta = \sum_i\varepsilon_\theta(\text{environment of } i)$
  - regression of quantum energies and forces on symmetric descriptors
* - limits
  - 
  - state dependence, representability, no dynamics, extrapolation
```

Further reading: W. G. Noid, J. Chem. Phys. **139**, 090901 (2013); F. Ercolessi and J. B. Adams, Europhys. Lett. **26**, 583 (1994); S. Izvekov and G. A. Voth, J. Phys. Chem. B **109**, 2469 (2005); W. G. Noid and coworkers, J. Chem. Phys. **128**, 244114 (2008); M. S. Shell, J. Chem. Phys. **129**, 144108 (2008); R. L. Henderson, Phys. Lett. A **49**, 197 (1974); A. P. Lyubartsev and A. Laaksonen, Phys. Rev. E **52**, 3730 (1995); D. Reith, M. Pütz and F. Müller-Plathe, J. Comput. Chem. **24**, 1624 (2003); J. Behler and M. Parrinello, Phys. Rev. Lett. **98**, 146401 (2007); A. P. Bartók, M. C. Payne, R. Kondor and G. Csányi, Phys. Rev. Lett. **104**, 136403 (2010); L. Zhang, J. Han, H. Wang, R. Car and W. E, Phys. Rev. Lett. **120**, 143001 (2018); K. T. Schütt and coworkers, J. Chem. Phys. **148**, 241722 (2018); S. Batzner and coworkers, Nat. Commun. **13**, 2453 (2022); I. Batatia and coworkers, *MACE*, Adv. Neural Inf. Process. Syst. **35** (2022); J. Wang and coworkers, ACS Cent. Sci. **5**, 755 (2019); O. T. Unke and coworkers, Chem. Rev. **121**, 10142 (2021).

This lecture fitted energy functions, which fix the equilibrium distribution and say nothing about time. [Appendix B7](07_markov_models.md) fits models of the dynamics. A Markov state model is a master equation estimated from trajectories, and maximum caliber is the maximum entropy principle applied to paths.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A barrier made of entropy

A particle moves in a channel with the energy $u(x, y) = \tfrac12k(x)\,y^2$. The stiffness is $k_0$ far from the origin and rises to $9k_0$ at $x = 0$, where the channel has a constriction. (a) Find the potential of mean force $W(x)$ and the height of its barrier. (b) How does the rate of crossing depend on temperature, according to [Lecture 6.4](../6_kinetics/04_rates.md)? (c) What would a coarse-grained model with the potential $W(x)$ of one temperature predict at another temperature?

:::{admonition} **Solution**
:class: dropdown solution

(a) The integral over $y$ is Gaussian, so $W(x) = \tfrac12k_BT\ln k(x) + \text{const}$. The barrier is

$$
W(0) - W(\pm\infty) = \frac{k_BT}{2}\ln\frac{9k_0}{k_0} = k_BT\ln3 = 1.10\,k_BT
$$

The energy is zero along the whole floor of the channel. The barrier is the logarithm of the ratio of the widths, 3.

(b) The rate is proportional to $e^{-\Delta W/k_BT} = 1/3$ at every temperature. The Arrhenius plot of this rate has no slope beyond that of the prefactor: the activation energy is zero, and the barrier is an activation entropy, $\Delta S^\ddagger = -k_B\ln3$.

(c) A model with the fixed potential $W_{T_1}(x) = \tfrac12k_BT_1\ln k(x)$, simulated at $T_2$, has the barrier $1.10\,k_BT_1$ and the Boltzmann factor $3^{-T_1/T_2}$. It predicts a rate that rises with temperature, with an activation energy of $1.10\,k_BT_1$. The right answer is $1/3$. A coarse-grained potential that is used away from its own temperature turns entropy into energy.
:::

#### Problem 2: The noise floor of force matching

For the channel of the lecture, $u = u_0(x) + \tfrac12k(x)y^2$ with $k(x) = k_0e^{-2ax}$. (a) Find the force along $x$ in a configuration $(x, y)$, and its mean and variance over $y$ at fixed $x$. (b) Evaluate the floor of $\chi^2$ for $e^{2a} = 4$ and $k_BT = 0.3$, and compare with the output of the fit in the lecture. (c) The mean force at one value of $x$ is wanted to within 0.01. How many independent configurations at that $x$ are needed?

:::{admonition} **Solution**
:class: dropdown solution

(a) The force is $f = -\partial u/\partial x = -u_0'(x) + a\,k(x)\,y^2$. At fixed $x$ the coordinate $y$ is Gaussian with $\langle y^2\rangle = k_BT/k$ and $\langle y^4\rangle = 3(k_BT/k)^2$ ([Appendix A1](../appendix_a/a1_gaussian.md)), so

$$
\langle f\rangle_x = -u_0'(x) + a\,k_BT
$$

$$
{\rm var}_x(f) = a^2k^2\big(\langle y^4\rangle - \langle y^2\rangle^2\big) = 2\,(a\,k_BT)^2
$$

(b) With $a = \tfrac12\ln4 = 0.693$: $2\,(0.693\times0.3)^2 = 0.086$. The fit of the lecture reached $\chi^2 = 0.090$ with 20 000 configurations, which is the same within the sampling error of a variance. The variance does not depend on $x$ here, so the floor is the same number for the whole channel.

(c) The mean of $n$ independent values has the variance $0.086/n$. For a standard error of 0.01, $n = 0.086/10^{-4} = 860$. The fit pools the configurations of neighboring $x$ through its basis functions, which is why 20 000 configurations in all were enough for 19 knots.
:::

#### Problem 3: A harmonic model of a quartic well

The potential of mean force of one coordinate is $W(x) = c\,x^4$. It is fitted with the harmonic model $U_\kappa(x) = \tfrac12\kappa x^2$. (a) Show that for any $W$ and any smooth function $G$, $\langle W'G\rangle = k_BT\,\langle G'\rangle$. (b) Find $\kappa$ from force matching. (c) Find $\kappa$ from relative entropy minimization. (d) Evaluate $\kappa$ for the quartic well, where $\langle x^2\rangle = 0.338\sqrt{k_BT/c}$. What does the result say about transferability?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $p = e^{-\beta W}/Z$, $W'p = -k_BT\,p'$. An integration by parts gives

$$
\langle W'G\rangle = -k_BT\int p'\,G\,dx = k_BT\int p\,G'\,dx = k_BT\,\langle G'\rangle
$$

(b) The model force is $-\kappa x$ and the mean force is $-W'$. Minimizing $\chi^2 = \langle(\kappa x - W')^2\rangle$ over $\kappa$ gives $\kappa\langle x^2\rangle = \langle xW'\rangle$. By (a) with $G = x$, $\langle xW'\rangle = k_BT$, so

$$
\kappa = \frac{k_BT}{\langle x^2\rangle}
$$

(c) The gradient of the relative entropy vanishes when $\langle\partial U_\kappa/\partial\kappa\rangle$ is the same in the data and in the model: $\tfrac12\langle x^2\rangle_{\rm data} = \tfrac12\langle x^2\rangle_{\rm model} = k_BT/2\kappa$. Again $\kappa = k_BT/\langle x^2\rangle$. For this family the two methods agree: both return the Gaussian with the variance of the data.

(d) $\kappa = k_BT/(0.338\sqrt{k_BT/c}) = 2.96\sqrt{c\,k_BT}$. The spring constant of the model grows with temperature, although the potential $W$ that it stands for does not depend on temperature at all. A model that cannot represent the potential absorbs the mismatch into parameters that depend on the state.
:::

#### Problem 4: Boltzmann inversion for hard spheres

At low density the pair distribution of a fluid is $g(r) = e^{-\beta u(r)}\,[1 + \rho\,c(r)]$ with $c(r) = \int d\mathbf r_3\,f(r_{13})f(r_{23})$, where $f = e^{-\beta u} - 1$ is the Mayer function of [Lecture 5.1](../5_fluids/01_virial.md). (a) For hard spheres of diameter $\sigma$, show that $c(r)$ is the volume of the overlap of two spheres of radius $\sigma$ at the distance $r$, which is $\tfrac{\pi}{12}(4\sigma + r)(2\sigma - r)^2$ for $r < 2\sigma$. (b) Find the potential of mean force at contact for the packing fraction $\eta = \pi\rho\sigma^3/6 = 0.1$. (c) The potential of mean force is used as the start of an iterative Boltzmann inversion. What does the iteration converge to?

:::{admonition} **Solution**
:class: dropdown solution

(a) For hard spheres $f = -1$ where the spheres overlap, $r < \sigma$, and 0 elsewhere. The product $f(r_{13})f(r_{23})$ is 1 where particle 3 is within $\sigma$ of both particle 1 and particle 2, and 0 elsewhere. Its integral is the volume common to two spheres of radius $\sigma$ around particles 1 and 2.

(b) At contact, $r = \sigma$, the overlap volume is $\tfrac{\pi}{12}(5\sigma)(\sigma^2) = \tfrac{5\pi}{12}\sigma^3$, and $\rho = 6\eta/\pi\sigma^3$:

$$
\begin{aligned}
w(\sigma^+) &= -k_BT\ln\big[1 + \rho\,c(\sigma)\big] = -k_BT\ln\Big(1 + \frac{5\eta}{2}\Big) \\
&= -k_BT\ln1.25 = -0.22\,k_BT
\end{aligned}
$$

Two hard spheres attract each other in the fluid, although there is no attraction in the potential. When they touch, the volumes that each excludes to the centers of the other spheres overlap, and the other spheres gain that volume. This is the depletion attraction.

(c) By Henderson's theorem one pair potential gives this $g(r)$ at this density, and it is the hard-sphere potential. The iteration removes the well: a simulation with the well as part of the pair potential has too many pairs near contact, $g_k > g_{\rm ref}$, and the update raises the potential there until it is zero outside the core.
:::

#### Problem 5: Body order

A model for atoms in a plane uses $K$ radial functions and the angular channels $m = 0, \ldots, M$. (a) Show that a model that is linear in the descriptors $c_{k0}$ is a pair potential. (b) Count the descriptors $p_{kl,m}$ with $k \le l$, and the parameters of the model of the lecture, $K = 8$ and $M = 2$. (c) A square and a rhombus with angles of 80 and 100 degrees, of four atoms each, have the same side. Which descriptors distinguish them?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\sum_i\sum_k\theta_kc^{(i)}_{k0} = \sum_i\sum_{j\ne i}\sum_k\theta_k\phi_k(r_{ij}) = 2\sum_{i<j}u(r_{ij})$ with $u(r) = \sum_k\theta_k\phi_k(r)$. The energy is a sum over pairs of a function of the distance.

(b) For each $m$ there are $K(K+1)/2$ pairs $k \le l$, so $(M + 1)K(K+1)/2 = 3\times36 = 108$ three-body descriptors. With the 8 two-body descriptors that makes 116, and with the constant 117 parameters.

(c) The two shapes have the same four sides and differ in their diagonals and angles. The two-body descriptors see the diagonals, as distances, if the cutoff of the radial functions reaches them. If the cutoff includes only the nearest neighbors, each atom has two neighbors at the same distance in both shapes and the two-body descriptors are identical. The descriptors $p_{kl,m}$ with $m \ge 1$ contain $\cos m(\theta_{ij} - \theta_{ij'})$, the angle between the two neighbors, which is 90 degrees in the square and not in the rhombus. They distinguish the shapes with any cutoff.
:::

#### Problem 6: Is the fitted pair potential transferable? (project)

Use the code of the lecture. (a) Repeat the iterative Boltzmann inversion at $\rho\sigma^2 = 0.3$ and at $0.7$, with $k_BT/\varepsilon = 1$. Is the same potential recovered? Where are its errors largest, and why? (b) Add a three-body term to the reference fluid, for example a penalty for each triplet of mutual neighbors. Fit a pair potential by the inversion at one density, and use it at another. Compare $g(r)$ with the reference there. (c) Compute the pressure of the reference fluid and of the pair model at the fitting density from the virial. Explain the difference with the dropdown on the energy of a coarse-grained model.

#### Problem 7: Active learning for the cluster (project)

Use the code of the lecture. (a) Fit five three-body models to five random subsets of 50 training configurations at $k_BT = 0.15$. For test configurations at several temperatures, plot the spread of the five predicted forces against the true error. Is the spread a useful warning? (b) Start from 20 configurations. Run Metropolis sampling at $k_BT = 0.4$ with the energy of the model, and whenever the spread exceeds a threshold, compute the reference energy and forces for that configuration and fit again. How many reference calculations are needed to reach the accuracy of the model trained on 100 configurations?

#### Problem 8: The channel at other temperatures and widths

Use the widget of the lecture. (a) Set the width ratio to 4 and vary the temperature. What changes in the potential of mean force, and what happens to the fraction of configurations in the wide well? (b) At which temperature does the tilt between the wells equal the barrier of the bare double well? What does the potential of mean force look like there? (c) Set the width ratio to 1. Explain the result. (d) Lower the number of configurations $N$ until the force-matched potential visibly departs from the exact one. Where does it fail first, and why?
