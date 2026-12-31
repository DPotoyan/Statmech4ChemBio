---
kernelspec:
  name: python3
  display_name: Python 3
---

# Electrolytes and Debye-Hückel Theory

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/03_electrolytes.html)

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

- The Coulomb interaction is long-ranged. The virial coefficients of ions diverge, and a salt solution departs from ideal behavior in proportion to the **square root** of its concentration.
- The **Bjerrum length** $\ell_B$ is the distance at which two unit charges interact with the energy $k_BT$. It is 0.71 nm in water and 28 nm in a hydrocarbon.
- Every ion gathers a cloud of opposite charge, its **ion atmosphere**. The cloud cancels the charge of the ion at large distance: the interaction is **screened**, $w(r) \propto e^{-\kappa r}/r$.
- The **Debye length** $1/\kappa$ is the thickness of the cloud. In water it is $0.30\ \mathrm{nm}/\sqrt{I}$ with the ionic strength $I$ in mol/L, about 0.8 nm in blood plasma.
- The cloud lowers the free energy of every ion. The **Debye-Hückel limiting law**, $\ln\gamma_\pm = -|z_+z_-|\,\ell_B\kappa/2$, contains only the charges, the solvent and the temperature.
- Debye-Hückel is a mean-field theory with Gaussian fluctuations. It fails when ions bind each other with several $k_BT$, as multivalent ions do, and when the Debye length shrinks below the size of an ion.

:::

### Salt water is not a dilute gas

A solution of 1 mM NaCl holds as few ions per volume as a gas at a twentieth of an atmosphere. By the standards of [Lecture 5.1](01_virial.md) it should be ideal to a part in a hundred thousand. Its ions are in fact 3.5% away from ideal, and the way the deviation grows is unlike any gas.

The measure of non-ideality in solution is the **activity coefficient** $\gamma$, defined by the chemical potential,

$$
\mu_i = \mu_i^\circ + k_BT\ln\big(\gamma_i\,c_i\big)
$$

so that $k_BT\ln\gamma_i$ is the part of the chemical potential that is due to the interactions between the solute particles. Cations and anions cannot be added separately, and experiments give the **mean** activity coefficient $\gamma_\pm$, the geometric mean over the ions of the salt.

```{code-cell} python
:tags: [hide-input]
# measured mean activity coefficients in water at 25 C, from the tables of Robinson and Stokes, Electrolyte Solutions
molality = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])     # mol/kg, close to mol/L here
measured = {
    "NaCl":  dict(zp=1, zm=1, color=TEAL,   gamma=np.array([0.965, 0.952, 0.928, 0.903, 0.872, 0.822, 0.779, 0.734, 0.681, 0.657])),
    "CaCl2": dict(zp=2, zm=1, color=ORANGE, gamma=np.array([0.888, 0.851, 0.787, 0.727, 0.664, 0.577, 0.517, 0.469, 0.444, 0.495])),
    "ZnSO4": dict(zp=2, zm=2, color=PURPLE, gamma=np.array([0.700, 0.608, 0.477, 0.387, 0.298, 0.202, 0.150, 0.104, 0.063, 0.043])),
}
names = {"NaCl": "NaCl", "CaCl2": r"CaCl$_2$", "ZnSO4": r"ZnSO$_4$"}

LB = 0.7147                                              # Bjerrum length of water at 25 C, nm
NA = 0.6022                                              # particles per nm^3 in a solution of 1 mol/L
D_ION = 0.4                                              # diameter of an ion, nm

def ionic_strength(c, zp, zm):
    """Ionic strength of a salt of cations zp and anions zm at concentration c."""
    nu_p, nu_m = zm / np.gcd(zp, zm), zp / np.gcd(zp, zm)
    return 0.5 * c * (nu_p * zp**2 + nu_m * zm**2)

def kappa(I, lb=LB):
    """Inverse Debye length in 1/nm at ionic strength I in mol/L."""
    return np.sqrt(8 * np.pi * lb * NA * I)

def ln_gamma(I, zp, zm, d=0.0, lb=LB):
    """Debye-Hueckel mean activity coefficient: limiting law for d = 0, extended law for ions of diameter d."""
    k = kappa(I, lb)
    return -zp * zm * lb * k / (2 * (1 + k * d))
```

```{code-cell} python
:tags: [hide-input]
# fig: el_sqrt
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
low = molality <= 0.1
for key in ("NaCl", "CaCl2"):
    s = measured[key]
    ax.plot(molality[low], np.log(s["gamma"][low]), "o-", color=s["color"], ms=6, lw=1.6)
    bx.plot(np.sqrt(molality[low]), np.log(s["gamma"][low]), "o", color=s["color"], ms=6)
    cc = np.linspace(0, 0.014, 50)
    bx.plot(np.sqrt(cc), ln_gamma(ionic_strength(cc, s["zp"], s["zm"]), s["zp"], s["zm"]), color=CARDINAL, lw=1.6)
ax.axhline(0, color=GRAY, lw=1)
bx.axhline(0, color=GRAY, lw=1)
ax.text(0.06, -0.14, "NaCl", color=TEAL)
ax.text(0.06, -0.47, r"CaCl$_2$", color=ORANGE)
ax.text(0.035, 0.02, "ideal solution", color="black", fontsize=11)
bx.text(0.2, -0.1, "NaCl", color=TEAL)
bx.text(0.2, -0.37, r"CaCl$_2$", color=ORANGE)
bx.text(0.008, -0.69, "straight lines\nthrough the origin", color=CARDINAL, fontsize=11)
ax.set(xlabel="concentration $c$ (mol/L)", ylabel=r"$\ln\gamma_\pm$", xlim=(0, 0.105), ylim=(-0.72, 0.06))
bx.set(xlabel=r"$\sqrt{c}$  (mol/L)$^{1/2}$", ylabel=r"$\ln\gamma_\pm$", xlim=(0, 0.33), ylim=(-0.72, 0.06))
plt.show()
```

Fig. Measured mean activity coefficients of NaCl and CaCl$_2$ in water at 25 °C, up to 0.1 mol/L. Left: against the concentration. Right: the same points against its square root, with straight lines through the origin (red).

- **Against the concentration the curves start with a vertical tangent.** A virial series would start as a straight line with slope $2B_2$. No finite $B_2$ fits.
- **Against $\sqrt{c}$ the first points fall on a straight line.** The non-ideality of a salt grows as $\sqrt{c}$, a power that no expansion in the density contains.
- **The slope depends on the charges.** CaCl$_2$ falls about three and a half times as steeply as NaCl. The chemical identity of the ions has not entered.

Three questions for this lecture:

- **Why does the virial expansion fail** for charges, and what replaces it?
- **What does an ion see around it** in a salt solution, and how far does its charge reach?
- **Where does $\sqrt{c}$ come from**, and when does the theory that gives it stop working?

### Why the virial expansion fails for charges

Take the ions as charged spheres in a continuum with the dielectric constant $\varepsilon_r$ of the solvent. This is the solution picture of Lecture 5.1: the solvent has been averaged out, and what is left between two ions is a potential of mean force. For ions far apart it is Coulomb's law, weakened by the solvent.

:::{important} **Bjerrum length**

$$
\frac{u_{ij}(r)}{k_BT} = z_iz_j\,\frac{\ell_B}{r}, \qquad \ell_B = \frac{e^2}{4\pi\varepsilon_0\varepsilon_rk_BT}
$$

- $z_i$: the charge of ion $i$ in units of the elementary charge $e$.
- $\ell_B$: the **Bjerrum length**, the distance at which two unit charges have the energy $k_BT$.
- Water at 25 °C, $\varepsilon_r = 78.4$: $\ell_B = 0.71$ nm. Vacuum: 56 nm.
- Closer than $\ell_B$ the electrostatic energy wins, farther out the thermal motion does.
:::

Put this potential into the second virial coefficient, $B_2 = -2\pi\int(e^{-u/k_BT} - 1)\,r^2dr$, and expand the exponential at large distance:

$$
e^{-u_{ij}/k_BT} - 1 = -z_iz_j\frac{\ell_B}{r} + \frac{z_i^2z_j^2}{2}\frac{\ell_B^2}{r^2} - \cdots
$$

- **The first term**, integrated with $r^2dr$, grows as $R^2$ with the upper limit $R$. Summed over cations and anions it cancels, because the solution is neutral.
- **The second term** does not cancel: $\int_0^R(\ell_B/r)^2r^2dr = \ell_B^2R$ grows without limit.
- **Every virial coefficient diverges.** The potential falls off as $1/r$ and the number of ions within $r$ grows as $r^3$. An ion never interacts with one partner at a time.

The series in the density has to be summed as a whole. Debye and Hückel did it in 1923 with a physical argument: the ions arrange themselves so that the long range disappears.

:::{note} **Example: why salt dissolves in water and not in oil**

Two ions of opposite unit charge touch at a distance of 0.4 nm. Find their electrostatic energy in units of $k_BT$ at 25 °C in water ($\varepsilon_r = 78.4$) and in a hydrocarbon ($\varepsilon_r = 2$).

**Solution.** The energy is $-\ell_B/r$ in units of $k_BT$, and $\ell_B$ scales as $1/\varepsilon_r$:

$$
\ell_B^{\rm water} = 0.71\ \mathrm{nm}, \qquad \ell_B^{\rm oil} = 0.71\ \mathrm{nm}\times\frac{78.4}{2} = 28\ \mathrm{nm}
$$

$$
\frac{u}{k_BT} = -\frac{0.71}{0.4} = -1.8\ \text{in water}, \qquad \frac{u}{k_BT} = -\frac{28}{0.4} = -70\ \text{in oil}
$$

In water the thermal motion separates the pair easily. In oil the pair is bound by 70 $k_BT$, and the ions stay in the crystal. The dielectric constant decides whether a solvent can hold free ions.
:::

### The ion atmosphere

Fix one ion of charge $z_0e$ at the origin and ask for the mean electrostatic potential $\psi(r)$ around it. Two statements determine it.

- **Electrostatics.** The potential obeys Poisson's equation, with the charge density of all the other ions as its source: $\nabla^2\psi = -\rho(r)/\varepsilon_0\varepsilon_r$.
- **Statistical mechanics.** The density of ions of species $i$ at the distance $r$ is $n_i\,g_{0i}(r) = n_i\,e^{-w_{0i}(r)/k_BT}$, with the potential of mean force of [Lecture 5.2](02_liquids.md).

The approximation of Debye and Hückel is to take the potential of mean force as the charge times the mean potential, $w_{0i}(r) = z_ie\,\psi(r)$. An ion in the cloud feels the average field and not the momentary positions of its neighbors. This is a mean-field closure, the same step as in [Lecture 4.4](../4_ising/03_MF.md).

:::{important} **Poisson-Boltzmann equation**

$$
\nabla^2\psi = -\frac{e}{\varepsilon_0\varepsilon_r}\sum_iz_i\,n_i\,e^{-z_ie\psi/k_BT}
$$

- $\psi(r)$: the mean electrostatic potential at the distance $r$ from the central ion.
- $n_i$: the number density of ions of species $i$ far from it. Neutrality: $\sum_iz_in_i = 0$.
- Right side: each species is enriched or depleted by its Boltzmann factor in the mean potential.
- A closed equation for $\psi$, and nonlinear.
:::

Where the potential energy of an ion is small against $k_BT$, expand the exponential. The constant term vanishes by neutrality, and the linear term gives an equation that can be solved by hand.

:::{important} **Debye length**

$$
\nabla^2\psi = \kappa^2\psi, \qquad \kappa^2 = 4\pi\ell_B\sum_in_iz_i^2 = 8\pi\ell_BN_AI
$$

- $1/\kappa$: the **Debye length**, also written $\lambda_D$.
- $I = \tfrac12\sum_ic_iz_i^2$: the **ionic strength**, with $c_i$ the concentrations in mol per volume. For a 1:1 salt $I = c$, for a 2:1 salt $3c$, for a 2:2 salt $4c$.
- Water at 25 °C: $1/\kappa = 0.304\ \mathrm{nm}/\sqrt{I}$ with $I$ in mol/L.
- More salt, higher charges, a lower dielectric constant: all shorten the Debye length.
:::

:::{list-table}
:header-rows: 1
:widths: 40 30 30

* - solution in water at 25 °C
  - ionic strength
  - Debye length
* - pure water, pH 7
  - $10^{-7}$ mol/L
  - 960 nm
* - 1 mM NaCl
  - 0.001 mol/L
  - 9.6 nm
* - 10 mM NaCl
  - 0.01 mol/L
  - 3.0 nm
* - blood plasma, cytosol
  - about 0.15 mol/L
  - 0.8 nm
* - 1 M NaCl
  - 1 mol/L
  - 0.30 nm
* - 0.1 M MgSO$_4$
  - 0.4 mol/L
  - 0.48 nm
:::

The solution around an ion is Coulomb's law times an exponential.

:::{important} **Screened Coulomb potential**

$$
\frac{w_{ij}(r)}{k_BT} = z_iz_j\,\ell_B\,\frac{e^{-\kappa(r - d)}}{(1 + \kappa d)\,r} \;\;\xrightarrow{\;d\to0\;}\;\; z_iz_j\,\ell_B\,\frac{e^{-\kappa r}}{r}
$$

- $w_{ij}(r)$: the potential of mean force between ions $i$ and $j$ in the solution. $d$: the diameter of an ion, the closest approach of two centers.
- Closer than $1/\kappa$: Coulomb's law. Farther: nothing.
- The cloud around an ion carries exactly the opposite charge, and most of it sits near the distance $1/\kappa$.
- A long-ranged potential has become a short-ranged one. Virial coefficients built on $w$ are finite.
:::

:::{tip} **Going further: solving the linearized equation around an ion**
:class: dropdown

**Linearize.** With $e^{-z_ie\psi/k_BT} \approx 1 - z_ie\psi/k_BT$ the sum on the right of the Poisson-Boltzmann equation becomes

$$
\sum_iz_in_i - \frac{e\psi}{k_BT}\sum_iz_i^2n_i = -\frac{e\psi}{k_BT}\sum_iz_i^2n_i
$$

and the equation is $\nabla^2\psi = \kappa^2\psi$ with $\kappa^2 = (e^2/\varepsilon_0\varepsilon_rk_BT)\sum_in_iz_i^2 = 4\pi\ell_B\sum_in_iz_i^2$.

**Use the spherical symmetry.** For a function of $r$ alone, $\nabla^2\psi = \frac1r\frac{d^2}{dr^2}(r\psi)$. So $r\psi$ obeys the equation of an exponential:

$$
\frac{d^2}{dr^2}\big(r\psi\big) = \kappa^2\,r\psi \quad\Longrightarrow\quad \psi(r) = A\,\frac{e^{-\kappa r}}{r}
$$

The growing solution $e^{+\kappa r}$ is excluded because the potential vanishes far away.

**Fix the constant at the surface of the ion.** No other ion can come closer than $d$, so the sphere of radius $d$ holds the charge $z_0e$ alone. By Gauss's law the field at its surface is that of the bare ion:

$$
-\psi'(d) = \frac{z_0e}{4\pi\varepsilon_0\varepsilon_rd^2} \quad\Longrightarrow\quad A = \frac{z_0e}{4\pi\varepsilon_0\varepsilon_r}\,\frac{e^{\kappa d}}{1 + \kappa d}
$$

**Write the result.**

$$
\psi(r) = \frac{z_0e}{4\pi\varepsilon_0\varepsilon_r}\,\frac{e^{-\kappa(r - d)}}{(1 + \kappa d)\,r}, \qquad r > d
$$

Multiplying by the charge $z_je$ of a second ion and dividing by $k_BT$ gives the box. In nuclear physics the same function is the Yukawa potential.
:::

:::{tip} **Going further: the charge of the cloud**
:class: dropdown

**Read the charge density off the equation.** Poisson's equation and $\nabla^2\psi = \kappa^2\psi$ together give

$$
\rho(r) = -\varepsilon_0\varepsilon_r\,\kappa^2\,\psi(r)
$$

The cloud has the sign opposite to the central ion, everywhere.

**Add it up.** With $\psi$ from the previous derivation,

$$
\int_d^\infty\rho(r)\,4\pi r^2dr = -z_0e\,\frac{\kappa^2e^{\kappa d}}{1 + \kappa d}\int_d^\infty r\,e^{-\kappa r}\,dr = -z_0e
$$

because $\int_d^\infty r\,e^{-\kappa r}dr = (1 + \kappa d)\,e^{-\kappa d}/\kappa^2$. The cloud neutralizes the ion exactly. This is why nothing is left at large distance.

**Find where the charge sits.** The charge in a shell is $4\pi r^2\rho(r)\,dr \propto r\,e^{-\kappa r}\,dr$, which has its maximum at $r = 1/\kappa$. The cloud is a diffuse shell at the Debye length.

**Find the potential that the cloud makes at the ion.** Subtract the potential of the bare ion from $\psi$ at $r = d$:

$$
\psi_{\rm cloud} = \frac{z_0e}{4\pi\varepsilon_0\varepsilon_rd}\Big[\frac{1}{1 + \kappa d} - 1\Big] = -\frac{z_0e}{4\pi\varepsilon_0\varepsilon_r}\,\frac{\kappa}{1 + \kappa d}
$$

It is the potential of the charge $-z_0e$ placed on a sphere of radius $d + 1/\kappa$. The thermodynamics of the solution follows from this one number.
:::

```{code-cell} python
:tags: [hide-input]
# fig: el_screening
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
r = np.linspace(0.2, 6, 500)
ax.plot(r, LB / r, color="black", ls="--", lw=1.8, label="no salt")
ax.axhline(1, color=GRAY, lw=1)
ax.text(3.4, 1.06, "thermal energy", color="black", fontsize=11)
for c, col, name in ((0.01, TEAL, "10 mM"), (0.1, PURPLE, "100 mM"), (1.0, ORANGE, "1 M")):
    k = kappa(c)
    ax.plot(r, LB * np.exp(-k * r) / r, color=col, label=name)
    bx.plot(r, k * k * r * np.exp(-k * r), color=col)
    bx.plot([1 / k, 1 / k], [0, k / np.e], color=col, lw=1, ls=":")
ax.legend(loc="lower center", bbox_to_anchor=(1.15, 1.0), ncol=4, columnspacing=1.6)
ax.set(xlabel="distance $r$ (nm)", ylabel=r"$|w(r)|/k_BT$ of two unit charges", xlim=(0, 6), ylim=(0, 2))
bx.set(xlabel="distance $r$ (nm)", ylabel="charge of the cloud per nm", xlim=(0, 6), ylim=(0, 1.3))
plt.show()

for c in (0.001, 0.01, 0.1, 0.15, 1.0):
    print(f"1:1 salt at {c:5.3f} mol/L: Debye length {1 / kappa(c):5.2f} nm, kappa d = {kappa(c) * D_ION:4.2f}")
```

Fig. Screening in water at 25 °C by a 1:1 salt at three concentrations, for point ions. Left: the interaction of two unit charges in units of $k_BT$, without salt (dashed) and with salt. Right: how the charge of the cloud around an ion is distributed over the distance, $\kappa^2r\,e^{-\kappa r}$. Dotted lines mark the Debye lengths.

- **Without salt two charges feel each other across many nanometers.** At 6 nm the energy is still 0.12 $k_BT$.
- **In 100 mM salt the interaction is gone at 2 nm.** At 1 M it does not reach past the neighboring water molecules.
- **The cloud is a shell at the Debye length**, wide and thin at low salt, tight at high salt. Each curve on the right has the area 1: one unit of counter-charge.

:::{note} **Example: the Debye length in a cell**

The cytosol contains about 140 mM K$^+$, 10 mM Na$^+$ and 10 mM Mg$^{2+}$, balanced by monovalent anions. Find the ionic strength and the Debye length at 25 °C.

**Solution.** Neutrality requires $140 + 10 + 2\times10 = 170$ mM of monovalent anions. Then

$$
I = \tfrac12\big[0.140 + 0.010 + 0.010\times2^2 + 0.170\big]\ \mathrm{mol/L} = 0.18\ \mathrm{mol/L}
$$

$$
\frac1\kappa = \frac{0.304\ \mathrm{nm}}{\sqrt{0.18}} = 0.72\ \mathrm{nm}
$$

The Debye length is the size of two or three water molecules. A protein is 4 nm across and DNA is 2 nm thick. Inside a cell, charges on two macromolecules feel each other only when the surfaces are within a nanometer.
:::

The widget shows the cloud around a cation and the potential that is left of its charge. Add salt and watch the cloud contract.

```{anywidget} ../widgets/debye_screening.mjs
{"salt": "11", "logc": -1}
```

- **Move the salt slider across four decades.** The Debye length changes by a factor of 100, the Bjerrum length not at all.
- **Lower the dielectric constant.** The Bjerrum length grows and the Debye length shrinks: the solvent is losing its hold on the ions.
- **Switch to the 2:2 salt.** The cloud is tighter at the same concentration, and the caption warns that the theory is leaving its range.

### Testing the theory by simulation

The model behind the theory, charged hard spheres in a dielectric continuum, can be simulated directly. A Monte Carlo program needs only the energy $z_iz_j\ell_Bk_BT/r$ of each pair and a rule against overlap. Its output is the exact structure of the model, with every correlation that the mean-field closure left out.

```{code-cell} python
:tags: [hide-input]
from numba import njit

@njit
def ion_mc(pos, q, L, lb, d, n_sweeps, n_equil, n_bins, every, seed):
    """Metropolis Monte Carlo of charged hard spheres of diameter d in a periodic cube of side L.
    Energy of a pair in units of k_B T: q_i q_j lb / r, with r to the nearest periodic copy."""
    np.random.seed(seed)
    pos = pos.copy()
    N = pos.shape[0]
    r_max = 0.5 * L
    dr = r_max / n_bins
    h_like, h_unlike = np.zeros(n_bins), np.zeros(n_bins)
    e_sum, n_samples = 0.0, 0
    new = np.zeros(3)
    for sweep in range(n_sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            step = 0.5 * L if np.random.random() < 0.5 else 0.5 * d      # long jumps and short ones
            for k in range(3):
                new[k] = pos[i, k] + (2.0 * np.random.random() - 1.0) * step
            dE, overlap = 0.0, False
            for j in range(N):
                if j == i:
                    continue
                r2_old, r2_new = 0.0, 0.0
                for k in range(3):
                    x = pos[i, k] - pos[j, k]
                    x -= L * np.round(x / L)
                    r2_old += x * x
                    x = new[k] - pos[j, k]
                    x -= L * np.round(x / L)
                    r2_new += x * x
                if r2_new < d * d:                               # hard cores
                    overlap = True
                    break
                dE += lb * q[i] * q[j] * (1.0 / np.sqrt(r2_new) - 1.0 / np.sqrt(r2_old))
            if overlap:
                continue
            if dE <= 0.0 or np.random.random() < np.exp(-dE):
                for k in range(3):
                    pos[i, k] = new[k]
        if sweep >= n_equil and (sweep - n_equil) % every == 0:
            e = 0.0
            for i in range(N - 1):
                for j in range(i + 1, N):
                    r2 = 0.0
                    for k in range(3):
                        x = pos[i, k] - pos[j, k]
                        x -= L * np.round(x / L)
                        r2 += x * x
                    r = np.sqrt(r2)
                    e += lb * q[i] * q[j] / r
                    if r < r_max:
                        if q[i] * q[j] > 0:
                            h_like[int(r / dr)] += 1
                        else:
                            h_unlike[int(r / dr)] += 1
            e_sum += e / N
            n_samples += 1
    return h_like, h_unlike, n_samples, e_sum / n_samples

def simulate(c, z=1, n_pairs=108, n_sweeps=3000, n_equil=600, dr=0.04, every=4, seed=1, lb=LB, d=D_ION):
    """A z:z salt at concentration c (mol/L) in water: n_pairs cations and n_pairs anions.
    Returns the two radial distribution functions and the energy per ion in units of k_B T."""
    N = 2 * n_pairs
    L = (n_pairs / (NA * c)) ** (1 / 3)
    m = int(np.ceil(N ** (1 / 3)))
    sites = np.array([(i, j, k) for i in range(m) for j in range(m) for k in range(m)], float)
    np.random.default_rng(seed).shuffle(sites)
    pos = (sites[:N] + 0.5) * L / m
    q = np.concatenate([np.full(n_pairs, float(z)), np.full(n_pairs, -float(z))])
    n_bins = int(0.5 * L / dr)
    h_like, h_unlike, n_samples, u = ion_mc(pos, q, L, lb, d, n_sweeps, n_equil, n_bins, every, seed)
    edges = np.linspace(0, 0.5 * L, n_bins + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3)
    g_unlike = h_unlike / (n_samples * n_pairs * n_pairs * shell / L**3)
    g_like = h_like / (n_samples * n_pairs * (n_pairs - 1) * shell / L**3)
    return dict(c=c, z=z, L=L, N=N, r=r, g_unlike=g_unlike, g_like=g_like, u=u, kappa=kappa(c * z * z, lb))

def w_dh(r, zz, k, lb=LB, d=D_ION):
    """Debye-Hueckel potential of mean force in units of k_B T, for the product of charges zz."""
    return zz * lb * np.exp(-k * (r - d)) / ((1 + k * d) * r)
```

```{code-cell} python
:tags: [hide-input]
# fig: el_gr
salt = {c: simulate(c, n_sweeps=9000) for c in (0.1, 1.0)}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
for ax, c in zip(axes, (0.1, 1.0)):
    s = salt[c]
    out = s["r"] > D_ION
    rr = np.linspace(D_ION, 3.2, 300)
    ax.axhline(1, color=GRAY, lw=1)
    ax.plot(s["r"][out], s["g_unlike"][out], "o", color=TEAL, ms=3.5, label="cation and anion")
    ax.plot(s["r"][out], s["g_like"][out], "o", color=ORANGE, ms=3.5, label="two cations")
    ax.plot(rr, np.exp(w_dh(rr, 1, s["kappa"])), color=CARDINAL, lw=1.8, label="Debye-Hückel")
    ax.plot(rr, np.exp(-w_dh(rr, 1, s["kappa"])), color=CARDINAL, lw=1.8)
    ax.set(xlabel="distance $r$ (nm)", xlim=(0, 3.2 if c < 0.5 else 2.0), ylim=(0, 3.6))
    ax.text(0.97, 0.93, "0.1 mol/L" if c < 0.5 else "1 mol/L", transform=ax.transAxes, ha="right", va="top")
axes[0].set_ylabel("$g(r)$")
axes[0].legend(loc="lower center", bbox_to_anchor=(1.15, 1.0), ncol=3, columnspacing=1.4, handletextpad=0.4)
plt.show()

print("energy per ion in units of k_BT")
print("  c (mol/L)   kappa d   simulation   Debye-Hueckel")
for c, s in salt.items():
    k = s["kappa"]
    print(f"    {c:4.1f}       {k * D_ION:4.2f}      {s['u']:6.3f}        {-LB * k / (2 * (1 + k * D_ION)):6.3f}")
```

Fig. Radial distribution functions of a 1:1 salt in water at 25 °C, with ions of diameter 0.4 nm. Points: Monte Carlo simulation of charged hard spheres, for a cation and an anion (teal) and for two ions of the same sign (orange). Red lines: $g = e^{-w/k_BT}$ with the screened potential of Debye and Hückel. Left: 0.1 mol/L. Right: 1 mol/L.

- **At 0.1 mol/L the theory has no adjustable parameter and passes through the points.** An anion is three times as likely as chance to touch a cation, and a second cation is three times less likely.
- **The cloud is in the data**: the excess of opposite charge, the teal points above the orange ones, extends to about two Debye lengths.
- **At 1 mol/L the theory starts to slip.** The Debye length, 0.30 nm, is now shorter than an ion, and the simulation shows more contact pairs than the theory.

### The free energy of the cloud

The ion sits in the potential of its own cloud, and that potential has the opposite sign. From the dropdown above, $\psi_{\rm cloud} = -(z_ie/4\pi\varepsilon_0\varepsilon_r)\,\kappa/(1 + \kappa d)$. The work of charging the ion in this potential is the excess chemical potential, and that is the activity coefficient.

:::{important} **Debye-Hückel limiting law**

$$
\ln\gamma_i = -\frac{z_i^2\,\ell_B\,\kappa}{2}, \qquad \ln\gamma_\pm = -\frac{|z_+z_-|\,\ell_B\,\kappa}{2}
$$

$$
\log_{10}\gamma_\pm = -0.509\,|z_+z_-|\,\sqrt{I} \quad\text{in water at 25 °C, } I \text{ in mol/L}
$$

- $k_BT\ln\gamma_i$: the free energy of an ion in its cloud. Negative: ions are more stable in a salt solution than alone.
- $\kappa \propto \sqrt{I}$: the square root of the opening figure.
- Only charges, dielectric constant and temperature appear. It is a law for all salts in the limit of low concentration.
- **Extended law**, for ions of diameter $d$: divide by $1 + \kappa d$.
:::

:::{tip} **Going further: charging an ion in its cloud**
:class: dropdown

**Scale the charge of one ion.** Let ion $i$ carry the charge $\lambda z_ie$, with $\lambda$ from 0 to 1, while all other ions keep their charges. One ion does not change $\kappa$.

**The cloud follows the charge.** In the linear theory the potential of the cloud is proportional to the charge that it screens:

$$
\psi_{\rm cloud}(\lambda) = -\frac{\lambda z_ie}{4\pi\varepsilon_0\varepsilon_r}\,\frac{\kappa}{1 + \kappa d}
$$

**Add up the work.** Bringing the charge $z_ie\,d\lambda$ to the ion costs $\psi_{\rm cloud}(\lambda)\,z_ie\,d\lambda$. The work against the ion's own bare field is the same in every solution and belongs to $\mu_i^\circ$.

$$
\mu_i^{\rm ex} = \int_0^1\psi_{\rm cloud}(\lambda)\,z_ie\,d\lambda = -\frac{z_i^2e^2}{8\pi\varepsilon_0\varepsilon_r}\,\frac{\kappa}{1 + \kappa d}
$$

**Divide by $k_BT$.** With $e^2/4\pi\varepsilon_0\varepsilon_rk_BT = \ell_B$ and $\mu_i^{\rm ex} = k_BT\ln\gamma_i$,

$$
\ln\gamma_i = -\frac{z_i^2\,\ell_B\,\kappa}{2\,(1 + \kappa d)}
$$

**Take the mean over the salt.** A salt with $\nu_+$ cations and $\nu_-$ anions has $\ln\gamma_\pm = (\nu_+\ln\gamma_+ + \nu_-\ln\gamma_-)/(\nu_+ + \nu_-)$. Neutrality, $\nu_+z_+ = \nu_-|z_-|$, turns the average of $z_i^2$ into $|z_+z_-|$.

The factor $\tfrac12$ is the mark of a charging process: the cloud is built up together with the charge. The same factor appears in the mean-field energy of Lecture 4.4.
:::

:::{tip} **Going further: free energy, osmotic pressure and the missing virial series**
:class: dropdown

**Scale all charges together**, $e \to \lambda e$. Then $\kappa \to \lambda\kappa$, and for point ions the energy of each ion in its cloud is $\tfrac12z_i\lambda e\,\psi_{\rm cloud}$. Per volume, using $\ell_B\sum_in_iz_i^2 = \kappa^2/4\pi$:

$$
\frac{U^{\rm ex}(\lambda)}{V} = -\sum_in_i\,\frac{(\lambda z_i)^2\,\ell_B\,\lambda\kappa}{2}\,k_BT = -\frac{k_BT\,\kappa^3}{8\pi}\,\lambda^3
$$

**Integrate over the coupling.** The Coulomb energy is proportional to $\lambda^2$, so $dF/d\lambda = 2U^{\rm ex}(\lambda)/\lambda$:

$$
\frac{F^{\rm ex}}{V} = \int_0^1\frac{2U^{\rm ex}(\lambda)}{\lambda V}\,d\lambda = -\frac{k_BT\,\kappa^3}{12\pi}
$$

**Differentiate for the pressure.** Since $\kappa^3 \propto V^{-3/2}$ at fixed numbers, $F^{\rm ex} \propto V^{-1/2}$ and $p^{\rm ex} = F^{\rm ex}/2V$:

$$
\frac{\Pi}{k_BT} = \sum_in_i - \frac{\kappa^3}{24\pi}
$$

**Read the powers of the density.** The correction is proportional to $n^{3/2}$. It lies between the ideal term $n$ and the term $B_2n^2$ of a virial series. No expansion in integer powers of the density can produce it: this is why every virial coefficient diverged.

**Check the activity coefficient.** $\mu_i^{\rm ex} = \partial F^{\rm ex}/\partial N_i$ with $\partial\kappa^3/\partial n_i = \tfrac32\kappa\cdot4\pi\ell_Bz_i^2$ gives $-\tfrac12z_i^2\ell_B\kappa\,k_BT$, the limiting law.
:::

:::{tip} **Going further: Debye-Hückel as a Gaussian partition function**
:class: dropdown

The theory can be derived without a central ion, from the fluctuations of the charge density. This route shows what kind of approximation it is.

**Describe a configuration by its charge density waves**, $\rho_{\mathbf k} = \sum_jz_j\,e^{-i\mathbf{k}\cdot\mathbf{r}_j}$, in units of $e$.

**Without interactions the ions are an ideal gas.** Each $\rho_{\mathbf k}$ is a sum of many independent terms and is Gaussian, with the variance $V\sum_in_iz_i^2$. In the language of [Appendix A6](../appendix_a/a6_large_deviations.md) the rate function of a charge fluctuation is quadratic:

$$
P_0(\rho_{\mathbf k}) \propto \exp\Big[-\frac{|\rho_{\mathbf k}|^2}{2V\sum_in_iz_i^2}\Big]
$$

**The Coulomb energy is quadratic too.** The Fourier transform of $\ell_B/r$ is $4\pi\ell_B/k^2$:

$$
\frac{U}{k_BT} = \frac{1}{2V}\sum_{\mathbf k}\frac{4\pi\ell_B}{k^2}\,|\rho_{\mathbf k}|^2 - \text{(self-energy)}
$$

**Multiply the two weights.** Each wave is still Gaussian, with a smaller variance:

$$
\frac{\langle|\rho_{\mathbf k}|^2\rangle}{V\sum_in_iz_i^2} = \frac{k^2}{k^2 + \kappa^2}
$$

This is the structure factor of the charge. It vanishes as $k \to 0$: at long wavelengths the solution does not tolerate any charge fluctuation. That is screening, stated for the whole solution.

**Do the Gaussian integrals** ([Appendix A1](../appendix_a/a1_gaussian.md)). Each wave contributes the square root of a ratio of variances to the partition function:

$$
\frac{F^{\rm ex}}{k_BT} = \frac12\sum_{\mathbf k}\Big[\ln\Big(1 + \frac{\kappa^2}{k^2}\Big) - \frac{\kappa^2}{k^2}\Big] = -\frac{V\kappa^3}{12\pi}
$$

The second term in the bracket removes the energy of each ion with itself. The sum over waves is $V\int d^3k/(2\pi)^3$.

The result is the free energy of the previous dropdown. Debye-Hückel theory is the Gaussian approximation to the partition function of the ions: mean field plus quadratic fluctuations. It is exact in the limit of low concentration and fails when the charge fluctuations stop being Gaussian, which is the subject of the next section.
:::

```{code-cell} python
:tags: [hide-input]
# fig: el_activity
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
for key, s in measured.items():
    I_data = ionic_strength(molality, s["zp"], s["zm"])
    I_line = np.linspace(1e-6, I_data.max(), 400)
    for axis, x_max in ((ax, 0.36), (bx, 1.75)):
        axis.plot(np.sqrt(I_data), np.log10(s["gamma"]), "o", color=s["color"], ms=6, label=names[key])
        axis.plot(np.sqrt(I_line), ln_gamma(I_line, s["zp"], s["zm"]) / np.log(10), color=CARDINAL, lw=1.5)
    bx.plot(np.sqrt(I_line), ln_gamma(I_line, s["zp"], s["zm"], d=D_ION) / np.log(10), color=s["color"], lw=1.5, ls="--")
ax.axhline(0, color=GRAY, lw=1)
bx.axhline(0, color=GRAY, lw=1)
ax.legend(loc="lower center", bbox_to_anchor=(1.15, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.3)
ax.text(0.255, -0.075, "1:1", color=CARDINAL)
ax.text(0.255, -0.215, "2:1", color=CARDINAL)
ax.text(0.125, -0.47, "2:2", color=CARDINAL)
bx.text(0.85, -1.52, "limiting\nlaw", color=CARDINAL, fontsize=11)
bx.text(1.2, -0.74, "dashed: extended law", color="black", fontsize=11)
ax.set(xlabel=r"$\sqrt{I}$  (mol/L)$^{1/2}$", ylabel=r"$\log_{10}\gamma_\pm$", xlim=(0, 0.36), ylim=(-0.62, 0.03))
bx.set(xlabel=r"$\sqrt{I}$  (mol/L)$^{1/2}$", ylabel=r"$\log_{10}\gamma_\pm$", xlim=(0, 2.05), ylim=(-1.6, 0.05))
plt.show()

print("gamma at 0.010 mol/L   measured   limiting law   extended law")
for key, s in measured.items():
    I = ionic_strength(0.01, s["zp"], s["zm"])
    g_lim, g_ext = np.exp(ln_gamma(I, s["zp"], s["zm"])), np.exp(ln_gamma(I, s["zp"], s["zm"], d=D_ION))
    print(f"   {key:6s}              {s['gamma'][3]:5.3f}       {g_lim:5.3f}          {g_ext:5.3f}")
```

Fig. Measured mean activity coefficients of three salts in water at 25 °C (points) against the square root of the ionic strength. Red lines: the limiting law, with slopes $-0.509\,|z_+z_-|$ and no adjustable parameter. Dashed lines: the extended law with ions of diameter 0.4 nm. Left: dilute solutions. Right: up to 1 mol/kg of salt.

- **Three salts, three slopes, in the ratio 1 : 2 : 4.** The limiting law predicts them from the charges alone.
- **The limiting law is a tangent.** It is good to a few percent up to $I \approx 0.01$ mol/L for NaCl. The size of the ions then bends the data upward, as the extended law does.
- **ZnSO$_4$ starts below its limiting law.** Its ions attract each other more strongly than a diffuse cloud allows: they form pairs. Above 0.5 mol/L every salt goes its own way, and CaCl$_2$ turns upward.

:::{note} **Example: salting in**

Silver chloride has the solubility product $K_{sp} = 1.8\times10^{-10}$ at 25 °C. Find its solubility in pure water and in 0.10 M KNO$_3$, which shares no ion with it.

**Solution.** The equilibrium condition holds for activities, $K_{sp} = \gamma_\pm^2\,[\mathrm{Ag^+}][\mathrm{Cl^-}]$, so the solubility is $s = \sqrt{K_{sp}}/\gamma_\pm$. In pure water the ionic strength is $10^{-5}$ mol/L and $\gamma_\pm = 1$:

$$
s_0 = \sqrt{1.8\times10^{-10}} = 1.34\times10^{-5}\ \mathrm{mol/L}
$$

In 0.10 M KNO$_3$ the extended law with $\kappa d = 0.4/0.96 = 0.42$ gives

$$
\log_{10}\gamma_\pm = -\frac{0.509\sqrt{0.10}}{1.42} = -0.114, \qquad \gamma_\pm = 0.77
$$

$$
s = \frac{1.34\times10^{-5}}{0.77} = 1.74\times10^{-5}\ \mathrm{mol/L}
$$

An inert salt makes silver chloride 30% more soluble. The cloud of K$^+$ and NO$_3^-$ lowers the free energy of the dissolved ions and leaves the crystal as it was.
:::

### Where the theory ends

Two steps of the derivation set its limits. The linearization needs the energy of an ion in the mean potential to stay below $k_BT$, even at contact. And a cloud is a meaningful object only when it is wider than the ions that make it. In symbols:

$$
\frac{|z_+z_-|\,\ell_B}{d} \lesssim 2, \qquad \kappa d \lesssim 1
$$

```{code-cell} python
:tags: [hide-input]
# fig: el_limits
sweep = {1: (0.001, 0.01, 0.03, 0.1, 0.3, 1.0), 2: (0.001, 0.003, 0.01, 0.03, 0.1)}
runs = {z: [simulate(c, z) for c in cs] for z, cs in sweep.items()}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
for z, col in ((1, TEAL), (2, PURPLE)):
    I_sim = np.array([s["c"] * z * z for s in runs[z]])
    I_line = np.linspace(1e-6, I_sim.max(), 300)
    ax.plot(np.sqrt(I_line), z * z * LB * kappa(I_line) / (2 * (1 + kappa(I_line) * D_ION)), color=CARDINAL, lw=1.6)
    ax.plot(np.sqrt(I_sim), [-s["u"] for s in runs[z]], "o", color=col, ms=7)
ax.text(0.72, 0.32, "1:1", color=TEAL)
ax.text(0.2, 1.75, "2:2", color=PURPLE)
ax.text(0.47, 1.05, "Debye-Hückel", color=CARDINAL)
ax.set(xlabel=r"$\sqrt{I}$  (mol/L)$^{1/2}$", ylabel=r"$-U^{\rm ex}/Nk_BT$", xlim=(0, 1.05), ylim=(0, 2.4))

pairs = runs[2][2]                                       # the 2:2 salt at 0.01 mol/L
out = (pairs["r"] > D_ION) & (pairs["g_unlike"] > 0)
rr = np.linspace(D_ION, 4, 300)
w = w_dh(rr, 4, pairs["kappa"])
bx.axhline(1, color=GRAY, lw=1)
bx.plot(pairs["r"][out], pairs["g_unlike"][out], "o", color=PURPLE, ms=3.5)
bx.plot(rr, 1 + w, color=CARDINAL, lw=1.8)
bx.text(1.0, 22, "simulation", color=PURPLE)
bx.text(1.2, 3.6, "linear cloud, $1 - w/k_BT$", color=CARDINAL)
bx.set(xlabel="distance $r$ (nm)", ylabel="$g_{+-}(r)$", yscale="log", xlim=(0, 4), ylim=(0.6, 400))
plt.show()

inner = (pairs["r"] > D_ION) & (pairs["r"] < 0.6)
dr = pairs["r"][1] - pairs["r"][0]
n_near = NA * pairs["c"] * np.sum(pairs["g_unlike"][inner] * 4 * np.pi * pairs["r"][inner]**2) * dr
print(f"2:2 salt at 0.01 mol/L: g at contact {pairs['g_unlike'][out][0]:.0f}, linear theory {1 + w[0]:.1f}")
n_random = NA * pairs["c"] * 4 * np.pi / 3 * (0.6**3 - D_ION**3)
print(f"anions within 0.6 nm of a cation: {n_near:.2f}, uncorrelated ions: {n_random:.4f}")
```

Fig. Left: the electrostatic energy per ion from Monte Carlo simulations of a 1:1 salt (teal) and a 2:2 salt (purple) in water, against the extended Debye-Hückel result (red). Right: the distribution of anions around a cation in the 2:2 salt at 0.01 mol/L, on a logarithmic scale, against the linear cloud of the theory.

- **For the 1:1 salt the theory holds to about 10% up to 1 mol/L**, well past the point where $\kappa d = 1$. The errors of the mean-field closure and of the linearization partly cancel.
- **For the 2:2 salt the theory misses a quarter to a half of the energy, at every concentration.** Here $|z_+z_-|\ell_B/d = 7$: two ions in contact are bound by 7 $k_BT$.
- **The counter-charge is not a cloud.** At contact the simulation finds 150 times the mean density of anions, where the linear cloud allows 7. A quarter of the cations have an anion touching them. The solution contains **ion pairs**.

Three ways out of the weak-coupling regime matter in chemistry and biology:

- **Ion pairing.** Bjerrum's remedy of 1926: count ions closer than $|z_+z_-|\ell_B/2$ as a neutral pair in chemical equilibrium with the free ions, and apply Debye-Hückel to the free ions only. For 1:1 salts in water that distance is shorter than an ion, and there are no pairs. In solvents of low dielectric constant, such as battery electrolytes, pairs are the rule.
- **Concentrated solutions.** Above about 1 mol/L the ions are a dense liquid in the sense of Lecture 5.2. The charge density oscillates around each ion, as in a molten salt, and the chemical identity of the ions matters: Na$^+$ and K$^+$ differ.
- **Highly charged objects.** DNA carries one charge per 0.17 nm of length, four times closer than the Bjerrum length. Counter-ions condense on it until the remaining charges are $\ell_B$ apart. Membranes and protein surfaces need the full Poisson-Boltzmann equation.

### Screening at work

Macromolecules and surfaces carry many charges, and salt decides how far those charges reach. For two spheres of radius $R$ and charge $Ze$, the linear theory gives the same screened form as for ions, with the radius in place of the ion size.

:::{important} **Screened repulsion of two charged spheres**

$$
\frac{w(r)}{k_BT} = Z^2\,\ell_B\Big(\frac{e^{\kappa R}}{1 + \kappa R}\Big)^2\frac{e^{-\kappa r}}{r}, \qquad \frac{w(2R)}{k_BT} = \frac{Z^2\,\ell_B}{2R\,(1 + \kappa R)^2}
$$

- $r$: the distance between the centers. $2R$: contact.
- This is the electrostatic half of the DLVO theory of colloids. The other half is the van der Waals attraction.
- Salt lowers the barrier that keeps like-charged particles apart.
:::

- **Protein crystallization.** Added salt lowers the osmotic second virial coefficient of Lecture 5.1 into the window where crystals grow.
- **Condensates.** Complex coacervates of [Appendix B3](../appendix_b/03_condensates.md) are held together by opposite charges and dissolve when salt screens them.
- **Nucleic acids.** The two strands of DNA repel each other. The melting temperature of a duplex rises with the logarithm of the salt concentration.
- **Reaction rates.** Ions of like charge react faster in salt and ions of opposite charge slower, the kinetic salt effect of Problem 3.
- **Electrodes and membranes.** A charged surface in salt water is covered by a cloud one Debye length thick, the electric double layer of Problem 4.

:::{note} **Example: salt lets proteins touch**

Lysozyme is roughly a sphere of radius 1.6 nm and carries the charge $+8e$ at pH 7. Find the electrostatic energy of two molecules in contact in 10 mM and in 150 mM NaCl.

**Solution.** $Z^2\ell_B = 64\times0.71$ nm $= 45.7$ nm. At 10 mM, $1/\kappa = 3.04$ nm and $\kappa R = 0.53$. At 150 mM, $1/\kappa = 0.79$ nm and $\kappa R = 2.04$:

$$
\frac{w(2R)}{k_BT} = \frac{45.7}{3.2\times(1.53)^2} = 6.1 \quad\text{at 10 mM}
$$

$$
\frac{w(2R)}{k_BT} = \frac{45.7}{3.2\times(3.04)^2} = 1.5 \quad\text{at 150 mM}
$$

At low salt a contact is five hundred times less likely than for neutral spheres, $e^{-6.1} = 0.002$, and the solution is stable. At physiological salt the repulsion is comparable to $k_BT$, and short-ranged attractions can bring the molecules together.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Bjerrum length
  - $\ell_B = e^2/4\pi\varepsilon_0\varepsilon_rk_BT$
  - where Coulomb energy equals $k_BT$: 0.71 nm in water
* - mean-field closure
  - $w_{0i}(r) = z_ie\,\psi(r)$
  - ions respond to the average potential
* - Debye length
  - $\kappa^2 = 8\pi\ell_BN_AI$
  - thickness of the cloud, $0.30\ \mathrm{nm}/\sqrt{I}$ in water
* - screening
  - $w_{ij}/k_BT = z_iz_j\ell_B\,e^{-\kappa r}/r$
  - the cloud cancels the charge beyond $1/\kappa$
* - limiting law
  - $\ln\gamma_\pm = -|z_+z_-|\,\ell_B\kappa/2$
  - non-ideality grows as $\sqrt{I}$, for all salts alike
* - free energy
  - $F^{\rm ex}/V = -k_BT\,\kappa^3/12\pi$
  - order $n^{3/2}$: no virial series
* - limits
  - $|z_+z_-|\ell_B/d \lesssim 2$, $\;\kappa d \lesssim 1$
  - beyond: ion pairs, dense ionic liquids
:::

Further reading: K. Dill and S. Bromberg, *Molecular Driving Forces*, chapters 20 to 23; D. McQuarrie, *Statistical Mechanics*, chapter 15; D. Andelman, "Electrostatic properties of membranes: the Poisson-Boltzmann theory", in *Handbook of Biological Physics*, volume 1. The original paper is P. Debye and E. Hückel, Phys. Z. 24, 185 (1923). The activity coefficients are from R. Robinson and R. Stokes, *Electrolyte Solutions*.

The first three lectures of this module had a formula or a short Monte Carlo program for every question. Lecture 5.4 asks how molecules move, and builds the tool that follows them in time: molecular dynamics.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A buffer

Phosphate-buffered saline contains 137 mM NaCl, 2.7 mM KCl, 10 mM Na$_2$HPO$_4$ and 1.8 mM KH$_2$PO$_4$. (a) Find its ionic strength. (b) Find the Debye length at 25 °C. (c) By how much does the Debye length change when 5 mM MgCl$_2$ is added?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each 1:1 salt contributes its concentration: $137 + 2.7 + 1.8 = 141.5$ mM. Na$_2$HPO$_4$ gives 20 mM Na$^+$ and 10 mM HPO$_4^{2-}$:

$$
\tfrac12\big[20\times1^2 + 10\times2^2\big]\ \mathrm{mM} = 30\ \mathrm{mM}
$$

In total $I = 171.5$ mM $= 0.17$ mol/L. The 10 mM of phosphate salt counts three times its concentration, because the charge enters squared.

(b) $1/\kappa = 0.304\ \mathrm{nm}/\sqrt{0.1715} = 0.73$ nm.

(c) MgCl$_2$ is a 2:1 salt with $I = 3c = 15$ mM. The ionic strength becomes 186.5 mM and the Debye length $0.304/\sqrt{0.1865} = 0.70$ nm. The change is 4%: at this ionic strength a few millimolar of a divalent salt hardly alter the screening. What magnesium does to nucleic acids is binding, which is outside this theory.
:::

#### Problem 2: The cloud as a spherical shell

For point ions the potential around an ion of charge $ze$ is $\psi(r) = (ze/4\pi\varepsilon_0\varepsilon_r)\,e^{-\kappa r}/r$. (a) Split $\psi$ into the potential of the bare ion and the potential of the cloud, and find the latter at $r = 0$. (b) Show that the cloud acts on the ion like the charge $-ze$ spread over a sphere of radius $1/\kappa$. (c) Find the energy of the ion in its cloud, in units of $k_BT$, for a monovalent ion in 0.01 M and in 0.1 M NaCl.

:::{admonition} **Solution**
:class: dropdown solution

(a) Subtract the bare potential:

$$
\psi_{\rm cloud}(r) = \frac{ze}{4\pi\varepsilon_0\varepsilon_r}\,\frac{e^{-\kappa r} - 1}{r} \;\to\; -\frac{ze\,\kappa}{4\pi\varepsilon_0\varepsilon_r} \quad\text{as } r \to 0
$$

since $e^{-\kappa r} - 1 \approx -\kappa r$.

(b) A sphere of radius $R$ with the charge $Q$ on its surface has the potential $Q/4\pi\varepsilon_0\varepsilon_rR$ everywhere inside. With $Q = -ze$ and $R = 1/\kappa$ this is the result of (a). The cloud is spread over all distances, with the weight $\kappa^2r\,e^{-\kappa r}$, and the average of $1/r$ with this weight is $\kappa$.

(c) The energy is half the charge times the potential of the cloud, the half because the cloud is induced by the ion:

$$
\frac{u}{k_BT} = \frac{ze\,\psi_{\rm cloud}}{2k_BT} = -\frac{z^2\ell_B\kappa}{2}
$$

At 0.01 M, $1/\kappa = 3.04$ nm and $u = -0.71/(2\times3.04)\,k_BT = -0.12\,k_BT$. At 0.1 M, $1/\kappa = 0.96$ nm and $u = -0.37\,k_BT$. In the limiting law this number is also $\ln\gamma$.
:::

#### Problem 3: The kinetic salt effect

Two ions A and B of charges $z_A$ and $z_B$ react through a transition state of charge $z_A + z_B$. Transition state theory gives the rate constant $k = k_0\,\gamma_A\gamma_B/\gamma_\ddagger$, with $k_0$ the value at zero ionic strength. (a) Use the limiting law to show that $\log_{10}(k/k_0) = 1.02\,z_Az_B\sqrt{I}$ in water at 25 °C. (b) Evaluate $k/k_0$ at $I = 0.01$ mol/L for the reaction of S$_2$O$_8^{2-}$ with I$^-$ and for the reaction of [Co(NH$_3$)$_5$Br]$^{2+}$ with OH$^-$. (c) Explain the sign of the effect in words.

:::{admonition} **Solution**
:class: dropdown solution

(a) With $\log_{10}\gamma_i = -0.509\,z_i^2\sqrt{I}$,

$$
\log_{10}\frac{k}{k_0} = -0.509\sqrt{I}\,\big[z_A^2 + z_B^2 - (z_A + z_B)^2\big] = 1.02\,z_Az_B\sqrt{I}
$$

(b) For S$_2$O$_8^{2-}$ and I$^-$, $z_Az_B = +2$: $\log_{10}(k/k_0) = 1.02\times2\times0.1 = 0.204$ and $k/k_0 = 1.6$. For the cobalt complex and OH$^-$, $z_Az_B = -2$: $k/k_0 = 10^{-0.204} = 0.63$.

(c) The free energy of an ion in its cloud is proportional to the square of its charge. Two ions of like sign merge into a transition state of higher charge, which the cloud stabilizes more than the two reactants together: salt lowers the barrier. Two ions of opposite sign merge into a transition state of lower charge, which loses stabilization: salt raises the barrier. A plot of $\log k$ against $\sqrt{I}$ is a straight line whose slope gives the product of the charges, a classic way to identify the species that react.
:::

#### Problem 4: The electric double layer

A flat surface with the charge density $\sigma$ is in contact with a salt solution that fills the half space $x > 0$. (a) Solve the linearized equation $\psi'' = \kappa^2\psi$ and find the surface potential $\psi_0$ in terms of $\sigma$. (b) Find the capacitance per area of the double layer in 0.1 M NaCl. (c) A lipid membrane carries one negative charge per 3.5 nm$^2$. Find $\psi_0$ in 0.1 M NaCl. Is the linearization justified?

:::{admonition} **Solution**
:class: dropdown solution

(a) The solution that vanishes far from the surface is $\psi(x) = \psi_0\,e^{-\kappa x}$. The cloud must carry the charge $-\sigma$ per area. Equivalently, by Gauss's law the field at the surface is $\sigma/\varepsilon_0\varepsilon_r$:

$$
-\psi'(0) = \kappa\psi_0 = \frac{\sigma}{\varepsilon_0\varepsilon_r} \quad\Longrightarrow\quad \psi_0 = \frac{\sigma}{\varepsilon_0\varepsilon_r\kappa}
$$

(b) The double layer is a plate capacitor with the plates one Debye length apart: $C = \sigma/\psi_0 = \varepsilon_0\varepsilon_r\kappa$. With $\varepsilon_0\varepsilon_r = 6.94\times10^{-10}$ F/m and $\kappa = 1/(0.96\ \mathrm{nm})$,

$$
C = \frac{6.94\times10^{-10}\ \mathrm{F/m}}{0.96\times10^{-9}\ \mathrm{m}} = 0.72\ \mathrm{F/m^2} = 72\ \mu\mathrm{F/cm^2}
$$

Measured values at electrodes are a few times smaller, because the ions cannot approach closer than their radius.

(c) $\sigma = -1.602\times10^{-19}\ \mathrm{C}/3.5\times10^{-18}\ \mathrm{m^2} = -0.046$ C/m$^2$, and

$$
\psi_0 = -\frac{0.046}{0.72}\ \mathrm{V} = -64\ \mathrm{mV}
$$

The thermal voltage is $k_BT/e = 25.7$ mV, so $e\psi_0/k_BT = -2.5$. The linearization is not justified near the surface. The full Poisson-Boltzmann equation gives $\psi_0 = -(2k_BT/e)\sinh^{-1}(e\sigma/2\varepsilon_0\varepsilon_r\kappa k_BT) = -53$ mV: the counter-ions crowd the surface more than the linear theory allows and screen it better.
:::

#### Problem 5: Freezing point of a salt solution

(a) Use the osmotic pressure of the Debye-Hückel theory, $\Pi/k_BT = n - \kappa^3/24\pi$ with $n$ the total density of ions, to show that the osmotic coefficient of a 1:1 salt is $\phi = \Pi/nk_BT = 1 - \kappa\ell_B/6$. (b) Show that $1 - \phi = \tfrac13|\ln\gamma_\pm|$. (c) Water freezes 1.86 K lower per mol/kg of ideal solute particles. Find the freezing point of 0.010 mol/kg NaCl.

:::{admonition} **Solution**
:class: dropdown solution

(a) For a 1:1 salt $\kappa^2 = 4\pi\ell_Bn$, so $n = \kappa^2/4\pi\ell_B$ and

$$
\phi = 1 - \frac{\kappa^3}{24\pi n} = 1 - \frac{\kappa^3\cdot4\pi\ell_B}{24\pi\kappa^2} = 1 - \frac{\kappa\ell_B}{6}
$$

(b) The limiting law is $|\ln\gamma_\pm| = \kappa\ell_B/2$, three times $\kappa\ell_B/6$. Both come from the same free energy, $F^{\rm ex} \propto n^{3/2}$: the chemical potential takes one derivative with respect to $n$, and the pressure is $n\mu - F/V$.

(c) At 0.010 mol/L, $1/\kappa = 3.04$ nm and $\kappa\ell_B = 0.71/3.04 = 0.235$, so $\phi = 0.961$. The solution holds 0.020 mol/kg of ions:

$$
\Delta T = 1.86\ \mathrm{K\,kg/mol}\times0.020\ \mathrm{mol/kg}\times0.961 = 0.0357\ \mathrm{K}
$$

against 0.0372 K for ideal behavior. The measured depression is 0.0360 K. Freezing points were the first precise test of the theory.
:::

#### Problem 6: An electrolyte for a battery

A lithium salt is dissolved at 1 mol/L in a carbonate solvent with $\varepsilon_r = 20$ at 25 °C. Take 0.5 nm for the diameter of the ions. (a) Find the Bjerrum length and the energy of a cation and an anion in contact. (b) Find the formal Debye length and compare it with the size of an ion and with the mean distance between ions. (c) Which assumptions of the Debye-Hückel theory hold here? What do you expect for the conductivity, compared with fully dissociated ions?

#### Problem 7: Salt and the second virial coefficient of a protein

Model lysozyme as a hard sphere of radius 1.6 nm with the charge $+8e$ and the screened repulsion of the last section. (a) Compute the osmotic second virial coefficient numerically, $B_2 = -2\pi\int(e^{-w/k_BT} - 1)r^2dr$, for NaCl concentrations from 10 mM to 1 M, and plot it in units of the hard-sphere value. (b) At which salt concentration is $B_2$ within 10% of the hard-sphere value? (c) Measured values become negative above about 0.3 M. What is missing in the model?

#### Problem 8: Project: a 2:1 electrolyte

Use the simulation code of this page.

1. Extend `simulate` to a 2:1 salt such as CaCl$_2$, with twice as many anions as cations, and collect three radial distribution functions: cation and anion, two anions, two cations.
2. Run it at 0.01, 0.03, 0.1 and 0.3 mol/L and compare each $g(r)$ with $e^{-w/k_BT}$ of Debye and Hückel. Which pair fails first, and why?
3. Compute the charge within the distance $r$ of a cation, $2 + \int_0^r\rho(r')\,4\pi r'^2dr'$ in units of $e$, and check that it goes to zero. At which distance has it fallen to $2/e$? Compare with the Debye length.
4. Compare the energy per ion with the extended Debye-Hückel result.
5. The simulation uses the nearest periodic copy of each ion. Repeat one state point with twice as many ions and report what changes. Read about Ewald summation and explain what it corrects.
