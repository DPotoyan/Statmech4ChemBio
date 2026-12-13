---
kernelspec:
  name: python3
  display_name: Python 3
---

# Open Systems

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/npt.html)

:::{admonition} **What you will learn**

- How the grand canonical ($\mu VT$) ensemble describes open systems that exchange energy and particles with a reservoir
- The grand partition function $\Xi$ and its connection to the grand potential $\Psi = -PV$
- Physical meaning of chemical potential $\mu$ as the driver of particle flow
- Langmuir adsorption: a minimal model of surface binding using the grand canonical framework
- How equilibrium constants for chemical reactions emerge from partition functions
- The NPT ensemble for constant temperature and pressure, and the Gibbs free energy
- Fluctuation-response relations: particle number fluctuations ($\mu VT$) and volume fluctuations (NPT)

:::

## Grand Canonical Ensemble

- Consider a small system $S$ in thermal and particle exchange with a **large reservoir** $R$.
- The **total system** $S + R$ is isolated: total energy $E_{\text{tot}} = E + E_R$, total particle number $N_{\text{tot}} = N + N_R$.
- The total volume is constant, and the reservoir is much larger: $E \ll E_R$, $N \ll N_R$.

```{code-cell} python
:tags: [hide-input]
# fig: npt_reservoir
import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4.2))
ax.set_xlim(-0.3, 6.3); ax.set_ylim(-0.3, 4.3); ax.axis('off')

ax.add_patch(plt.Rectangle((0, 0), 6, 4, edgecolor='black', facecolor='lightblue', linewidth=2))        # reservoir
ax.add_patch(plt.Rectangle((2, 1.2), 2, 1.6, edgecolor='black', facecolor='lightcoral', linewidth=2))  # system
ax.text(0.3, 3.5, r'Reservoir $\Omega_R(E_{tot} - E,\ N_{tot} - N)$', fontsize=12, fontweight='bold')
ax.text(2.15, 1.9, r'System $\Omega(E, N)$', fontsize=12, fontweight='bold')

for y, label in [(2.4, r'$E$'), (1.6, r'$N$')]:      # exchange of energy and of particles
    ax.annotate('', xy=(5.2, y), xytext=(4.0, y), arrowprops=dict(arrowstyle='<->', lw=1.8))
    ax.text(5.3, y - 0.08, label, fontsize=13, fontweight='bold')

ax.set_title(r'Grand canonical ensemble: exchange of $E$ and $N$ with a reservoir', fontsize=12)
plt.tight_layout()
plt.show()
```

### Grand canonical probability

- The **probability** that the system has energy $E$ and particle number $N$ is proportional to the number of microstates of the reservoir with $E_R = E_{\text{tot}} - E$, $N_R = N_{\text{tot}} - N$:

$$
P(E, N) \propto \Omega_R(E_{\text{tot}} - E, N_{\text{tot}} - N)
$$

- With the entropy of the reservoir $S_R = k_B \ln \Omega_R$, expand to first order in the small quantities $E$ and $N$:

$$
\ln \Omega_R(E_{\text{tot}} - E, N_{\text{tot}} - N) \approx \ln \Omega_R(E_{\text{tot}}, N_{\text{tot}})
- \left( \frac{\partial S_R}{\partial E_R} \right)_{N_R} \frac{E}{k_B}
- \left( \frac{\partial S_R}{\partial N_R} \right)_{E_R} \frac{N}{k_B}
$$

- Use the thermodynamic definitions:

$$
\frac{1}{T} = \left( \frac{\partial S_R}{\partial E_R} \right)_{N_R}, \quad
\frac{\mu}{T} = -\left( \frac{\partial S_R}{\partial N_R} \right)_{E_R}
$$

$$
\ln \Omega_R = \text{const} - \frac{E}{k_B T} + \frac{\mu N}{k_B T}
\qquad \Longrightarrow \qquad
P(E, N) \propto e^{-\beta (E - \mu N)}
$$

### Grand canonical distribution and partition function

The normalization is the **grand canonical partition function**:

$$
\Xi = \sum_N \sum_{\text{states at } N} e^{-\beta (E - \mu N)} = \sum_N z^N Z_N
$$

- $z = e^{\beta \mu}$ is called the **fugacity**, a dimensionless measure of how favorable it is to add a particle to the system.
- $Z_N = \sum_{\text{states at fixed } N} e^{-\beta E}$ is the canonical partition function at fixed $N$.

:::{important} **Grand canonical distribution**

$$p(E_i, N) = \frac{e^{-\beta(E_i -\mu N)}}{\Xi}$$

$$\Xi(\mu, \beta, V) = \sum_N \sum_i e^{-\beta (E_i-\mu N)} $$

:::

- This is the probability of a **microstate**. The probability of a **macrostate** with energy $E$ and particle number $N$ carries the multiplicity:

$$
P_{\text{macro}}(E, N) = \frac{\Omega(E, N)\, e^{-\beta (E - \mu N)}}{\Xi}
$$

## Connections with $NVE$ and $NVT$

Each ensemble arises from a different choice of what the system exchanges with its surroundings. The table below summarizes how the three ensembles we have encountered so far are related:

| Property | $NVE$ (Microcanonical) | $NVT$ (Canonical) | $\mu VT$ (Grand Canonical) |
|---|---|---|---|
| **Fixed variables** | $N, V, E$ | $N, V, T$ | $\mu, V, T$ |
| **Fluctuating quantities** | — | $E$ | $E, N$ |
| **Exchange with reservoir** | Nothing (isolated) | Energy | Energy + Particles |
| **Partition function** | $\Omega(E)$ | $Z = \sum e^{-\beta E}$ | $\Xi = \sum e^{-\beta(E - \mu N)}$ |
| **Thermodynamic potential** | $S = k_B \ln \Omega$ | $F = -k_BT \ln Z$ | $\Psi = -k_BT \ln \Xi = -PV$ |
| **Fluctuation-response** | — | $\sigma_E^2 = k_BT^2 C_V$ | $\sigma_N^2 = \frac{N^2 k_BT \kappa_T}{V}$ |

- Each successive ensemble is obtained by "opening up" one more variable: $NVE \xrightarrow{\text{allow } E \text{ to fluctuate}} NVT \xrightarrow{\text{allow } N \text{ to fluctuate}} \mu VT$.
- The corresponding partition function is a **Laplace transform** of the previous one, and the thermodynamic potential is related by a **Legendre transform**.

## The Grand Potential

### Statistical dominance of average energy and particle number

- Recall that the **canonical ensemble** emerges by weighting microcanonical contributions at different energies with an exponential factor $e^{-\beta E}$.
- Similarly, the **grand canonical ensemble** arises by further summing over all particle numbers $N$, each weighted by the fugacity factor $e^{\beta \mu N}$:

$$
\Xi(T, V, \mu) = \sum_{N=0}^{\infty} \left[ \sum_i e^{-\beta E_i} \right] e^{\beta \mu N} = \sum_{N=0}^{\infty} Z(N, V, T) \, e^{\beta \mu N}
$$

- In the thermodynamic limit, the sum is dominated by the most probable energy and particle number, giving:

$$
\Xi \approx e^{-\beta (F - \mu \bar{N})} = e^{-\beta (\bar{E} - T S - \mu \bar{N})} = e^{-\beta \Psi(T, V, \mu)}
$$

- We identify a new thermodynamic potential for the grand canonical ensemble that plays the same role as the free energy in the canonical ensemble:

:::{important} **Grand potential**

$$
\Psi(T, V, \mu) = -k_B T \ln \Xi = E - T S - \mu N
$$

:::

### Thermodynamics and Legendre transform

- In thermodynamics the grand potential $\Psi$ is derived from the internal energy $E(S, V, N)$ via a Legendre transform that replaces the natural variables $S \to T$ and $N \to \mu$:

$$
E(S, V, N) \rightarrow E - \left( \frac{\partial E}{\partial S} \right) S - \left( \frac{\partial E}{\partial N} \right) N = E - T S - \mu N
$$

### Grand potential and pressure

- Using Euler's relation for extensive thermodynamic variables, $E = T S - P V + \mu N$, in the definition of $\Psi$ we find:

$$
\Psi = E - T S - \mu N = -P V
$$

- Hence the grand potential is directly related to the pressure and volume, and $\beta P V = \ln \Xi$.

## Fluctuations in Particle Numbers

:::{important} **Average and variance of the particle number**

$$
\langle N \rangle = \sum_i p_i N_i = \frac{\partial \log \Xi}{\partial (\beta \mu)}
$$

$$\sigma_N^2 = \langle N^2 \rangle - \langle N \rangle^2 = \frac{\partial^2 \log \Xi}{\partial (\beta \mu)^2} = \frac{\partial \langle N \rangle}{\partial (\beta \mu)}
$$

:::

- We once again find that the relative fluctuation of an extensive quantity scales as $N^{-1/2}$, a consequence of extensivity and the law of large numbers:

$$
\frac{\sigma_N}{\langle N \rangle} \sim O(N^{-1/2})
$$

- Using thermodynamics we can also link number fluctuations with the **isothermal compressibility** $\kappa_T = -\frac{1}{V} \frac{\partial V}{\partial p} \geq 0$:

$$
\sigma_N^2 = \frac{N^2 k_B T \kappa_T}{V} \sim O(N)
$$

- The relationship is analogous to the one we established in $NVT$ between energy fluctuations and heat capacity. It takes a bit more work manipulating variables to get there in this case:

:::{admonition} **Number fluctuations and isothermal compressibility**
:class: tip dropdown

- Let $N = \langle N \rangle$ (average particle number) and $n = \frac{N}{V}$ (number density). The isothermal compressibility is

$$
\kappa_T = -\frac{1}{V} \left( \frac{\partial V}{\partial p} \right)_{T,N}
$$

- We recast it in terms of quantities more natural in the grand canonical ensemble, $\mu$ and $N$. Start from the grand potential $\Psi(T, V, \mu) = -pV$ and take the total differential:

$$
d\Psi = -S\,dT - p\,dV - N\,d\mu
$$

$$
\left( \frac{\partial \Psi}{\partial \mu} \right)_{T,V} = -N
\quad \Rightarrow \quad
-V \left( \frac{\partial p}{\partial \mu} \right)_{T,V} = -N
\quad \Rightarrow \quad
\boxed{
n = \left( \frac{\partial p}{\partial \mu} \right)_T
}
$$

- This identity is valid generally in the grand canonical ensemble. It tells us that **if you increase the chemical potential, the pressure increases, and so does the particle density**.

- To connect with compressibility, which measures how the density responds to pressure, use the chain rule:

$$
\left( \frac{\partial n}{\partial \mu} \right)_T
= \left( \frac{\partial n}{\partial p} \right)_T \left( \frac{\partial p}{\partial \mu} \right)_T
= \left( \frac{\partial n}{\partial p} \right)_T \cdot n
$$

- Written with the density, the compressibility is

$$
\kappa_T = \frac{1}{n} \left( \frac{\partial n}{\partial p} \right)_T
\quad \Rightarrow \quad
\left( \frac{\partial n}{\partial \mu} \right)_T = n \cdot (n \kappa_T) = n^2 \kappa_T
$$

$$
\boxed{
\left( \frac{\partial \langle N \rangle}{\partial \mu} \right)_{T,V} = V n^2 \kappa_T = \frac{N^2 \kappa_T}{V}
}
$$

- Plugging into the fluctuation formula:

$$
\sigma_N^2 = k_B T \cdot \left( \frac{\partial \langle N \rangle}{\partial \mu} \right)
= \frac{N^2 k_B T \kappa_T}{V}
$$

:::

## Intuition for Chemical Potential

- In the canonical ensemble, **temperature** controls energy flow: energy flows from hot to cold until temperatures equalize. **Chemical potential** plays the exact same role for **particle flow**: particles flow from regions of high $\mu$ to regions of low $\mu$ until chemical potentials equalize across the system.

- For an ideal gas, $\mu = k_BT \ln(n\lambda^3)$, which reveals two competing effects:
  - $\mu$ **increases with density** $n$: a crowded system has high chemical potential and tends to "push" particles out
  - $\mu$ **decreases with temperature** $T$ (through $\lambda \propto T^{-1/2}$): thermal agitation makes adding a particle less costly in free energy

- In the classical regime ($n\lambda^3 \ll 1$), the chemical potential is always **negative**. This means adding a particle to a dilute gas at fixed $T$ and $V$ always lowers the free energy: the entropy gain from having more accessible states outweighs the (zero) interaction energy cost.

- The chemical potential becomes zero and eventually positive only in the **quantum regime** ($n\lambda^3 \gtrsim 1$), where quantum statistics (Fermi-Dirac or Bose-Einstein) become important.

```{code-cell} python
:tags: [hide-input]
# fig: npt_mu_ideal
n_lambda3 = np.linspace(0.001, 0.8, 500)  # classical regime n*lambda^3 << 1
mu_over_kT = np.log(n_lambda3)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(n_lambda3, mu_over_kT, lw=2, color='steelblue')
ax.axhline(0, color='gray', ls='--', lw=1)
ax.fill_between(n_lambda3, mu_over_kT, 0, where=(n_lambda3 < 0.3), alpha=0.15, color='steelblue')
ax.set_xlabel(r'$n\lambda^3$ (dimensionless density)', fontsize=12)
ax.set_ylabel(r'$\mu / k_BT$', fontsize=12)
ax.set_title('Chemical Potential of Classical Ideal Gas', fontsize=14, weight='bold')
ax.annotate('Classical regime\n' + r'($n\lambda^3 \ll 1$, $\mu < 0$)',
            xy=(0.1, np.log(0.1)), fontsize=11,
            xytext=(0.4, -4), arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
ax.annotate(r'$\mu \to 0$ as $n\lambda^3 \to 1$' + '\n(quantum degeneracy)',
            xy=(0.75, np.log(0.75)), fontsize=10,
            xytext=(0.5, -2.3), arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5))
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 0.8)
ax.set_ylim(-7, 0.5)
plt.tight_layout()
plt.show()
```

## Ideal Gas in the Grand Canonical Ensemble

- Consider an ideal gas of indistinguishable, non-interacting particles in a volume $V$, in thermal and chemical equilibrium with a reservoir at temperature $T$ and chemical potential $\mu$.

- The canonical partition function for $N$ particles, with the thermal de Broglie wavelength $\lambda$, is:

$$
Z(T, V, N) = \frac{1}{N!} \left( \frac{V}{\lambda^3} \right)^N, \qquad \lambda = \frac{h}{\sqrt{2 \pi m k_B T}}
$$

### Grand canonical partition function

- To account for fluctuations in particle number, sum over $N$ with the fugacity $z = e^{\beta\mu}$:

$$
\Xi(T, V, \mu) = \sum_{N=0}^\infty Z(T, V, N)\, e^{\beta \mu N}
= \sum_{N=0}^\infty \frac{1}{N!} \left( e^{\beta \mu} \frac{V}{\lambda^3} \right)^N
= \exp\left( z \frac{V}{\lambda^3} \right)
$$

- The average particle number is then obtained by taking the first derivative with respect to $\beta\mu$:

$$
\langle N \rangle = \frac{\partial \log \Xi}{\partial (\beta \mu)} = \frac{V}{\lambda^3} e^{\beta \mu} = z \frac{V}{\lambda^3}
$$

### Chemical potential in terms of pressure and density

- We can invert the relation for $\langle N \rangle$ to express the chemical potential:

$$
\mu = k_B T \log \left( \frac{N \lambda^3}{V} \right)
$$

- Noting that for an ideal gas $p = \frac{N k_B T}{V}$, this becomes:

:::{important} **Chemical Potential of Ideal Gas**

$$
\mu = k_B T \log \left( \frac{p \lambda^3}{k_B T} \right)
= \mu^0(T) + k_B T \log p
$$

- $\mu^0(T) = k_B T \log\left(\lambda^3 / k_B T\right)$ is the reference chemical potential at unit pressure.

:::

### Number fluctuations and compressibility

- In the grand canonical ensemble, number fluctuations are given by:

$$
\sigma_N^2 = \langle N^2 \rangle - \langle N \rangle^2
= \frac{\partial \langle N \rangle}{\partial (\beta \mu)} = \langle N \rangle
$$

- So the standard deviation is $\sigma_N = \sqrt{N}$, and **relative fluctuations** vanish as $N^{-1/2}$ in the thermodynamic limit.

- Relating number fluctuations to the isothermal compressibility $\kappa_T$:

$$
\sigma_N^2 = \frac{N^2 k_B T \kappa_T}{V}
\quad \Rightarrow \quad
\kappa_T = \frac{V}{N^2 k_B T} \cdot \sigma_N^2 = \frac{V}{N k_B T}
= \frac{1}{p}
$$

- This is the well-known result for the **ideal gas compressibility**, $\kappa_T = \frac{1}{p} \geq 0$, a positive quantity ensuring mechanical stability.

## Molecular Adsorption of Ideal Gas on Surfaces

:::{figure} ./figs/adsorption.png
:align: center
:width: 450px

Gas molecules adsorbing on the sites of a surface.
:::

### One site, one molecule model

We consider a simple model where each **adsorption site can hold at most one molecule**. The surface is in thermal and chemical equilibrium with a gas reservoir at temperature $T$ and chemical potential $\mu$.

- Each site has two possible states:

    - **Empty**: energy $E = 0$
    - **Occupied**: energy $E = \epsilon$

- Then the **grand partition function** for a single site is:

$$
\Xi = 1 + e^{-\beta(\epsilon - \mu)}
$$

- If there are $N$ **independent and identical adsorption sites**, their contributions multiply:

$$
\Xi_{\text{total}} = \Xi^N = \left(1 + e^{-\beta(\epsilon - \mu)}\right)^N
$$

### Average number of adsorbed molecules and energy

- The average occupation number per site, and the total number of adsorbed molecules, are:

$$
\langle n \rangle = \frac{1}{e^{-\beta(\mu - \epsilon)} + 1}, \qquad
\langle N_{\text{ads}} \rangle = N \langle n \rangle
= \frac{N}{e^{-\beta(\mu - \epsilon)} + 1}
$$

- The average energy per site is $\langle E \rangle = \epsilon \langle n \rangle$, and the **total energy** of the system is $\langle E_{\text{total}} \rangle = N \epsilon \langle n \rangle$.

### Connecting to pressure

- For an ideal gas in the reservoir, the chemical potential is related to pressure via

$$
\mu = k_B T \log \left( \frac{p}{p_0} \right)
$$

where $p_0$ is a reference pressure determined by the internal partition function of the gas.

- Substituting this into the expression for $\langle n \rangle$:

:::{important} **Langmuir adsorption isotherm**

$$
\langle n \rangle = \frac{p}{p_0 e^{\beta \epsilon} + p}, \qquad
\langle N_{\text{ads}} \rangle = N \cdot \frac{p}{p_0 e^{\beta \epsilon} + p}
$$

:::

- The isotherm describes how the fraction of occupied adsorption sites depends on gas pressure. It captures the saturation behavior as $p \to \infty$, where $\langle n \rangle \to 1$.

```{code-cell} python
:tags: [hide-input]
# fig: npt_langmuir
# Dimensionless units: energies in units of epsilon, pressures in units of p0
epsilon = 1.0
p0 = 1.0
p = np.linspace(0, 10, 500)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for kT in [0.2, 0.5, 1.0, 2.0, 5.0]:
    n_avg = p / (p0 * np.exp(epsilon / kT) + p)
    ax.plot(p, n_avg, lw=2, label=rf'$k_BT/\epsilon = {kT}$')

ax.set_xlabel(r'Pressure $p / p_0$', fontsize=12)
ax.set_ylabel(r'Average Occupancy $\langle n \rangle$', fontsize=12)
ax.set_title('Langmuir Adsorption Isotherm', fontsize=14, weight='bold')
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
ax.set_xlim(0, 10)
ax.axhline(1.0, color='gray', ls='--', lw=1, alpha=0.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

:::{admonition} **Exercise: Multi-site binding of molecular gas with internal states**
:class: note

Write down the partition function for these scenarios

1. Molecule A binds to one site and adopts 2 conformations.
2. Two molecules of B can bind one site. When one molecule is bound it has one conformation and when two are bound there are 5 conformations.
:::

## Chemical Equilibrium in Gas Mixtures

For each species $i$, the canonical partition function is:

$$
Z_i = \frac{z_i^{N_i}}{N_i!}
\quad \text{with} \quad
z_i = \frac{V}{\lambda_i^3} q_i^{\text{int}}(T)
$$

where:

- $\lambda_i = \frac{h}{\sqrt{2\pi m_i k_B T}}$ is the thermal wavelength,
- $q_i^{\text{int}}$ is the internal partition function (rotations, vibrations, etc.),
- $N_i$ is the number of molecules of species $i$. (In this section $z_i$ is the single-molecule partition function, not the fugacity.)

- For convenience let's use the Helmholtz free energy (the Gibbs free energy gives the same result):

$$
F = -k_B T \log Z = -k_B T \sum_i \log Z_i = -k_B T \sum_i \left[ N_i \log z_i - \log N_i! \right]
$$

- Using Stirling's approximation $\log N_i! \approx N_i \log N_i - N_i$:

$$
F \approx k_B T \sum_i N_i \left( \log \frac{N_i}{z_i} - 1 \right)
$$

### Equilibrium via minimization of free energy

- Now we consider a chemical reaction:

$$
aA + bB \rightleftharpoons cC + dD
$$

- We introduce an **extent of reaction** $\xi$ which measures how far the reaction has progressed from reactants to products:

$$
N_A = N_A^0 - a\xi,\quad
N_B = N_B^0 - b\xi,\quad
N_C = N_C^0 + c\xi,\quad
N_D = N_D^0 + d\xi
$$

- We minimize $F(\xi)$ at constant $T, V$:

$$
\frac{dF}{d\xi} = \sum_i \frac{\partial F}{\partial N_i} \frac{dN_i}{d\xi}
= \sum_i \mu_i \nu_i = 0
$$

- with $\nu_i$ the stoichiometric coefficient ($< 0$ for reactants, $> 0$ for products). Or we can write it in terms of positive stoichiometric coefficients:

:::{important} **Chemical potential and chemical equilibrium**

$$
\sum_i \nu_i^{react} \mu^{react}_i  = \sum_i \nu^{prod}_i \mu^{prod}_i
$$

:::

- With the chemical potential of each species, $\mu_i = \frac{\partial F}{\partial N_i} = k_B T \log \left( \frac{N_i}{z_i} \right)$, the equilibrium condition is:

$$
\sum_i \nu_i \mu_i = k_B T \sum_i \nu_i \log \left( \frac{N_i}{z_i} \right) = 0
\qquad \Longrightarrow \qquad
\prod_i \left( \frac{N_i}{z_i} \right)^{\nu_i} = 1
$$

- Exponentiating relates the ratio of equilibrium numbers (or concentrations) to partition functions:

:::{important} **Equilibrium Constant from Partition Functions**

$$
K_{eq} = \frac{N_C^c N_D^d}{N_A^a N_B^b} = \frac{z_C^c z_D^d}{z_A^a z_B^b}
$$

:::

:::{admonition} **Example: Chemical Equilibrium**
:class: tip dropdown

A simple example using the reaction of $H_2+I_2$

$$
\text{H}_2 + \text{I}_2 \rightleftharpoons 2\text{HI}
$$

**Step 1: Write the equilibrium constant in terms of partition functions**

$$
K = \frac{(z_{\text{HI}}/V)^2}{(z_{\text{H}_2}/V)(z_{\text{I}_2}/V)}
= \frac{z_{\text{HI}}^2}{z_{\text{H}_2} z_{\text{I}_2}}
$$

- Notice that all volume terms coming from the translational part of the partition function cancel out, because the reaction conserves the number of molecules!

$$
K(T) = \frac{q_{\text{HI}}^2}{q_{\text{H}_2} q_{\text{I}_2}}
\quad \text{where} \quad q_i = \frac{z_i}{V}
$$

- Each $z_i = \frac{V}{\lambda_i^3} q_i^{\text{int}}(T)$, so $q_i = \frac{q_i^{\text{int}}(T)}{\lambda_i^3}$.

**Step 2: Plug into the expression for $K$**

$$
K(T) = \frac{\left( \frac{q_{\text{HI}}^{\text{int}}}{\lambda_{\text{HI}}^3} \right)^2}
{\left( \frac{q_{\text{H}_2}^{\text{int}}}{\lambda_{\text{H}_2}^3} \right)
 \left( \frac{q_{\text{I}_2}^{\text{int}}}{\lambda_{\text{I}_2}^3} \right)}
$$

- This gives $K$ in terms of molecular properties at temperature $T$. No volume dependence remains.

:::

## Grand Canonical Monte Carlo

The formulas above predict that the particle number fluctuates in the grand canonical ensemble with $\sigma_N \sim \sqrt{N}$. We can see this directly using a simple **Grand Canonical Monte Carlo (GCMC)** simulation on a lattice. At each step, we randomly attempt to insert or delete a particle, accepting moves with a probability determined by $\beta\mu$.

:::{tip} **How the GCMC algorithm works**

We will learn how to simulate lattice systems with Monte Carlo in later sections, but the idea is simple enough to state here. At each step:

1. **Pick a random site** on the lattice.
2. **If the site is empty,** attempt to **insert** a particle:
   - Compute the energy change $\Delta E$ from adding the particle
   - Accept with probability $\min\left(1,\; e^{-\beta(\Delta E - \mu)}\right)$
3. **If the site is occupied,** attempt to **delete** the particle:
   - Compute the energy change $\Delta E$ from removing it
   - Accept with probability $\min\left(1,\; e^{-\beta(\Delta E + \mu)}\right)$

For a **non-interacting** lattice gas ($\Delta E = 0$), the acceptance simplifies to $\min(1, e^{\beta\mu})$ for insertion and $\min(1, e^{-\beta\mu})$ for deletion.

**Why it works:** the acceptance rule is engineered to satisfy the so-called **detailed balance** with respect to the grand canonical distribution $P \propto e^{-\beta(E - \mu N)}$. After many steps the system samples the correct equilibrium distribution of $N$, and we can directly measure $\langle N \rangle$, $\sigma_N$, and any other observable.

**Intuition for $\mu$:**
- $\beta\mu \ll 0$: insertions are rarely accepted, deletions are easy $\Rightarrow$ low density
- $\beta\mu = 0$: insertions and deletions equally likely $\Rightarrow$ half-filled
- $\beta\mu \gg 0$: insertions are easy, deletions are rarely accepted $\Rightarrow$ high density
:::

The whole algorithm is the loop below:

```{code-cell} python
:tags: [hide-input]
def gcmc_lattice_gas(beta_mu, n_steps=1_000_000, L=20, seed=0):
    """Grand canonical Monte Carlo of a non-interacting lattice gas.

    Each of the L*L sites is empty (0) or occupied (1). Returns the particle
    number after every step and the final lattice.
    """
    rng = np.random.default_rng(seed)
    sites = rng.integers(0, L * L, n_steps)      # the site picked at each step
    u = rng.random(n_steps)                      # one uniform random number per step
    grid = np.zeros(L * L, dtype=int)
    N = 0
    N_history = np.empty(n_steps, dtype=int)

    p_insert = min(1.0, np.exp(beta_mu))         # Delta E = 0: only mu matters
    p_delete = min(1.0, np.exp(-beta_mu))

    for step in range(n_steps):
        k = sites[step]
        if grid[k] == 0:                         # empty: try to insert
            if u[step] < p_insert:
                grid[k] = 1; N += 1
        else:                                    # occupied: try to delete
            if u[step] < p_delete:
                grid[k] = 0; N -= 1
        N_history[step] = N
    return N_history, grid.reshape(L, L)
```

This lattice is the adsorbing surface of the Langmuir model with the chemical potential measured from the binding energy, so the sites are independent and we know what to expect: a coverage $\theta = 1/(1 + e^{-\beta\mu})$ and, for $M$ independent sites, a binomial particle number with variance $M\theta(1-\theta)$.

```{code-cell} python
:tags: [hide-input]
L = 20
M = L * L
burn_in = 50_000
runs = {}
for beta_mu in [-2, 0, 1.5]:
    N_hist, grid = gcmc_lattice_gas(beta_mu, L=L, seed=42)
    runs[beta_mu] = (N_hist, grid)
    N_eq = N_hist[burn_in:]
    theta = 1 / (1 + np.exp(-beta_mu))
    print(f"beta*mu = {beta_mu:+.1f}:  <N>/M = {N_eq.mean() / M:.3f}  (Langmuir {theta:.3f})"
          f"    var(N) = {N_eq.var():5.1f}  (M theta (1 - theta) = {M * theta * (1 - theta):5.1f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: npt_gcmc_snapshots
from matplotlib.colors import ListedColormap

cmap = ListedColormap(['#f0f0f0', '#2c7bb6'])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.7))
for ax, (beta_mu, (N_hist, grid)) in zip(axes, runs.items()):
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    ax.set_title(rf'$\beta\mu = {beta_mu}$:  $N = {grid.sum()}$, $\theta = {grid.mean():.2f}$', fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('The surface at three chemical potentials (final configurations)', fontsize=13)
plt.tight_layout()
plt.show()
```

```{code-cell} python
:tags: [hide-input]
# fig: npt_gcmc_fluct
from scipy.stats import binom

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
for (beta_mu, (N_hist, grid)), color in zip(runs.items(), colors):
    N_eq = N_hist[burn_in:]
    theta = 1 / (1 + np.exp(-beta_mu))

    axes[0].plot(N_hist[-20000:], alpha=0.8, color=color, lw=0.8, label=rf'$\beta\mu = {beta_mu}$')

    rel_fluct = np.std(N_eq) / np.mean(N_eq)
    bins = np.arange(N_eq.min() - 0.5, N_eq.max() + 1.5)
    axes[1].hist(N_eq, bins=bins, alpha=0.45, density=True, color=color,
                 label=rf'$\beta\mu={beta_mu}$, $\sigma_N/\langle N\rangle={rel_fluct:.3f}$')
    n = np.arange(N_eq.min(), N_eq.max() + 1)
    axes[1].plot(n, binom.pmf(n, M, theta), color=color, lw=1.5)

axes[0].set_xlabel('MC step (last 20,000)', fontsize=12)
axes[0].set_ylabel('N (particle number)', fontsize=12)
axes[0].set_title('Particle Number Fluctuations (GCMC)', fontsize=13, weight='bold')
axes[0].legend(fontsize=10, ncol=3, loc='center', bbox_to_anchor=(0.5, 0.27))
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel('N', fontsize=12)
axes[1].set_ylabel('P(N)', fontsize=12)
axes[1].set_title('Distribution of N: histogram and binomial (lines)', fontsize=13, weight='bold')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### Run it live

The same algorithm, running in your browser. Move the chemical potential slowly from low to high and the measured points trace the Langmuir isotherm; watch the histogram of $N$ narrow as the surface empties or fills. Then switch on an attraction between neighbors: the sites are no longer independent, molecules cluster, and the coverage leaves the Langmuir curve.

```{anywidget} ../widgets/lattice_gas_gcmc.mjs
{"L": 40, "mu": -1}
```

## Isothermal-Isobaric (NPT) Ensemble

Most experiments in chemistry and biology are performed at **constant temperature and pressure** (e.g., reactions in open flasks, protein folding in solution). The appropriate statistical ensemble is the **NPT ensemble**, where the system exchanges energy and volume with a reservoir while keeping the particle number fixed.

### Derivation

- Consider a system $S$ in thermal and mechanical contact with a large reservoir $R$. The total system is isolated with fixed total energy $E_{\text{tot}} = E + E_R$ and total volume $V_{\text{tot}} = V + V_R$.

- The probability of finding the system in a state with energy $E$ and volume $V$ is:

$$
P(E, V) \propto \Omega_R(E_{\text{tot}} - E,\, V_{\text{tot}} - V)
$$

- Expanding the reservoir entropy to first order (same logic as for NVT and $\mu$VT):

$$
\ln \Omega_R \approx \text{const} - \frac{E}{k_BT} - \frac{pV}{k_BT}
$$

where we used:

$$
\frac{1}{T} = \left(\frac{\partial S_R}{\partial E_R}\right)_{V_R}, \qquad
\frac{p}{T} = \left(\frac{\partial S_R}{\partial V_R}\right)_{E_R}
$$

- This gives the **NPT probability distribution**:

$$
P(E, V) \propto e^{-\beta(E + pV)}
$$

### Partition function and Gibbs free energy

:::{important} **NPT Partition Function**

$$
\Delta(T, p, N) = \int_0^{\infty} Z(N, V, T)\, e^{-\beta p V}\, dV
$$

where $Z(N, V, T)$ is the canonical partition function. The NPT partition function is a **Laplace transform** of $Z$ from $V$ to $p$.
:::

- The thermodynamic potential is the **Gibbs free energy**:

$$
G(T, p, N) = -k_BT \ln \Delta = E - TS + pV = H - TS
$$

where $H = E + pV$ is the enthalpy.

- The Gibbs free energy arises from the internal energy via a Legendre transform replacing $S \to T$ and $V \to p$:

$$
E(S, V, N) \rightarrow E - TS + pV = G(T, p, N)
$$

### Volume fluctuations

- Just as energy fluctuates in NVT and particle number fluctuates in $\mu$VT, **volume fluctuates** in NPT:

$$
\langle V \rangle = -\frac{\partial \ln \Delta}{\partial (\beta p)}
$$

$$
\sigma_V^2 = \langle V^2 \rangle - \langle V \rangle^2 = -\frac{\partial \langle V \rangle}{\partial (\beta p)} = k_BT V \kappa_T
$$

- The relative volume fluctuation follows the same $N^{-1/2}$ scaling:

$$
\frac{\sigma_V}{\langle V \rangle} = \sqrt{\frac{k_BT \kappa_T}{V}} \sim O(N^{-1/2})
$$

## Complete Ensemble Comparison

| Property | $NVE$ | $NVT$ | $NPT$ | $\mu VT$ |
|---|---|---|---|---|
| **Fixed** | $N, V, E$ | $N, V, T$ | $N, p, T$ | $\mu, V, T$ |
| **Fluctuating** | — | $E$ | $E, V$ | $E, N$ |
| **Partition fn** | $\Omega$ | $Z$ | $\Delta$ | $\Xi$ |
| **Potential** | $S$ | $F = E - TS$ | $G = E - TS + pV$ | $\Psi = E - TS - \mu N$ |
| **Fluctuation-response** | — | $\sigma_E^2 = k_BT^2 C_V$ | $\sigma_V^2 = k_BT V \kappa_T$ | $\sigma_N^2 = \frac{N^2 k_BT \kappa_T}{V}$ |

## Takeaways

- An open system in contact with a reservoir of energy and particles has microstate probabilities $p \propto e^{-\beta(E - \mu N)}$, normalized by the grand partition function $\Xi = \sum_N e^{\beta\mu N} Z_N$.
- The grand potential $\Psi = -k_BT \ln \Xi = E - TS - \mu N = -PV$ plays the role that $F$ plays in the canonical ensemble.
- The chemical potential drives particle flow the way temperature drives energy flow, and derivatives of $\ln \Xi$ with respect to $\beta\mu$ give $\langle N \rangle$ and $\sigma_N^2 = N^2 k_B T \kappa_T / V$.
- Independent adsorption sites give the Langmuir isotherm, and minimizing the free energy of a reacting mixture gives the equilibrium constant as a ratio of partition functions.
- At constant pressure the weight is $e^{-\beta(E + pV)}$, the potential is the Gibbs free energy, and the volume fluctuates with $\sigma_V^2 = k_B T V \kappa_T$. Every ensemble follows the same pattern: open one more wall, Laplace transform the partition function, Legendre transform the potential.

## Problems

### $NVT-NVE-\mu V T$

1. Consider a three level single particle system with five microstates with energies 0, ε, ε, ε, and 2ε. What is $\Omega(\epsilon, n)$ n=0,1,2 for this system? What is the mean energy of the system if it is in equilibrium with a heat bath at temperature T?

2. Derive an expression for the chemical potential of an ideal gas using the classical mechanics model for energy $E=\frac{p^2}{2m}$. In the $\mu VT$ ensemble evaluate the fluctuations in particle number.

3. Consider a system in equilibrium with a heat bath at temperature $T$ and a particle reservoir at chemical potential $\mu$. The system can have a minimum of one and a maximum of four distinguishable particles. The particles in the system do not interact and can be in one of two states with energies zero or $\Delta$. Determine the (grand) partition function of the system.

4. Combine the Gibbs formula of entropy $S=-k_B \sum_i p_i \log p_i$ with the grand canonical probability distribution $P(E_i,N)=\frac{e^{-\beta E_i+ \beta \mu N}}{\Xi}$ to show that $\beta PV=\log \Xi$

5. Derive the partition function for a pressure ensemble $(T, p, N)$ and show its connection with the microcanonical ensemble $N V E$

6. At a given temperature T a surface with $N_0$ adsorption centers has on average $N\neq N_0$ number of adsorbed molecules. Suppose that there are no interactions between molecules.

    - Show that the chemical potential of adsorbed gas is given by: $\mu  = k_B T \log \frac{N}{N_0 - N a(T)}$

    - What is the meaning of $a(T)$
