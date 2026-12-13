---
kernelspec:
  name: python3
  display_name: Python 3
---

# Intro to Statistical Ensembles

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/nve.html)

:::{admonition} **What you will learn**

- **Statistical Ensembles**: Understanding the role of ensembles in statistical mechanics and how they describe macroscopic systems using probability distributions.
- **Microcanonical Ensemble (NVE)**: Definition, characteristics, and assumptions—fixed energy, volume, and particle number; statistical weight of microstates.
- **Canonical Ensemble (NVT)**: Definition and significance—fixed temperature, volume, and particle number; derivation of the Boltzmann factor.
- **Equivalence of Ensembles**: Conditions under which the microcanonical and canonical ensembles give equivalent thermodynamic predictions in the thermodynamic limit.
- **Partition Function ($Z$)**: Role of the partition function in statistical mechanics, its connection to thermodynamic properties (free energy, entropy, internal energy).
- **Boltzmann Distribution**: Probability of a system being in a given energy state at equilibrium, leading to macroscopic observables.
- **Thermodynamic Connections**: How ensemble averages link to macroscopic properties such as energy, entropy, and pressure.
- **Fluctuations and Large System Limits**: How energy fluctuations in the canonical ensemble become negligible for large systems, reinforcing ensemble equivalence.
:::

:::{figure} ./figs/ensembl.png
:align: center

Statistical ensembles: the same system under different constraints imposed by its surroundings.
:::

## Microcanonical ensemble (NVE)

- A collection of all possible microscopic arrangements consistent with an equilibrium thermodynamic state is called a **statistical ensemble**.
- The ensemble defines a sample space of microstates over which we define micro- and macrostate probabilities.
- Consider an isolated fluid system with $N=const$, $V=const$ and $E=const$. This is called a **microcanonical ensemble**.
- In the absence of any physical constraints, no microstate is more probable than any other. This is known as the "principle of equal a priori probability".

```{code-cell} python
:tags: [hide-input]
# fig: nve_ensemble
import matplotlib.pyplot as plt
import numpy as np

def draw_system(ax, x_offset=0, label=r'Fixed: $N$, $V$, $E$', bath=False):
    """One member of an ensemble: a box of particles with velocity arrows"""
    ax.add_patch(plt.Rectangle((x_offset, 0), 3, 3, edgecolor='black', linewidth=2, facecolor='none'))
    ax.text(x_offset + 1.5, 3.2, label, ha='center', fontsize=10)

    rng = np.random.default_rng(x_offset)       # a different microstate in each box
    positions = rng.random((30, 2)) * 2.5 + np.array([x_offset + 0.25, 0.25])
    for px, py in positions:
        ax.plot(px, py, 'ko', markersize=6)
        dx, dy = rng.uniform(-0.5, 0.5, size=2)
        ax.arrow(px, py, dx * 0.5, dy * 0.5, head_width=0.1, head_length=0.1, fc='black', ec='black')

    if bath:                                    # wavy line: thermal contact with a heat bath
        y = np.linspace(0, 3, 100)
        ax.plot(x_offset - 0.5 + 0.2 * np.sin(5 * np.pi * y), y, 'r', linewidth=2)

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_xlim(-1, 12); ax.set_ylim(-1, 4); ax.axis('off')
for x_offset in (0, 4, 8):
    draw_system(ax, x_offset)
ax.text(5.5, -0.5, r'Microcanonical Ensemble ($NVE$): same macrostate, different microstates', ha='center', fontsize=12)
plt.tight_layout()
plt.show()
```

:::{important} **A priori equal probability of microstates with energy $E$**

$$p_i = \frac{1}{\Omega(N, V, E)}$$

- $i=1,2,3,...$ label the distinct configurations, or microstates, with energy $E$
:::

- Plugging the postulate of equal microstate probabilities into the probabilistic expression of entropy gives a simple relationship between the number of microstates and the entropy:

$$S = -k_B \sum_i p_i \log p_i = -k_B\, \Omega \cdot  \frac{1}{\Omega} \log \frac{1}{\Omega}$$

:::{important} **Entropy in the microcanonical ensemble (Boltzmann equation)**

$$S = k_B \log \Omega$$

- $\Omega$ is the number of microstates **consistent with a macrostate of our system**.
- $S(N, V, E)$ is the entropy of an isolated system.
- $k_B =1.380649\cdot 10^{-23}\ J/K$ is Boltzmann's constant.
:::

### A simple example: three spins

- Consider a system of three **non-interacting** spins, each of which can point either up ($\uparrow$) or down ($\downarrow$), where both orientations carry the **same energy** $\epsilon$. The total energy is therefore always $E = N\epsilon = 3\epsilon$, and the microcanonical ensemble is defined by $N=3$, $V$, and $E=3\epsilon$.

- Because every spin state costs the same energy, **all** $2^3 = 8$ configurations are microstates of this ensemble:

$$\boxed{
\uparrow \uparrow \uparrow, \quad
\uparrow \uparrow \downarrow, \quad
\uparrow \downarrow \uparrow, \quad
\downarrow \uparrow \uparrow, \quad
\uparrow \downarrow \downarrow, \quad
\downarrow \uparrow \downarrow, \quad
\downarrow \downarrow \uparrow, \quad
\downarrow \downarrow \downarrow}
$$

- There are $\Omega = 2^3 = 8$ microstates, and the Boltzmann entropy is:

$$
S = k_B \log 2^3  = 3k_B \log 2
$$

- For $N$ spins with equal energies, $\Omega=2^N$ and the entropy scales **linearly** (extensively) with system size $N$:

$$
S = Nk_B \log 2
$$

:::{admonition} **Exercise**
:class: note

Quantify the number of microstates of three spins given that a down spin has energy zero and an up spin has energy $\epsilon$, for the following two systems:
- Total energy is $E=2\epsilon$
- Total energy is $E=3\epsilon$
:::

### The number of microstates grows exponentially with system size

```{code-cell} python
:tags: [hide-input]
rng = np.random.default_rng(1)
num_particles, Lx, Ly, cell_size = 200, 10, 10, 2.5

plt.figure(figsize=(4, 4))
plt.scatter(rng.uniform(0, Lx, num_particles), rng.uniform(0, Ly, num_particles), color='blue', s=20, alpha=0.7)
for g in np.arange(0, Lx + cell_size, cell_size):
    plt.axvline(g, color='black', linewidth=0.8)
    plt.axhline(g, color='black', linewidth=0.8)
plt.xlabel("x"); plt.ylabel("y")
plt.title("A 2D box cut into statistically\nindependent cells", fontsize=11)
plt.xlim(0, Lx); plt.ylim(0, Ly)
plt.show()
```

- To estimate how the number of microstates behaves as a function of system size, consider **$N$ particles** in a volume **$V$**, with **particle density** $\rho = \frac{N}{V}$.
- Dividing the system into $M = V/v$ statistically independent subregions (each of volume $v$) containing $\Omega_{\text{sub}}$ microstates each, we get:

$$
\Omega(E) = \left( \Omega_{\text{sub}} \right)^M = \left( \Omega^{1/\rho v}_{\text{sub}} \right)^N
$$

- The number of microstates grows exponentially with system size $N$. This is a large deviation property, and it makes the entropy **extensive**.

:::{important} **Large deviation property of $\Omega$**

$$
\Omega(E) \sim e^{N s(E/N)}
$$

$$
S(E) = k_B \log \Omega(E) \sim k_B N s(E/N)
$$

- $s(E/N)$ is the entropy per particle, an intensive quantity.
- $S(E)$ is the total entropy of the $N$-particle system, an extensive quantity.

:::

## Applications of NVE

### Particles in a box

- For a single quantum particle in a cubical box of side $L$, the allowed energy levels are:

$$
E_{n_x, n_y, n_z} \sim (n_x^2 + n_y^2 + n_z^2)
$$

- Here $n_x, n_y, n_z$ are **positive integers** (quantum numbers).
- To determine the number of microstates with total energy **at most** $E$, we count the number of allowed quantum states $(n_x, n_y, n_z)$ satisfying:

$$
n_x^2 + n_y^2 + n_z^2 \leq E
$$

- For large $E$, this corresponds to counting integer lattice points inside the positive octant of a sphere of radius $R = \sqrt{E}$. The number of points scales as the **volume**:

$$
\Omega(E) \approx \frac{1}{8}\cdot\frac{4}{3} \pi R^3  \propto E^{3/2}
$$

- For **$N$ independent particles**, each particle contributes an independent set of quantum numbers, meaning we now count lattice points in a **$3N$-dimensional hypersphere**:

$$
\Omega(E) \sim E^{3N/2}
$$

```{code-cell} python
:tags: [hide-input]
# fig: nve_box_states
fig = plt.figure(figsize=(13, 4.2))

# Scaling of the number of microstates
ax1 = fig.add_subplot(131)
E = np.linspace(1, 10, 200)
for N, color in zip([1, 5, 10], ['gray', 'steelblue', 'black']):
    ax1.plot(E, E**(1.5 * N), label=f"N = {N}", color=color, lw=2.5)
ax1.set_xlabel("Energy $E$")
ax1.set_ylabel(r"$\Omega(E) \sim E^{3N/2}$")
ax1.set_title(r"Scaling of $\Omega(E)$")
ax1.set_yscale('log')
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend(frameon=False)

# Quantum states in 2D: lattice points inside a quarter circle
ax2 = fig.add_subplot(132)
n_max, R_values = 15, [5, 10, 15]
nx, ny = np.meshgrid(np.arange(1, n_max + 1), np.arange(1, n_max + 1))
inside = nx**2 + ny**2 <= max(R_values)**2
ax2.scatter(nx[inside], ny[inside], color='black', s=10)
theta = np.linspace(0, np.pi / 2, 100)
for R in R_values:
    ax2.plot(R * np.cos(theta), R * np.sin(theta), label=f'R = {R}', linewidth=1.5)
ax2.set_xlabel(r'$n_x$'); ax2.set_ylabel(r'$n_y$')
ax2.set_title('States with energy below $R^2$ (2D)')
ax2.legend(frameon=False, loc='upper right')
ax2.set_xlim(0, n_max + 0.5); ax2.set_ylim(0, n_max + 0.5)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.set_aspect('equal')

# Quantum states in 3D: lattice points inside an octant of a sphere
ax3 = fig.add_subplot(133, projection='3d')
n = np.arange(1, 11)
nx, ny, nz = np.meshgrid(n, n, n)
inside = nx**2 + ny**2 + nz**2 <= 10**2
ax3.scatter(nx[inside], ny[inside], nz[inside], color='black', s=5)
ax3.set_xlabel(r'$n_x$'); ax3.set_ylabel(r'$n_y$'); ax3.set_zlabel(r'$n_z$')
ax3.set_title('States with energy below $R^2$ (3D)')
ax3.view_init(elev=20, azim=45)

plt.tight_layout()
plt.show()
```

### Two-state system

- Given $N$ non-interacting spins, where each spin can be up ($\uparrow$) with energy $\epsilon$ or down ($\downarrow$) with energy $0$, the total energy is:

  $$
  E = n\epsilon
  $$

- Determine the fraction of excited spins $f=\frac{n}{N} = \frac{E}{N\epsilon}$, where $n$ is the number of up spins, and show how this fraction changes with temperature.

$$
\log\Omega(E, N) = \log \frac{N!}{n! (N-n)!} = \log \frac{N!}{(E/\epsilon)!\, (N-E/\epsilon)!}
$$

- Using Stirling's approximation $\log N!=N\log N-N$ we get:

$$
\log\Omega(E, N)  \approx N \log N - \frac{E}{\epsilon} \log \frac{E}{\epsilon} - \bigg(N - \frac{E}{\epsilon}\bigg)  \log \bigg(N - \frac{E}{\epsilon}\bigg)
$$

- We connect the number of excited spins to the equilibrium temperature via thermodynamics:

$$\frac{1}{T} = \frac{dS}{dE} = k_B \frac{d  \log\Omega}{dE}$$

$$
\frac{1}{k_BT} = - \frac{1}{\epsilon} \log \frac{E}{\epsilon} + \frac{1}{\epsilon} \log \bigg(N - \frac{E}{\epsilon}\bigg)
$$

$$
\frac{E}{\epsilon} = \bigg(N - \frac{E}{\epsilon}\bigg)  e^{-\frac{\epsilon}{k_B T} }
$$

:::{important} **Excited fraction of a two-state system**

$$
f = \frac{E}{N\epsilon} = \frac{1}{1 + e^{\epsilon / k_B T }}
$$

:::

- This is the well-known Boltzmann factor result for a two-level system in thermal equilibrium. At high temperatures ($k_B T \gg \epsilon$), approximately half the spins are excited ($f \to 1/2$). At low temperatures ($k_B T \ll \epsilon$), the excited fraction vanishes exponentially: $f \approx e^{-\epsilon / k_B T} \to 0$.

```{code-cell} python
:tags: [hide-input]
# fig: nve_two_state
from scipy.special import comb

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

# Number of microstates against energy, for different numbers of spins
for N in [10, 20, 50]:
    n = np.arange(0, N + 1)                       # number of up spins, E = n * epsilon
    axes[0].plot(n, comb(N, n), label=f'N = {N}', marker='o', ms=4)
axes[0].set_yscale('log')
axes[0].set_xlabel(r'Total energy $E/\epsilon$')
axes[0].set_ylabel(r'$\Omega(E)$ (number of microstates)')
axes[0].set_title(r'Growth of $\Omega(E)$ with energy')
axes[0].legend(frameon=False)
axes[0].grid(True, which='both', linestyle='--', alpha=0.6)

# Fraction of excited spins against temperature
kT = np.linspace(0.02, 6, 300)                    # k_B T in units of epsilon
axes[1].plot(kT, 1 / (1 + np.exp(1 / kT)), color='crimson', lw=2.5)
axes[1].axhline(0.5, color='gray', ls='--', lw=1)
axes[1].text(5.9, 0.507, r'high-$T$ limit: $f = 1/2$', ha='right', va='bottom', color='gray')
axes[1].set_xlabel(r"$k_B T / \epsilon$")
axes[1].set_ylabel(r"fraction of excited spins $f$")
axes[1].set_title("Excited fraction against temperature")
axes[1].set_ylim(0, 0.55)
axes[1].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
```

### Energy partitioning in an isolated system

```{code-cell} python
:tags: [hide-input]
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.set_xlim(-1, 7); ax.set_ylim(-0.5, 4.8); ax.axis('off')

ax.add_patch(plt.Rectangle((0, 0), 6, 4, edgecolor='black', facecolor='lightblue', linewidth=2))        # reservoir
ax.add_patch(plt.Rectangle((2, 1.2), 2, 1.6, edgecolor='black', facecolor='lightcoral', linewidth=2))   # system
ax.text(0.3, 3.5, r'Reservoir $\Omega_R(E_T-E)$', fontsize=12, fontweight='bold')
ax.text(2.3, 1.8, r'System $\Omega(E)$', fontsize=12, fontweight='bold')
ax.annotate("", xy=(5.2, 2), xytext=(4, 2), arrowprops=dict(arrowstyle="<->", color='black', lw=1.8))
ax.text(4.5, 2.2, r'$E$', fontsize=12, fontweight='bold')
ax.set_title(r'An isolated box with total energy $E_T$, shared by a system and a reservoir', fontsize=11)
plt.tight_layout()
plt.show()
```

- $\Omega_T(E_T)$ is the **total number of microstates** of the whole isolated box, which is divided into:
  - $\Omega(E)$, the **number of microstates available to the system of interest**
  - $\Omega_R(E_T - E)$, the **number of microstates available to the reservoir**

- Since the reservoir and the system can be considered statistically independent, the probability of finding the system in a **macrostate** with energy $E$ is:

:::{important} **Probability of an energy partitioning**

$$
p(E) = \frac{\Omega(E)\, \Omega_R(E_T - E)}{\Omega_T(E_T)}, \qquad \Omega_T(E_T) = \sum_E \Omega(E)\, \Omega_R(E_T - E)
$$

:::

- This is the number of microstates where the system gets energy $E$ and the reservoir $E_T-E$, divided by the total number of microstates. The latter is the sum over all possible partitionings of the energy, so the probability of macrostates is normalized, $\sum_E p(E)=1$.
- The system is more likely to be in a macrostate $E$ if there are more microstates that realize this partitioning.

```{code-cell} python
:tags: [hide-input]
# fig: nve_partition_schematic
import matplotlib.cm as cm

total_energy = 5
fig, axes = plt.subplots(1, total_energy + 1, figsize=(12, 2.6), constrained_layout=True)
colors = cm.Reds(np.linspace(0.3, 1, total_energy + 1))      # darker: more energy in the system

for i, E_sys in enumerate(range(total_energy, -1, -1)):
    ax = axes[i]
    ax.set_xlim(-0.2, 6.2); ax.set_ylim(-0.2, 4.2); ax.axis('off')
    ax.add_patch(plt.Rectangle((0, 0), 6, 4, edgecolor='black', facecolor='lightblue', linewidth=2))
    ax.add_patch(plt.Rectangle((2, 1.2), 2, 1.6, edgecolor='black', facecolor=colors[::-1][i], linewidth=2))
    ax.text(0.4, 3.3, rf'$\Omega_R({total_energy - E_sys})$', fontsize=11, fontweight='bold')
    ax.text(3, 2, rf'$\Omega({E_sys})$', fontsize=11, fontweight='bold', ha='center', va='center',
            color='white' if E_sys >= 3 else 'black')

fig.suptitle(r'The macrostates when the total energy is $E_T = 5$ J', fontsize=13)
plt.show()
```

How sharply is one partitioning preferred? Take two ideal gases with $\Omega \sim E^{3N/2}$ each, give them a total energy to share, and compute $p(E_1)$ for growing system sizes:

```{code-cell} python
:tags: [hide-input]
def p_partition(N1, N2, E_total=5.0, n=400):
    """Probability density of system 1 holding energy E1, for two ideal gases with Omega ~ E^(3N/2)"""
    E1 = np.linspace(0.01, E_total - 0.01, n)
    log_omega = 1.5 * N1 * np.log(E1) + 1.5 * N2 * np.log(E_total - E1)   # log of Omega_1 * Omega_2
    p = np.exp(log_omega - log_omega.max())
    return E1, p / np.trapezoid(p, E1)

for N1, N2 in [(5, 10), (10, 20), (20, 40)]:
    E1, p = p_partition(N1, N2)
    mean = np.trapezoid(E1 * p, E1)
    width = np.sqrt(np.trapezoid((E1 - mean)**2 * p, E1))
    print(f"N1 = {N1:2d}, N2 = {N2:2d}:  most likely E1 = {E1[np.argmax(p)]:.2f},  width = {width:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: nve_partitioning
plt.figure(figsize=(6.5, 4.4))
for N1, N2 in [(5, 10), (10, 20), (20, 40)]:
    E1, p = p_partition(N1, N2)
    plt.plot(E1, p, lw=2, label=rf'$N_1={N1},\ N_2={N2}$')
plt.axvline(5 / 3, color='black', linestyle=':', linewidth=2, label=r'$E_1 = \frac{N_1}{N_1+N_2}E_T$')
plt.xlabel(r"Energy given to system 1, $E_1$")
plt.ylabel(r"$p(E_1)$")
plt.title("Probability distribution of the energy partitioning")
plt.legend(frameon=False)
plt.grid(True, alpha=0.4)
plt.show()
```

The most likely partitioning does not move, and the distribution narrows around it as the systems grow.

## Temperature is the driver of energy partitioning

- Which partitioning is most likely? For two systems exchanging energy we can write down the probability of a macrostate and find its maximum with respect to $E$:

$$
\frac{d }{dE}\log p(E) = \frac{d }{dE} \bigg[ \log\Omega(E) + \log\Omega_R(E_{T}-E) \bigg]= 0
$$

$$\frac{d \log\Omega}{dE} = \frac{d \log\Omega_R}{dE_R}$$

- Since $\log p(E)\sim S(E)+S_R(E_T-E)$, we note that **maximizing the probability of a macrostate is the same as maximizing the entropy of the macrostate!**
- We also come to appreciate that the inverse temperature $\beta=\frac{1}{k_BT}$ quantifies the rate of growth of microstates with energy, and that at the most likely partitioning it is the same in both systems.
- At lower temperatures $\beta$ is larger, indicating faster growth of microstates. At higher temperatures $\beta$ is smaller, indicating slower growth of microstates with the addition of energy.

:::{important} **Inverse Temperature $\beta$**

$$\frac{d \log\Omega}{dE}=\frac{1}{k_B}\frac{dS}{dE}=\frac{1}{k_BT} = \beta$$

- $\beta$ has units of inverse energy, e.g. $J^{-1}$
:::

### Run it live: two solids sharing energy

Two Einstein solids, $A$ and $B$, share $q$ quanta of energy. A solid of $N$ oscillators holding $q$ quanta has $\Omega(N, q) = \binom{q+N-1}{q}$ microstates, so everything above can be counted exactly. Start with all the energy in one solid and watch the red marker drift to the peak, where the two temperatures agree. Then make both solids larger: what happens to the width of the peak relative to $q$?

```{anywidget} ../widgets/energy_sharing.mjs
{"NA": 30, "NB": 60, "q": 90}
```

### Thermal equilibrium in ideal gases

- For a system of non-interacting particles in a box, the number of microstates follows $\Omega \sim E^{\frac{3}{2}N}$. The total entropy of two such systems sharing the energy $E_T$ is:

  $$
  S_{\text{total}} \sim k_B \log \Omega_1(E_1)\,\Omega_2(E_T-E_1) = \frac{3}{2} N_1k_B\log E_1 + \frac{3}{2} N_2k_B\log(E_T-E_1)
  $$

- Maximizing the entropy with respect to the energy $E_1$ of the first subsystem gives us the equilibrium value $U_1$ that it gets, with $U_2 = E_T - U_1$:

  $$
  \frac{\partial S_{\text{total}}}{\partial E_1}\bigg|_{E_1=U_1} = \frac{3}{2} k_B \frac{N_1}{U_1} - \frac{3}{2} k_B \frac{N_2}{E_T-U_1} = 0.
  $$

- Each term is the definition of an inverse temperature, which in equilibrium we see is equal for the two systems exchanging energy:

  $$
  \frac{1}{k_B T} = \frac{3}{2} \frac{N_1}{U_1} = \frac{3}{2} \frac{N_2}{U_2}.
  $$

- This leads to the well-known result that each degree of freedom receives $\frac{1}{2} k_B T$ of thermal energy:

  $$
  U = \frac{3}{2} N k_B T.
  $$

- Solving for $U_1$ we also see that each system gets energy in proportion to its size:

  $$
  U_1 = \frac{N_1}{N_1 + N_2} E_T
  $$

:::{admonition} **Why Energy Fluctuations are Gaussian**
:class: tip dropdown

- To analyze small fluctuations $\Delta E = E_1 - U_1$, we expand the total entropy $S_{\text{total}}(E_1)$ around $U_1$ in a Taylor series:

  $$
  S_{\text{total}}(E_1) \approx S_{\text{total}}(U_1) + \frac{1}{2} \frac{\partial^2 S_{\text{total}}}{\partial E_1^2} \Big|_{U_1} (E_1 - U_1)^2.
  $$

- Since the first derivative vanishes at equilibrium, the dominant term governing the probability is the second derivative:

  $$
  \frac{\partial^2 S_{\text{total}}}{\partial E_1^2} = -\frac{3}{2} k_B \left( \frac{N_1}{U_1^2} + \frac{N_2}{U_2^2} \right).
  $$

- The negative sign confirms that entropy is maximized at equilibrium, ensuring that small deviations follow:

  $$
  p(E_1) \propto e^{S_{\text{total}}(E_1)/k_B} \propto e^{-\frac{(E_1 - U_1)^2}{2 \sigma^2}}.
  $$

- The variance of energy fluctuations follows from the curvature of the entropy:

  $$
  \sigma^2 = \left(-\frac{1}{k_B}\frac{\partial^2 S_{\text{total}}}{\partial E_1^2} \right)^{-1} = \frac{2}{3} \frac{U_1^2 U_2^2}{(N_1 U_2^2 + N_2 U_1^2)}.
  $$

  In the thermodynamic limit, where $N_1, N_2 \gg 1$, this scales as:

  $$
  \sigma^2 \sim O(N).
  $$

- Thus, energy fluctuations around equilibrium follow a **Gaussian distribution**, with variance scaling as $O(N)$. Since the mean scales as $N$, fluctuations relative to the mean become negligible in the thermodynamic limit, reinforcing the stability of equilibrium.

:::

## Constant temperature ensemble (NVT)

```{code-cell} python
:tags: [hide-input]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_xlim(-1.4, 12); ax.set_ylim(-1, 4); ax.axis('off')
for x_offset in (0, 4, 8):
    draw_system(ax, x_offset, label=r'Fixed: $N$, $V$, $T$', bath=True)
ax.text(5.5, -0.5, r'Canonical Ensemble ($NVT$): same temperature, different energies', ha='center', fontsize=12)
ax.text(-1, 1.5, 'Heat Bath', ha='center', va='center', fontsize=10, color='r', rotation=90)
plt.tight_layout()
plt.show()
```

- We start by considering an isolated box ($NVE$ ensemble) inside which there is a system of interest exchanging energy with a much larger reservoir, or heat bath.

$$
p(E) = \frac{\Omega(E)\, \Omega_R(E_T - E)}{\Omega_T(E_T)}
$$

- Using the fact that the reservoir is **much larger than the system**, $E \ll E_T$, we can Taylor expand the log of its number of microstates (its entropy) around $E_T$:

$$\log\Omega_R(E_T-E) \approx \log\Omega_R(E_T)  - \bigg(\frac{\partial \log \Omega_R}{\partial E} \bigg) E = const  - \beta E$$

- The first term is a constant independent of the energy of the system. The factor in front of the energy we recognize as the inverse temperature, $\beta  = \frac{d\log\Omega_R}{dE}=\frac{1}{k_BT}$.

$$
\Omega_R(E_T - E) \sim e^{- \beta E}
$$

- We now have an ensemble of microstates of the system specified by the $NVT$ variables, and the **reservoir's influence enters only through the temperature!**
- Microstates of the $NVT$ ensemble have different energies, weighted exponentially: the price for borrowing energy from the bath.

:::{important} **Boltzmann distribution (NVT)**

**Probability of a Macrostate**

$$
p(E) = \frac{\Omega(E) e^{-\beta E}}{Z}
$$

**Probability of a Microstate**

$$
p_i = \frac{e^{-\beta E_i}}{Z}
$$

**Partition Function**

$$
  Z = \sum_E \Omega(E) e^{-\beta E} = \sum_i e^{-\beta E_i}
$$
:::

:::{admonition} **MaxEnt leads to the canonical distribution**
:class: tip dropdown

- We can use the Maximum Entropy principle to assign probabilities for an ensemble where a physical constraint fixes the average energy, $\langle E\rangle =U$:

$$J[p_i] = -\sum_i p_i \log p_i -\alpha \bigg(\sum_i p_i -1 \bigg)-\beta \bigg(\sum_i p_i E_i -U \bigg)$$

$$\delta J = 0 \rightarrow  -1 -\log p_i -\alpha-\beta E_i=0$$

- The **probability of each microstate** is now weighted by an exponential of the microstate energy:

$$p_i = \frac{e^{-\beta E_i}}{\sum_i e^{-\beta E_i}}$$

- The **probability of each macrostate**, containing $\Omega(E)$ microstates, is:

$$p(E) = \frac{\Omega(E)e^{-\beta E}}{\sum_E \Omega(E) e^{-\beta E}}$$

- By comparing with thermodynamics we can confirm that the Lagrange multiplier is the inverse temperature, $\beta=\frac{1}{k_BT}$.

:::

### Partition functions and the thermodynamic limit

$$Z = \sum_E \Omega(E)\, e^{-\beta E} \xrightarrow{\text{continuum limit}} \int \Omega(E)\, e^{-\beta E}\, dE$$

- The microcanonical and canonical ensembles are linked via a **Laplace transform.** Recall that the energy $E$ and the free energy $F$ are linked via a **Legendre transform**.
- When going from the $NVE$ to the $NVT$ ensemble we are adopting a convenient variable, $\beta$, in place of $E$.
- The number of states **grows exponentially** with system size $N$, $\Omega(E) = e^{S/k_B} \sim e^{N}$, while the Boltzmann factor **decays exponentially** with energy, $e^{-\beta E} \sim e^{-N}$.
- The **dominant contribution** to the partition function comes from a narrow region around the ensemble average, the equilibrium value of the energy $U=\langle E\rangle$. Deviations from the average are exponentially negligible!

:::{important} **Legendre vs Laplace Transforms**

$$
Z =\int e^{-\beta (E-TS(E))}dE \approx e^{-\beta \min_E [E - TS(E)]} = e^{-\beta(U - TS)} = e^{-\beta F}
$$

$$F = -k_BT \log Z = U - TS $$

- $U = \langle E \rangle$ is the **average energy**, with fluctuations of order $O(N^{1/2})$.
- $F$ is the **Helmholtz free energy**.

:::

```{code-cell} python
:tags: [hide-input]
# fig: nve_laplace
E = np.linspace(0, 10, 200)
beta = 1.0                                      # inverse temperature, 1/kT

S = 2.5 * np.log(1 + E)                         # a model entropy S(E)/k_B that grows with energy
boltzmann = np.exp(-beta * E)
p_E = np.exp(S) * boltzmann                     # Omega(E) e^{-beta E}

plt.figure(figsize=(7, 4.4))
plt.plot(E, S / S.max(), label=r"entropy $S(E)$ (scaled)", color="blue", linestyle="--")
plt.plot(E, boltzmann, label=r"Boltzmann factor $e^{-\beta E}$", color="red", linestyle="--")
plt.plot(E, p_E / p_E.max(), label=r"$p(E) \propto \Omega(E)\, e^{-\beta E}$ (scaled)", color="black", lw=2)
plt.axvline(E[np.argmax(p_E)], color="green", linestyle=":", label=r"most probable energy")
plt.xlabel("Energy $E$")
plt.ylabel("scaled functions")
plt.title("Growing number of states times decaying Boltzmann factor")
plt.legend(frameon=False)
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
```

## Examples of using NVT

### Non-interacting spins

- Consider an ensemble of three non-interacting spins under constant temperature. The up spin has energy $\epsilon$ and the down spin $0$.

| Microstate | Configuration | Total Energy $E$ | Degeneracy $\Omega(E)$ |
|------------|--------------|------------------|----------------|
| 1 | $\downarrow \downarrow \downarrow$ | $0$ | 1 |
| 2 | $\downarrow \downarrow \uparrow$ | $\epsilon$ | 3 |
| 3 | $\downarrow \uparrow \downarrow$ | $\epsilon$ | 3 |
| 4 | $\uparrow \downarrow \downarrow$ | $\epsilon$ | 3 |
| 5 | $\downarrow \uparrow \uparrow$ | $2\epsilon$ | 3 |
| 6 | $\uparrow \downarrow \uparrow$ | $2\epsilon$ | 3 |
| 7 | $\uparrow \uparrow \downarrow$ | $2\epsilon$ | 3 |
| 8 | $\uparrow \uparrow \uparrow$ | $3\epsilon$ | 1 |

- The partition function is the sum over all $2^3=8$ microstates:

$$Z = 1+3e^{-\beta \epsilon}+ 3e^{-2\beta \epsilon}+e^{-3\beta \epsilon}$$

- The probability of the microstate $\downarrow \downarrow \uparrow$ is:

$$p_2 = \frac{e^{-\beta \epsilon}}{Z}$$

- The probability of the macrostate $E=\epsilon$ is:

$$p(E=\epsilon) = \frac{3e^{-\beta \epsilon}}{Z}$$

::::{admonition} **Non-interacting identical spins**
:class: note

- Consider three spins where the up and down orientations have equal energy $\epsilon$.
- Show that the sum over microstates and the sum over macrostates lead to the same expression for the partition function.
- Write down the free energy of the system and identify its entropic and energetic parts.

:::{dropdown} **Solution**

**Sum over macrostates**

$$Z = \sum_E \Omega(E)e^{-\beta E} = 8e^{-3\beta\epsilon }$$

**Sum over microstates**

$$
Z = \sum_i e^{-\beta E_i}
$$

- Since each spin is independent, $E=E_1+E_2+E_3$, the sum factorizes!

$$
Z = \sum_{s_1} e^{-\beta E_1}   \sum_{s_2} e^{-\beta E_2}  \sum_{s_3} e^{-\beta E_3}
$$

- Each sum runs over the two possible spin orientations ($\uparrow$, $\downarrow$), both of which have the same energy $\epsilon$, so:

$$
\sum_{s_i} e^{-\beta E_i} = e^{-\beta \epsilon} + e^{-\beta \epsilon} = 2 e^{-\beta \epsilon}
$$

- Thus, for three spins:

$$
Z = \left( 2 e^{-\beta \epsilon} \right)^3 = 8 e^{-3\beta \epsilon}
$$

**Free energy**

$$F = -k_BT \log Z = -k_BT \log(8\, e^{-3\beta\epsilon}) = 3\epsilon - T\, k_B \log 8$$

- The energetic part is $E = 3\epsilon$ and the entropic part is $-TS$ with $S = k_B \log 8$.

:::

::::

### Two-state particles (NVT)

- Consider a simple two-level system where the lower level has energy $0$ and the upper level $\epsilon$. Determine how the fraction of excited particles $f=\frac{n}{N}$ changes with temperature.

- Solving the two-state particle system in the NVT ensemble is much easier, because the partition function decouples into single-particle contributions:

$$Z = \sum^{N}_{n=0} \binom{N}{n} e^{-\beta n\epsilon}  = (1+e^{-\beta \epsilon})^N$$

$$F= -k_B T \log Z = -k_BT N \log(1+e^{-\beta \epsilon})$$

$$\langle E \rangle  = \frac{\partial \log Z}{\partial (-\beta)} =  \frac{N\epsilon}{1+e^{\beta \epsilon}}$$

$$f = \frac{\langle E \rangle}{N\epsilon} = \frac{1}{1+e^{\beta \epsilon}}$$

- We obtained the same expression as with NVE, in fewer steps!

## Free energy and macrostate probabilities

1. **Microstates:** The relative population of microstates is dictated by the ratio of Boltzmann weights, which depends on the energy difference $\Delta E$.

$$p_1 = \frac{e^{-\beta E_1}}{Z} = \frac{e^{-\beta E_1}}{e^{-\beta F}}$$

$${\frac{p_2}{p_1} = e^{-\beta (E_2-E_1)}}$$

2. **Macrostates:** The probability of a macrostate with energy $E_A$ is obtained by summing over all microstates with energy $E_A$, or simply by multiplying by $\Omega_A$. The latter is related to the entropy, which turns the numerator into the free energy of the macrostate $A$: $F_A = E_A-TS_A$.

$$p_A =\frac{\Omega (E_A)\, e^{-\beta E_A}}{Z} = \frac{e^{-\beta F_A}}{e^{-\beta F}}$$

- The relative population of macrostates is dictated by the ratio of the entropic factor times the Boltzmann weight, which depends on the free energy difference $\Delta F$.

$${\frac{p_B}{p_A} = e^{-\beta (F_B-F_A)}}$$

:::{important} **Log of macrostate probability is free energy**

- Free energy of a macrostate, or of a continuous coordinate $X$, with respect to some reference state:

$$F(X) = -k_BT \log p(X)+const$$

:::

```{code-cell} python
:tags: [hide-input]
# fig: nve_free_energy
x = np.linspace(-2, 2, 400)
F_x = 3 * (x**4 - 1.2 * x**2) + 2 + 0.5 * x      # a tilted double-well free energy profile, in units of kT

left, right = x < 0, x > 0                        # macrostates A and B, on either side of the barrier
F_A, F_B = F_x[left].min(), F_x[right].min()

P_x = np.exp(-F_x)                                # p(X) is proportional to exp(-F(X)/kT)
P_x /= np.trapezoid(P_x, x)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)

axes[0].plot(x, F_x, color='b', linewidth=2)
axes[0].fill_between(x[left], F_x[left], 5, color='red', alpha=0.3, label="macrostate A")
axes[0].fill_between(x[right], F_x[right], 5, color='green', alpha=0.3, label="macrostate B")
axes[0].axhline(F_A, color='red', linestyle='--', label=r'$F_A$')
axes[0].axhline(F_B, color='green', linestyle='--', label=r'$F_B$')
axes[0].annotate("", xy=(1.1, F_B), xytext=(1.1, F_A), arrowprops=dict(arrowstyle="<->", color='black', linewidth=1.5))
axes[0].text(1.15, (F_A + F_B) / 2, r'$\Delta F$', va='center', fontsize=12)
axes[0].set_xlabel("reaction coordinate $X$"); axes[0].set_ylabel(r"free energy $F(X)/k_BT$")
axes[0].set_title("Free energy profile of macrostates A and B")
axes[0].legend(frameon=False, loc='upper center')
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].set_xlim([-1.5, 1.5]); axes[0].set_ylim([0, 5])

axes[1].plot(x, P_x, color='black', linewidth=2, label=r'$p(X) \propto e^{-F(X)/k_BT}$')
axes[1].fill_between(x[left], P_x[left], 0, color='red', alpha=0.3, label="macrostate A")
axes[1].fill_between(x[right], P_x[right], 0, color='green', alpha=0.3, label="macrostate B")
axes[1].set_xlabel("reaction coordinate $X$"); axes[1].set_ylabel("probability $p(X)$")
axes[1].set_title("Probability distribution of macrostates A and B")
axes[1].legend(frameon=False)
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
```

:::{admonition} **Exercise**
:class: note

- Consider that state A has three energy levels, $0, \epsilon, 2\epsilon$, and state B has four energy levels, $0,  2\epsilon, 3\epsilon, 4\epsilon$.
- For state B all excited levels have a degeneracy of 10.
- Compute how the probability of state A vs B changes with temperature.

:::

## Energy fluctuations

- The log of the canonical partition function, $\log Z$, has some interesting mathematical properties: its first and second derivatives yield the average and the fluctuations of the energy.

$$p_i = \frac{e^{-\beta E_i}}{Z}, \quad Z = \sum_i e^{-\beta E_i}$$

- The ensemble average energy is the first derivative of the log of the partition function:

$$
\langle E \rangle = \sum_i p_i E_i = \frac{1}{Z} \sum_i E_i e^{-\beta E_i} = -\frac{1}{Z} \frac{\partial Z}{\partial \beta} = -\frac{\partial \log Z}{\partial \beta}
$$

- To quantify fluctuations we define the variance of the energy, $\langle (\Delta E)^2 \rangle = \langle E^2 \rangle - \langle E \rangle^2$, and show that it is equal to the second derivative of $\log Z$:

$$
\frac{\partial^2 \log Z}{\partial \beta^2} = \frac{1}{Z} \sum_i E_i^2 e^{-\beta E_i} - \left(\frac{1}{Z} \sum_i E_i e^{-\beta E_i} \right)^2 = \langle E^2 \rangle - \langle E \rangle^2
$$

- Since $\beta = \frac{1}{k_B T}$, we can use the chain rule to express this in terms of temperature, where in the last step we use the definition of the heat capacity, $C_V = \frac{d\langle E\rangle}{dT}$:

$$
\langle (\Delta E)^2 \rangle = -\frac{\partial \langle E \rangle}{\partial \beta} = k_B T^2 \frac{\partial \langle E \rangle}{\partial T} = k_B T^2C_V
$$

:::{important} **Moments of Energy in the NVT ensemble**

$$
\langle E\rangle  = -\frac{\partial \log Z}{\partial \beta}
$$

$$
  \sigma_E^2 = \langle E^2 \rangle - \langle E \rangle^2 = \frac{\partial^2 \log Z}{\partial \beta^2}
$$

:::

:::{important} **Fluctuation-Response Theorem**

$$\langle (\Delta E)^2 \rangle = k_B T^2 C_V $$

:::

Both identities are easy to check numerically. For the three spins of the example above, compare the moments computed from the microstate probabilities with finite-difference derivatives of $\log Z$:

```{code-cell} python
:tags: [hide-input]
eps = 1.0
E_i = eps * np.array([0, 1, 1, 1, 2, 2, 2, 3])        # energies of the 8 microstates of three spins

def logZ(beta):
    return np.log(np.sum(np.exp(-beta * E_i)))

beta, h = 1.0, 1e-4
p_i = np.exp(-beta * E_i) / np.exp(logZ(beta))        # Boltzmann probabilities of the microstates

E_avg = np.sum(p_i * E_i)
E_var = np.sum(p_i * E_i**2) - E_avg**2
dlogZ  = (logZ(beta + h) - logZ(beta - h)) / (2 * h)
d2logZ = (logZ(beta + h) - 2 * logZ(beta) + logZ(beta - h)) / h**2

print(f"<E>    from the ensemble: {E_avg:.5f}    from -dlogZ/dbeta:    {-dlogZ:.5f}")
print(f"var(E) from the ensemble: {E_var:.5f}    from d2logZ/dbeta2:   {d2logZ:.5f}")
```

- The probability distribution of the energy, $p(E)$, follows a **Gaussian distribution** in equilibrium:

  $$
  p(E) \propto \exp\left(-\frac{(E - \langle E \rangle)^2}{2 k_B T^2 C_V} \right)
  $$

- Relative energy fluctuations decrease with $N$. In the thermodynamic limit $N\rightarrow \infty$, fluctuations become negligible, justifying **ensemble equivalence**.

  $$
  \frac{\sigma_E}{\langle E \rangle} \sim \frac{C_V^{1/2}}{\langle E \rangle} \sim O(N^{-1/2})
  $$

## Statistical nature of irreversibility

- From the perspective of the **NVE ensemble**, we can state that if the number of accessible microstates increases upon the removal of a constraint, then reinstating the constraint will not spontaneously reduce it. This reflects the fundamental irreversibility of spontaneous processes in an isolated system:

$$
\Delta S =  k_B\log \frac{\Omega_{B}}{\Omega_{A}} \geq 0.
$$

- A similar conclusion holds in the **NVT ensemble**: under constant temperature, the number of thermally accessible microstates, represented by the partition function $Z$, increases during a spontaneous process when a system is in contact with a heat bath.

  $$
  -\beta \Delta F = \log \frac{Z_{B}}{Z_{A}} \geq 0.
  $$

- This formulation underscores the irreversibility of thermodynamic processes and highlights the natural tendency of a system to evolve towards configurations with higher entropy (in the microcanonical ensemble) or lower free energy (in the canonical ensemble).

## Takeaways

- In an isolated system every microstate of a given energy is equally likely, $p_i = 1/\Omega$, and the entropy counts them: $S = k_B \log \Omega$. The count grows exponentially with system size.
- Two systems that exchange energy settle at the partitioning with the most microstates, which is where $\frac{d\log\Omega}{dE}$ is the same in both. That common slope is $\beta = 1/k_BT$: temperature is what is equal at equilibrium.
- A small system in contact with a large reservoir has microstate probabilities $p_i = e^{-\beta E_i}/Z$. The reservoir enters only through its temperature.
- The partition function carries the thermodynamics: $F = -k_BT\log Z$, $\langle E \rangle = -\partial_\beta \log Z$, $\sigma_E^2 = \partial^2_\beta \log Z = k_BT^2C_V$, and for a macrostate or coordinate $F(X) = -k_BT\log p(X)$.
- Relative energy fluctuations vanish as $N^{-1/2}$, so for large systems the NVE and NVT ensembles give the same thermodynamics.

## Problems

### Problem 1 Schottky defects

Schottky defects are vacancies in a lattice of atoms. Creating a single vacancy costs an energy $\epsilon$. Consider a lattice with $N$ atoms and $n$ vacancies. In this model the total energy is solely a function of defects: $E=n\epsilon$

- Write down the number of states and compute the entropy via the Boltzmann formula. Plot the number of states as a function of energy. You can use the log of the number of states for plotting.

- Compute how the temperature would affect the fraction of vacancies on the lattice. Plot the fraction of vacancies as a function of temperature.

- How would the total energy depend on temperature $T$? Derive an expression for the high temperature limit ($\frac{\epsilon}{k_B T} \gg 1$).

- Plot the total energy as a function of temperature, $E(T)$

### Problem 2 Lattice gas

Consider $N$ particles distributed among $V$ cells (with $N\ll V$). This is a lattice model of a dilute gas. Suppose that each cell may be either empty or occupied by a single particle. The number of microscopic states of this system will be given by:

$$\Omega (N, V) = \frac{V!}{N! (V-N)!}$$

- Obtain an expression for the entropy per particle $s(v)=\frac{1}{N} \cdot S(N,V)$ where $v=\frac{V}{N}$.
- From this simple fundamental equation, obtain an expression for the equation of state $p/T$.
- Write an expansion of $p/T$ in terms of the density $1/v$. Show that the first term gives the Boyle law of ideal gases.
- Sketch a graph of $\mu/T$, where $\mu(\rho)$ is the chemical potential as a function of density. Comment on the $\rho\rightarrow 0$ and $\rho\rightarrow 1$ limits.

### Problem 3 Polymer Elasticity

> Solve problem 2.7 from the book.

### Problem 4

Consider a system of $N$ classical and non-interacting particles in contact with a thermal reservoir at a temperature $T$. Each particle can be in three states with energy $0$, $\epsilon$ or $3\epsilon$, where $\epsilon>0$.

- Obtain an expression for $Z$, then compute the average and the fluctuation of the energy.

- Plot the heat capacity as a function of temperature, $C_v(T)$

- Plot the average energy as a function of temperature, $U(T)$

- Plot the entropy as a function of temperature, $S(T)$.

### Problem 5

Consider $N$ lattice sites which have quantum spins $s=1$ (not to be confused with entropy) with a magnetic moment $\mu$. The spins are subject to a uniform magnetic field in the z direction, $B=B_z$, making the energy of each spin $-\mu B m$, where $m$ is the magnetic quantum number that takes on three possible values $m=0, \pm 1$.

- Compute the entropy $S$ and the magnetization of the system $M$

- Plot the entropy as a function of temperature and study the limit of low temperatures, $S(T\rightarrow 0)$
