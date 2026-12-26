---
kernelspec:
  name: python3
  display_name: Python 3
---

# Using the Potentials: Response, Reactions and Coexistence

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/03_Potentials.html)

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

- Every thermodynamic potential has equal mixed second derivatives. These **Maxwell relations** turn quantities that are hard to measure, such as $(\partial S/\partial p)_T$, into ones that are easy, such as the thermal expansion.
- The **response functions** $C_V$, $C_p$, the isothermal compressibility $\kappa_T$ and the thermal expansion $\alpha$ are second derivatives of the free energies. They are not independent: $C_p - C_V = TV\alpha^2/\kappa_T$.
- The **Gibbs–Helmholtz relation** $\partial(G/T)/\partial T = -H/T^2$ gives the temperature dependence of a free energy from an enthalpy. With a heat capacity change it predicts that proteins unfold when heated *and* when cooled.
- The **chemical potential** of a solute in dilute solution is $\mu = \mu^\circ + RT\ln(c/c^\circ)$. A reaction runs while $\Delta G = \Delta G^\circ + RT\ln Q < 0$ and stops at $Q = K = e^{-\Delta G^\circ/RT}$, the minimum of $G$ over the extent of reaction.
- Two phases **coexist** when $T$, $p$ and $\mu$ are equal in both. The coexistence line obeys the **Clausius–Clapeyron** equation, and the **phase rule** $F = C - P + 2$ counts how many variables remain free.
- Where a free energy fails to be convex, the system splits into two phases, and the equilibrium free energy is the **convex envelope**: a common tangent bridging the two phases, equivalent to Maxwell's equal-area rule.

:::

### Does a protein unfold in the cold?

```{code-cell} python
:tags: [hide-input]
# fig: pot_stability
T = np.linspace(240, 370, 400)                         # K
Tm, dHm = 340.0, 400e3                                 # melting temperature (K) and unfolding enthalpy at Tm (J/mol)

def dG_unfold(T, dCp):
    """Free energy of unfolding with a constant heat capacity change dCp (J/(mol K))."""
    return dHm * (1 - T / Tm) + dCp * (T - Tm - T * np.log(T / Tm))

fig, ax = plt.subplots(figsize=(7.4, 3.9))
for dCp, col in [(0, GRAY), (6e3, TEAL), (12e3, CARDINAL)]:
    ax.plot(T - 273.15, dG_unfold(T, dCp) / 1e3, color=col, lw=2.6 if dCp else 1.8, ls="--" if dCp == 0 else "-")
ax.axhline(0, color="k", lw=0.8)
ax.axhspan(-40, 0, color=ORANGE, alpha=0.07, lw=0)
ax.text(41, 33, r"$\Delta C_p = 0$", color="black", fontsize=12.5)
ax.text(-25, 9, r"$\Delta C_p = 6$ kJ/(mol K)", color=TEAL, fontsize=12.5)
ax.text(30, -14, "12 kJ/(mol K)", color=CARDINAL, fontsize=12.5)
ax.text(70, 33, "folded is stable", fontsize=12.5); ax.text(8, -33, "unfolded is stable", color=ORANGE, fontsize=12.5)
ax.set_xlabel("temperature (°C)"); ax.set_ylabel(r"$\Delta G_{unfold}$ (kJ/mol)")
ax.set_xlim(-33, 97); ax.set_ylim(-40, 40)
plt.show()
```

Fig. The free energy of unfolding of a model protein ($T_m = 67$ °C, unfolding enthalpy 400 kJ/mol at $T_m$) against temperature, for three values of the heat capacity change on unfolding, $\Delta C_p$. Above zero the folded state is stable; below zero (orange) the unfolded state is. Typical small globular proteins have $\Delta C_p$ of a few to ten kJ/(mol K).

- **With $\Delta C_p = 0$ the curve is a straight line**, and the protein is folded at every temperature below $T_m$.
- **A positive $\Delta C_p$ bends the line into a dome.** The protein is most stable near room temperature and unfolds again in the cold, a phenomenon called **cold denaturation**. For the largest $\Delta C_p$ it happens above 0 °C.

The stability curve uses three results of this lecture, and the questions it raises organize the rest:

- **How are measurable quantities tied to the potentials?** Heat capacities and compressibilities are second derivatives of the free energies, and Maxwell relations connect them.
- **How does a free energy change with temperature?** Through the enthalpy and its own derivative, the heat capacity: the Gibbs–Helmholtz relation, which bends the curve.
- **What decides where a reaction or a transition stops?** The minimum of $G$: at $\Delta G = 0$ for folding as for any reaction, and at a common tangent for two coexisting phases.

### Maxwell relations and response functions

#### Maxwell relations

Each potential is a function of its natural variables, and its first derivatives are thermodynamic quantities: from $dF = -S\,dT - p\,dV$, $S = -(\partial F/\partial T)_V$ and $p = -(\partial F/\partial V)_T$. Second derivatives do not depend on the order of differentiation, so the cross derivatives of $S$ and $p$ must agree. The rules for moving partial derivatives around are collected in [Appendix A4](../appendix/a4_differentials.md).

:::{important} **Maxwell relations**

$$
\left(\frac{\partial S}{\partial V}\right)_T = \left(\frac{\partial p}{\partial T}\right)_V \qquad\qquad \left(\frac{\partial S}{\partial p}\right)_T = -\left(\frac{\partial V}{\partial T}\right)_p
$$

- The first comes from $F(T, V)$, the second from $G(T, p)$. $E$ and $H$ give two more, with $S$ held fixed.
- Each turns a derivative of the entropy, which no instrument reads, into a derivative of the equation of state, which a thermometer and a pressure gauge do.
- To find one, write the differential of the potential whose natural variables are the two being held fixed or varied, and equate the cross derivatives.
:::

:::{note} **Example: does compressing water lower its entropy?**

How does the entropy of water change when it is compressed at constant temperature? Water at 25 °C has a molar volume of 18.07 cm$^3$/mol and a thermal expansion $\alpha = (1/V)(\partial V/\partial T)_p = 2.57\times 10^{-4}$ K$^{-1}$.

**Solution.** By the second Maxwell relation, $(\partial S/\partial p)_T = -(\partial V/\partial T)_p = -V\alpha$. For a compression by 100 bar:

$$
\Delta S = -V\alpha\,\Delta p = -(18.07\times 10^{-6})(2.57\times 10^{-4})(1.0\times 10^{7}) = -0.046\ \text{J/(mol K)}
$$

Compression lowers the entropy because water, like most liquids, expands on heating. Below 4 °C water has $\alpha < 0$, and there compression *raises* its entropy, a hint of the open, ordered hydrogen-bond network that makes ice float.
:::

#### Response functions

The quantities measured in the laboratory are mostly responses: how much heat raises the temperature by a degree, how much the volume shrinks under pressure, how much it grows on heating.

:::{important} **Response functions**

$$
C_V = T\left(\frac{\partial S}{\partial T}\right)_V, \quad C_p = T\left(\frac{\partial S}{\partial T}\right)_p, \quad \kappa_T = -\frac{1}{V}\left(\frac{\partial V}{\partial p}\right)_T, \quad \alpha = \frac{1}{V}\left(\frac{\partial V}{\partial T}\right)_p
$$

$$
C_p - C_V = \frac{TV\alpha^2}{\kappa_T} \;\geq\; 0
$$

- $C_V = -T(\partial^2F/\partial T^2)_V$ and $C_p = -T(\partial^2G/\partial T^2)_p$: heat capacities are curvatures of the free energies. Stability (Lecture 2.2) makes them, and $\kappa_T$, positive.
- At constant pressure part of the heat goes into expansion work, so $C_p > C_V$. For an ideal gas the difference is $nR$.
- Statistical mechanics will read each response as a fluctuation: $C_V$ measures energy fluctuations, $\kappa_T$ density fluctuations (Module 3).
:::

:::{tip} **Going further: deriving $C_p - C_V$**
:class: dropdown

Treat $S$ as a function of $T$ and $V$, and let $V$ follow $T$ at constant pressure:

$$
\left(\frac{\partial S}{\partial T}\right)_p = \left(\frac{\partial S}{\partial T}\right)_V + \left(\frac{\partial S}{\partial V}\right)_T\left(\frac{\partial V}{\partial T}\right)_p
$$

Multiply by $T$, use the first Maxwell relation for $(\partial S/\partial V)_T = (\partial p/\partial T)_V$, and the cyclic rule $(\partial p/\partial T)_V = -(\partial V/\partial T)_p/(\partial V/\partial p)_T = \alpha/\kappa_T$. With $(\partial V/\partial T)_p = V\alpha$ this gives $C_p - C_V = TV\alpha^2/\kappa_T$. Every relation among response functions comes out of the same three moves: chain rule, Maxwell relation, cyclic rule.
:::

:::{note} **Example: $C_p - C_V$ for water and for a gas**

Water at 25 °C has $\alpha = 2.57\times 10^{-4}$ K$^{-1}$, $\kappa_T = 4.52\times 10^{-10}$ Pa$^{-1}$ and $V = 18.07$ cm$^3$/mol. How different are its two heat capacities? Compare with an ideal gas.

**Solution.**

$$
C_p - C_V = \frac{(298)(18.07\times 10^{-6})(2.57\times 10^{-4})^2}{4.52\times 10^{-10}} = 0.79\ \text{J/(mol K)}
$$

against $C_p = 75.3$ J/(mol K): one percent. For an ideal gas $\alpha = 1/T$ and $\kappa_T = 1/p$, so $C_p - C_V = TV p/T^2 = pV/T = R$ per mole, 8.31 J/(mol K), a third of the heat capacity of a diatomic gas. Liquids and solids barely expand, so for them $C_p \approx C_V$; for gases the distinction matters.
:::

#### Temperature dependence of free energies

Biochemistry measures free energies at one temperature and needs them at another. The $T$ derivative of $G/T$ removes the entropy and leaves the enthalpy, which a calorimeter measures.

:::{important} **Gibbs–Helmholtz relation**

$$
\left(\frac{\partial (G/T)}{\partial T}\right)_p = -\frac{H}{T^2}, \qquad\qquad \left(\frac{\partial \Delta H}{\partial T}\right)_p = \Delta C_p
$$

- It follows from $(\partial G/\partial T)_p = -S$ and $G = H - TS$. It holds for differences too: $\Delta G$ and $\Delta H$ of a reaction or a transition.
- With $\Delta H$ itself changing at the rate $\Delta C_p$, integrating from a reference temperature $T_m$ where $\Delta G = 0$ gives
  $\Delta G(T) = \Delta H_m\left(1 - T/T_m\right) + \Delta C_p\left[T - T_m - T\ln(T/T_m)\right]$, the stability curve of the opening figure.
- For a protein $\Delta C_p > 0$ comes mostly from hydrophobic groups exposed to water on unfolding.
:::

### Chemical potential and chemical equilibrium

#### Chemical potential in mixtures

For a mixture, each species has its own chemical potential, the free energy of adding one more molecule of it at fixed $T$, $p$ and amounts of everything else. Lecture 2.2 found the pressure dependence for an ideal gas from Gibbs–Duhem; a dilute solute behaves the same way with concentration in place of pressure, because dilute solute molecules, like gas molecules, rarely meet each other.

:::{important} **Chemical potential of a dilute species**

$$
\mu_i = \left(\frac{\partial G}{\partial N_i}\right)_{T, p, N_{j \neq i}} = \mu_i^\circ(T) + RT\ln\frac{c_i}{c^\circ}, \qquad G = \sum_i N_i\,\mu_i
$$

- $\mu_i^\circ$: the **standard chemical potential**, at the standard concentration $c^\circ = 1$ M (or $p^\circ = 1$ bar for a gas). It contains the molecule's interactions with the solvent.
- The logarithm is the entropy of dilution: spreading the same molecules into more volume.
- Outside the dilute limit, $c_i$ is replaced by the **activity** $a_i = \gamma_ic_i$; the activity coefficient $\gamma_i$ carries the interactions between solute molecules.
:::

#### Reaction equilibrium

A reaction $\sum_i\nu_iA_i = 0$, with stoichiometric coefficients $\nu_i$ negative for reactants and positive for products, changes the amounts by $dN_i = \nu_i\,d\xi$, where $\xi$ is the **extent of reaction**. At fixed $T$ and $p$, $dG = \sum_i\mu_i\,dN_i = \left(\sum_i\nu_i\mu_i\right)d\xi$. The reaction proceeds while this lowers $G$ and stops at the minimum.

:::{important} **Reaction free energy and equilibrium constant**

$$
\Delta G = \left(\frac{\partial G}{\partial \xi}\right)_{T,p} = \Delta G^\circ + RT\ln Q, \qquad\qquad K = e^{-\Delta G^\circ/RT}
$$

- $\Delta G^\circ = \sum_i\nu_i\mu_i^\circ$: the standard reaction free energy. $Q = \prod_i(c_i/c^\circ)^{\nu_i}$: the reaction quotient of the current mixture.
- $\Delta G < 0$: the reaction runs forward. $\Delta G > 0$: backward. At equilibrium $\Delta G = 0$ and $Q = K$.
- $\Delta G^\circ$ fixes where equilibrium lies; $\Delta G$ is the driving force at the actual concentrations. They are different numbers, and the cell lives on the difference.
:::

The widget plots $G$ of a reacting mixture against the extent of reaction. Move the composition and watch the slope, then press *let it react*. For the association A + B ⇌ C, change the starting concentration at fixed $\Delta G^\circ$.

```{anywidget} ../widgets/reaction_free_energy.mjs
{"reaction": "iso", "dG0": -5, "xi": 0.15}
```

- **The minimum is never at an end.** Even with $\Delta G^\circ = -20$ kJ/mol some reactant remains: mixing products with reactants lowers $G$ below the straight line, so the curve always turns up near $\xi = 1$.
- **The slope is $\Delta G$, and it vanishes at the minimum.** The right panel is $RT\ln(Q/K)$: negative before equilibrium, positive after.
- **Association depends on concentration; isomerization does not.** At $\Delta G^\circ = -25$ kJ/mol, $K_d = 42$ µM: a 1 mM mixture is mostly bound, a 1 µM mixture mostly free. Binding curves (Lecture 3.5) are this equation.

:::{note} **Example: the free energy of ATP hydrolysis in a cell**

ATP + H$_2$O ⇌ ADP + P$_i$ has $\Delta G^{\circ\prime} = -30.5$ kJ/mol at pH 7 (water and H$^+$ are folded into the standard state). In a typical cell at 37 °C, [ATP] = 5 mM, [ADP] = 0.5 mM and [P$_i$] = 5 mM. Find $\Delta G$ in the cell and the ratio $Q/K$.

**Solution.**

$$
Q = \frac{[\text{ADP}][\text{P}_i]}{[\text{ATP}]} = \frac{(0.5\times 10^{-3})(5\times 10^{-3})}{5\times 10^{-3}} = 5\times 10^{-4}, \qquad \Delta G = -30.5 + (8.314\times 10^{-3})(310)\ln(5\times 10^{-4}) = -50\ \text{kJ/mol}
$$

The cell holds this reaction far from equilibrium: $K = e^{30.5/2.58} = 1.4\times 10^{5}$, while $Q = 5\times 10^{-4}$, so $Q/K = 4\times 10^{-9}$. That distance from equilibrium, maintained by metabolism, is the $-50$ kJ/mol that drives the kinesin of Lecture 2.2.
:::

#### Temperature dependence of K

Apply the Gibbs–Helmholtz relation to $\Delta G^\circ = -RT\ln K$.

:::{important} **Van 't Hoff equation**

$$
\frac{d\ln K}{d(1/T)} = -\frac{\Delta H^\circ}{R}
$$

- A plot of $\ln K$ against $1/T$ has slope $-\Delta H^\circ/R$. Exothermic reactions ($\Delta H^\circ < 0$) shift toward reactants on heating; endothermic ones toward products. This is Le Chatelier's principle made quantitative.
- A straight van 't Hoff plot means constant $\Delta H^\circ$; curvature means $\Delta C_p^\circ \neq 0$, as for protein folding.
- Lecture 3.5 uses it to extract binding and unfolding enthalpies from titrations.
:::

### Phase coexistence

#### Conditions of coexistence and the phase rule

Two phases of one substance, say liquid water and vapor, are two parts of one system that exchange energy, volume and molecules. By Lecture 2.2 they are in equilibrium when $T$, $p$ and $\mu$ are equal in both. For each phase $\mu$ is a function of $T$ and $p$ (Gibbs–Duhem), so coexistence is one equation, $\mu_\text{liq}(T, p) = \mu_\text{vap}(T, p)$, which leaves one free variable: a line in the $(T, p)$ plane.

:::{important} **Coexistence and the Gibbs phase rule**

$$
\mu_\alpha(T, p) = \mu_\beta(T, p) \qquad\qquad F = C - P + 2
$$

- Two phases of one component coexist along a line, $p_{coex}(T)$; three coexist only at a point, the **triple point**.
- $F$: the number of intensive variables that can be changed freely; $C$: the number of components; $P$: the number of phases.
- Water: one phase, $F = 2$ (a region); two phases, $F = 1$ (a line); ice, water and vapor, $F = 0$ (the triple point at 0.01 °C and 611 Pa).
:::

#### The Clausius–Clapeyron equation

Move along the coexistence line by $dT$ and $dp$. Both chemical potentials change, and they must change equally. With $d\mu = -s\,dT + v\,dp$ for each phase (per molecule or per mole), $-s_\alpha\,dT + v_\alpha\,dp = -s_\beta\,dT + v_\beta\,dp$.

:::{important} **Clausius–Clapeyron equation**

$$
\frac{dp_{coex}}{dT} = \frac{\Delta s}{\Delta v} = \frac{\Delta H}{T\,\Delta V}
$$

- $\Delta H = T\Delta S$: the latent heat of the transition, such as the 334 J/g that melted the ice of Lecture 2.1 at constant temperature.
- For evaporation, $\Delta V \approx V_\text{vap} = RT/p$, and with constant $\Delta H$: $\ln(p_2/p_1) = -\frac{\Delta H_{vap}}{R}\left(\frac{1}{T_2} - \frac{1}{T_1}\right)$.
- Ice is less dense than water, $\Delta V < 0$ on melting, so its melting line tilts backward: pressure lowers the melting point.
:::

:::{note} **Example: the vapor pressure of water at room temperature**

Water boils at 100 °C at 1 atm, with $\Delta H_{vap} = 40.7$ kJ/mol. Estimate its vapor pressure at 25 °C.

**Solution.**

$$
\ln\frac{p}{1\ \text{atm}} = -\frac{40.7\times 10^3}{8.314}\left(\frac{1}{298.15} - \frac{1}{373.15}\right) = -3.30, \qquad p = 0.037\ \text{atm} = 3.7\ \text{kPa}
$$

The measured value is 3.17 kPa. The estimate is high because $\Delta H_{vap}$ grows as the temperature falls (44.0 kJ/mol at 25 °C), which is the heat capacity difference between liquid and vapor at work again.
:::

#### When the free energy is not convex

Lecture 2.2 showed that a stable free energy is convex in its extensive variables ([Appendix A5](../appendix/a5_legendre.md)). Approximate theories do not always respect this. The van der Waals equation, $p = RT/(v - b) - a/v^2$, gives a Helmholtz free energy per mole $f(v)$ with a concave stretch below the critical temperature, where the isotherm $p(v)$ rises with volume and $\kappa_T < 0$. A uniform fluid there is unstable: it lowers its free energy by splitting into a dense liquid and a dilute gas.

```{code-cell} python
:tags: [hide-input]
# fig: pot_vdw
from scipy.optimize import fsolve

Tr = 0.9                                               # reduced temperature T/Tc
p_vdw = lambda v: 8 * Tr / (3 * v - 1) - 3 / v**2      # reduced van der Waals isotherm, p/pc against v/vc
f_vdw = lambda v: -(8 * Tr / 3) * np.log(3 * v - 1) - 3 / v   # free energy per molecule, up to a constant: p = -df/dv

def coexistence(x):
    vl, vg = x                                         # equal pressure (slope) and equal mu = f + p v (intercept)
    return [p_vdw(vl) - p_vdw(vg), (f_vdw(vl) + p_vdw(vl) * vl) - (f_vdw(vg) + p_vdw(vg) * vg)]

vl, vg = fsolve(coexistence, [0.6, 2.4])
ps = p_vdw(vl)
v = np.linspace(0.45, 4.5, 600)
print(f"T/Tc = {Tr}: liquid v/vc = {vl:.3f}, gas v/vc = {vg:.3f}, coexistence p/pc = {ps:.3f}")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
tilt = f_vdw(v) + ps * v - (f_vdw(vl) + ps * vl)       # f minus its common tangent
ax.plot(v, tilt, color=TEAL, lw=2.6)
ax.axhline(0, color=CARDINAL, lw=1.8)
ax.plot([vl, vg], [0, 0], "o", color=CARDINAL, ms=8)
inside = (v > vl) & (v < vg)
ax.fill_between(v[inside], 0, tilt[inside], color=ORANGE, alpha=0.2, lw=0)
ax.text(vl, -0.014, "liquid", color=CARDINAL, fontsize=12.5, ha="center")
ax.text(vg, -0.014, "gas", color=CARDINAL, fontsize=12.5, ha="center")
ax.text(1.3, 0.09, "uniform fluid: above\nthe common tangent", color=ORANGE, fontsize=12)
ax.set_xlim(0.4, 4.5); ax.set_ylim(-0.025, 0.12)
ax.set_xlabel(r"volume per molecule, $v/v_c$"); ax.set_ylabel(r"$f$ minus the common tangent")

bx.plot(v, p_vdw(v), color=TEAL, lw=2.6)
bx.fill_between(v[inside], ps, p_vdw(v[inside]), color=ORANGE, alpha=0.25, lw=0)
bx.plot([vl, vg], [ps, ps], color=CARDINAL, lw=2.2)
bx.text(2.6, ps + 0.05, "equal areas", color=ORANGE, fontsize=12.5)
bx.text(1.6, 0.3, f"$p_{{coex}} = {ps:.3f}\\,p_c$", color=CARDINAL, fontsize=12.5)
bx.set_xlim(0.4, 4.5); bx.set_ylim(0.2, 1.3)
bx.set_xlabel(r"volume per molecule, $v/v_c$"); bx.set_ylabel(r"pressure, $p/p_c$")
plt.show()
```

Fig. The van der Waals fluid at $T = 0.9\,T_c$, in reduced units. Left: the free energy per molecule with its common tangent subtracted (teal); the tangent itself is the red line at zero, touching the curve at the coexisting liquid and gas (red points). Right: the isotherm (teal) and the coexistence pressure (red), drawn so that the two shaded lobes have equal areas.

- **Between the two touching points, two phases beat one.** A mixture of liquid and gas has a free energy on the straight segment, below the uniform fluid (orange). The equilibrium free energy is the **convex envelope** of $f$.
- **The common tangent is the same condition as equal $p$ and $\mu$.** Equal slopes of $f(v)$ mean equal pressures; equal intercepts mean equal $\mu = f + pv$. On the isotherm the same statement becomes Maxwell's equal-area rule.

:::{important} **Common tangent construction**

$$
f'(v_l) = f'(v_g) = -p_{coex}, \qquad f(v_l) + p_{coex}v_l = f(v_g) + p_{coex}v_g = \mu_{coex}
$$

- Where $f$ is not convex, the system separates into the two phases at the touching points, $v_l$ and $v_g$. The equilibrium free energy is the straight segment between them.
- The **lever rule** gives the amounts: at overall volume $v$, the fraction in the gas is $(v - v_l)/(v_g - v_l)$.
- The same construction gives liquid-liquid phase separation in polymer solutions and biomolecular condensates (Lecture 4.6), with composition in place of volume.
:::

### Toward statistical mechanics

Thermodynamics has now given everything it can without molecules: the potentials, the conditions of equilibrium and stability, and relations among measurable quantities. What it cannot give is the potentials themselves. Module 3 computes them from molecular properties:

- **Entropy is counted**, $S = k_B\ln\Omega$, and the entropy maximum of Lecture 2.2 becomes the most probable macrostate (Lecture 3.1).
- **Free energies come from partition functions**, $F = -k_BT\ln Z$, and the standard chemical potential $\mu^\circ$ and the equilibrium constant $K$ become ratios of molecular partition functions (Lecture 3.3).
- **Response functions become fluctuations**, $C_V = \langle\delta E^2\rangle/k_BT^2$ and $\kappa_T \propto \langle\delta N^2\rangle$: the positivity required by stability is the positivity of a variance.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Maxwell relations
  - $\left(\dfrac{\partial S}{\partial V}\right)_T = \left(\dfrac{\partial p}{\partial T}\right)_V, \;\; \left(\dfrac{\partial S}{\partial p}\right)_T = -\left(\dfrac{\partial V}{\partial T}\right)_p$
  - entropy derivatives from the equation of state
* - response functions
  - $C_p - C_V = \dfrac{TV\alpha^2}{\kappa_T}$
  - curvatures of the free energies, tied to each other
* - Gibbs–Helmholtz
  - $\left(\dfrac{\partial (G/T)}{\partial T}\right)_p = -\dfrac{H}{T^2}$
  - free energies at other temperatures; cold denaturation
* - chemical potential
  - $\mu_i = \mu_i^\circ + RT\ln(c_i/c^\circ)$
  - the free energy of one more molecule; dilution adds a logarithm
* - reaction equilibrium
  - $\Delta G = \Delta G^\circ + RT\ln Q, \;\; K = e^{-\Delta G^\circ/RT}$
  - runs while $\Delta G < 0$; stops at the minimum of $G$, $Q = K$
* - van 't Hoff
  - $\dfrac{d\ln K}{d(1/T)} = -\dfrac{\Delta H^\circ}{R}$
  - $K$ shifts with temperature according to the reaction enthalpy
* - coexistence and phase rule
  - $\mu_\alpha = \mu_\beta, \;\; F = C - P + 2$
  - two phases on a line, three at a point
* - Clausius–Clapeyron
  - $\dfrac{dp_{coex}}{dT} = \dfrac{\Delta H}{T\,\Delta V}$
  - the slope of a coexistence line from the latent heat
* - common tangent
  - $f'(v_l) = f'(v_g), \;\; \mu(v_l) = \mu(v_g)$
  - a non-convex free energy is replaced by its convex envelope
:::

Module 3 derives the potentials of this module from molecular properties, starting with the counting of microstates in the microcanonical ensemble.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: How energy depends on volume

(a) Starting from the Gibbs relation $dE = T\,dS - p\,dV$ and a Maxwell relation, show that $(\partial E/\partial V)_T = T(\partial p/\partial T)_V - p$. (b) Evaluate it for an ideal gas. (c) Evaluate it for the van der Waals gas, $p = nRT/(V - nb) - an^2/V^2$, and compare with the energy $E = \tfrac{3}{2}nRT - an^2/V$ used in Problem 4 of Lecture 2.1.

:::{admonition} **Solution**
:class: dropdown solution

(a) Divide the Gibbs relation by $dV$ at constant $T$: $(\partial E/\partial V)_T = T(\partial S/\partial V)_T - p$. The Maxwell relation from $F$ replaces $(\partial S/\partial V)_T$ by $(\partial p/\partial T)_V$.

(b) $p = nRT/V$, so $T(\partial p/\partial T)_V = nRT/V = p$ and $(\partial E/\partial V)_T = 0$: the energy of an ideal gas does not depend on its volume, which is why free expansion leaves its temperature unchanged.

(c) $T(\partial p/\partial T)_V = nRT/(V - nb)$, so $(\partial E/\partial V)_T = nRT/(V - nb) - p = an^2/V^2$. Integrating at constant $T$ gives $E = -an^2/V + g(T)$, consistent with the energy of Lecture 2.1, Problem 4. The equation of state alone fixes how the energy depends on volume; only the temperature part $g(T)$, a heat capacity, needs separate information.
:::

#### Problem 2: Boiling water on Mount Everest

The air pressure at the summit of Mount Everest is about 0.336 atm. Use the Clausius–Clapeyron equation with $\Delta H_{vap} = 40.7$ kJ/mol to find the boiling point of water there. Why do climbers find it hard to cook rice?

:::{admonition} **Solution**
:class: dropdown solution

Water boils when its vapor pressure equals the surrounding pressure. From the integrated equation with $T_1 = 373.15$ K at 1 atm:

$$
\frac{1}{T_2} = \frac{1}{T_1} - \frac{R}{\Delta H_{vap}}\ln\frac{p_2}{p_1} = \frac{1}{373.15} - \frac{8.314}{40700}\ln(0.336) = 2.903\times 10^{-3}\ \text{K}^{-1}
$$

$T_2 = 344.5$ K, about 71 °C. Cooking is a set of chemical reactions (starch gelatinization, protein denaturation) whose rates fall steeply with temperature, and the water cannot be made hotter than 71 °C without a pressure cooker.
:::

#### Problem 3: Dimerization depends on concentration

A protein forms dimers, $2M \rightleftharpoons D$, with $K = [D]/[M]^2 = 1.0\times 10^{6}$ M$^{-1}$ at 25 °C. (a) Find $\Delta G^\circ$. (b) Find the fraction of protein in dimers when the total protein concentration (counted as monomers, $c_t = [M] + 2[D]$) is 1 µM, and when it is 1 mM. (c) What is the dissociation constant, and what does it mean physically?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Delta G^\circ = -RT\ln K = -(8.314)(298.15)\ln(10^6) = -34.2$ kJ/mol.

(b) With $[D] = K[M]^2$, conservation reads $2K[M]^2 + [M] - c_t = 0$, so $[M] = \left(-1 + \sqrt{1 + 8Kc_t}\right)/(4K)$. For $c_t = 10^{-6}$ M: $8Kc_t = 8$, $[M] = 2/(4\times 10^6) = 5\times 10^{-7}$ M, so half of the protein is in dimers. For $c_t = 10^{-3}$ M: $\sqrt{8001} = 89.4$, $[M] = 2.2\times 10^{-5}$ M, and 97.8% is in dimers.

(c) $K_d = 1/K = 1$ µM. At a monomer concentration near $K_d$ the forward and backward tendencies balance; far above it the dimer dominates. Unlike an isomerization, the outcome depends on the concentration, because dimerization reduces the number of free particles and so costs translational entropy, $RT\ln(c/c^\circ)$ per molecule.
:::

#### Problem 4: The stability curve of a protein

A small protein unfolds with $\Delta H_m = 300$ kJ/mol at $T_m = 330$ K, and $\Delta C_p = 8.0$ kJ/(mol K). (a) Find $\Delta G_{unfold}$ at 25 °C. (b) At what temperature is the protein most stable, and how stable is it there? (c) Estimate the cold denaturation temperature.

:::{admonition} **Solution**
:class: dropdown solution

(a) From the Gibbs–Helmholtz result with $T = 298$ K:

$$
\Delta G = 300\left(1 - \tfrac{298}{330}\right) + 8.0\left[298 - 330 - 298\ln\tfrac{298}{330}\right] = 29.1 - 12.8 = 16.3\ \text{kJ/mol}
$$

(b) The maximum is where $\partial\Delta G/\partial T = -\Delta S = 0$. With $\Delta S(T) = \Delta H_m/T_m + \Delta C_p\ln(T/T_m)$, this gives $T_s = T_m\exp\left(-\Delta H_m/(T_m\Delta C_p)\right) = 330\,e^{-0.114} = 294.6$ K, about 21 °C, with $\Delta G = 16.4$ kJ/mol. The protein is marginally stable: 16 kJ/mol is about 6 $k_BT$ per molecule.

(c) Solving $\Delta G(T) = 0$ numerically below $T_s$ gives $T_c = 260$ K, about −13 °C, below freezing. Cold denaturation is usually seen only in supercooled water or with denaturant added, which lowers $\Delta G$ everywhere.
:::

#### Problem 5: A van 't Hoff analysis

The equilibrium constant of a binding reaction is $K = 10$ at 25 °C and $K = 2$ at 45 °C. Assuming constant $\Delta H^\circ$, find $\Delta H^\circ$, $\Delta G^\circ$ and $\Delta S^\circ$ at 25 °C, and interpret their signs.

:::{admonition} **Solution**
:class: dropdown solution

Integrate the van 't Hoff equation between the two temperatures:

$$
\Delta H^\circ = -R\,\frac{\ln(K_2/K_1)}{1/T_2 - 1/T_1} = -8.314\,\frac{\ln 0.2}{1/318.15 - 1/298.15} = -63.4\ \text{kJ/mol}
$$

$\Delta G^\circ = -RT\ln K = -5.7$ kJ/mol at 25 °C, and $\Delta S^\circ = (\Delta H^\circ - \Delta G^\circ)/T = -194$ J/(mol K). Binding is enthalpy driven: favorable contacts release heat, but the partners lose translational and rotational freedom, an entropic cost that cancels most of the gain. Heating weakens the binding, as an exothermic reaction must.
:::

#### Problem 6: Ice skating and the melting line

Ice has a density of 0.917 g/cm$^3$ and liquid water 1.000 g/cm$^3$ at 0 °C; the heat of fusion is 6.01 kJ/mol. (a) Use the Clausius–Clapeyron equation to find the slope $dT/dp$ of the melting line, in K per atm. (b) A skater of 70 kg stands on a blade with a contact area of about 10 mm$^2$. How much does the pressure lower the melting point? (c) Is pressure melting enough to explain why ice is slippery at −10 °C? What else might be going on?

#### Problem 7: Osmotic pressure

A dilute solution with solute concentration $c$ is separated from pure solvent by a membrane that only the solvent crosses. (a) Write the condition of equilibrium for the solvent on the two sides, using the Gibbs–Duhem result that the solvent's chemical potential is lowered by the solute, $\mu_s = \mu_s^* - RTc\,\bar{V}_s$ per mole, with $\bar{V}_s$ the solvent's molar volume. (b) Show that the extra pressure needed on the solution side is $\Pi = cRT$, the van 't Hoff law. (c) Cytoplasm is about 0.3 M in osmotically active particles at 37 °C. What is the osmotic pressure of a red blood cell placed in pure water, in atmospheres? Why does it burst?

#### Problem 8: Project: the van der Waals phase diagram

Extend the code of the van der Waals figure.

1. Repeat the common tangent calculation for reduced temperatures from 0.80 to 0.99, and plot the coexisting liquid and gas volumes against $T/T_c$ (the **binodal**). Add the **spinodal**, where $(\partial p/\partial v)_T = 0$.
2. Plot the coexistence pressure against temperature, and check it against the Clausius–Clapeyron equation, with the latent heat computed as $T\Delta s$ from the free energy.
3. Show that the two coexisting volumes approach each other as $(1 - T/T_c)^{1/2}$ near the critical point. Module 4 compares this exponent with experiment and finds that van der Waals, like every mean-field theory, gets it wrong.
4. Use the lever rule to compute what fraction of a sample at $v = 1.5\,v_c$ and $T = 0.9\,T_c$ is liquid.

:::{seealso}
- Lecture 3.3 derives the equilibrium constant as a ratio of molecular partition functions, $K_c = \prod_i(z_i/V)^{\nu_i}e^{-\Delta E_0/k_BT}$, and Lecture 3.5 applies chemical potentials to ligand binding.
- Lecture 4.6 uses the common tangent construction for biomolecular condensates, with the Flory–Huggins widget.
:::
