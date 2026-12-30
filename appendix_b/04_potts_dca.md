---
kernelspec:
  name: python3
  display_name: Python 3
---

# B4. Protein Sequences: Potts Models and Direct Coupling Analysis

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/04_potts_dca.html)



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

- The sequences of a **protein family** are samples from an ensemble. Positions that are in contact in the folded structure must stay compatible, so the columns of the alignment are correlated.
- **Correlations are not contacts.** Mutual information between columns is spread along chains of contacts and is inflated by variable columns and by related sequences.
- The **Potts model** with fields $h_i(a)$ and couplings $J_{ij}(a, b)$ is the maximum entropy model that has the single-site and pair frequencies of the alignment. It is the Boltzmann machine of Appendix B3 with 21 states per position.
- The inverse problem is solved without the partition function: **mean-field DCA** inverts the correlation matrix, and the **pseudolikelihood** predicts each residue from all the others.
- The strength of the coupling between two positions, not their correlation, **predicts the contacts** of the three-dimensional structure.
- The model assigns an **energy** to every sequence. Energy differences estimate the effects of mutations, and the Boltzmann form has a reason: fixation of mutations in a population obeys detailed balance, with the **population size as inverse temperature**.

:::

### A protein family is a sample from an ensemble

Evolution has run the same experiment many times. A protein domain that folds and works is copied, mutated and selected in every lineage that carries it, and the survivors are sequences that differ at most positions and still adopt one fold. Sequence databases hold tens of thousands of such survivors for a typical domain. This lecture treats them the way [Appendix B3](03_boltzmann_machines.md) treated the configurations of ten spins: as samples from a Boltzmann distribution whose energy function is to be found.

The example is the Kunitz domain, the fold of bovine pancreatic trypsin inhibitor (BPTI). BPTI has 58 residues and three disulfide bonds. It was the first protein whose motion was simulated by molecular dynamics, in 1977 ([Lecture 5.4](../5_fluids/04_MD.md)), and its crystal structure is known to high resolution. The Pfam database lists the family as PF00014 and aligns its members to 53 positions.

```{code-cell} python
:tags: [hide-input]
from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from scipy.optimize import minimize

AA = "-ACDEFGHIKLMNPQRSTVWY"                               # state 0 is the gap, states 1 to 20 the amino acids
q = len(AA)
path = next((p for p in (Path("data/pf00014.npz"), Path("appendix_b/data/pf00014.npz")) if p.exists()), None)
if path is None:                                           # outside the course repository: fetch the file
    import urllib.request
    path, _ = urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/DPotoyan/Statmech4ChemBio/master/appendix_b/data/pf00014.npz")
data = np.load(path)
X, bpti, D = data["X"].astype(int), data["bpti"].astype(int), data["D"].astype(float)
M, L = X.shape
res = np.arange(L) + 4                                     # column k of the alignment is residue k + 4 of BPTI
col = lambda r: r - 4

identity = (X == bpti).mean(1)
print(f"{M} sequences of {L} positions, {q} states per position")
print("BPTI:", "".join(AA[a] for a in bpti))
print(f"identity to BPTI: median {np.median(identity):.2f}, "
      f"nine sequences in ten between {np.quantile(identity, 0.05):.2f} and {np.quantile(identity, 0.95):.2f}")
```

```{code-cell} python
:tags: [hide-input]
def one_hot(X):
    """Sequences as rows of zeros and ones: entry i*q + a is 1 if position i holds state a."""
    O = np.zeros((len(X), L * q), np.float32)
    O[np.arange(len(X))[:, None], np.arange(L) * q + X] = 1
    return O

O = one_hot(X)
# weight of a sequence: one over the number of sequences that agree with it at 80% of the positions or more
n_similar = np.concatenate([(O[a:a + 2000] @ O.T >= 0.8 * L).sum(1) for a in range(0, M, 2000)])
w = 1.0 / n_similar
M_eff = w.sum()
Ow = O * (w / M_eff).astype(np.float32)[:, None]

def frequencies(lam=0.0):
    """Weighted single-site and pair frequencies, mixed with a uniform distribution of weight lam (pseudocount)."""
    fi = (1 - lam) * Ow.sum(0).astype(float) + lam / q
    fij = (1 - lam) * (Ow.T @ O).astype(float) + lam / q**2
    for i in range(L):                                     # a position paired with itself
        fij[i * q:(i + 1) * q, i * q:(i + 1) * q] = np.diag(fi[i * q:(i + 1) * q])
    return fi, fij

fi, fij = frequencies()
entropy = -(fi * np.log(fi + 1e-300)).reshape(L, q).sum(1)
print(f"effective number of sequences M_eff = {M_eff:.0f}")
print("most conserved positions:", ", ".join(f"{AA[fi.reshape(L, q)[i].argmax()]}{res[i]}" for i in np.argsort(entropy)[:8]))
```

```{code-cell} python
:tags: [hide-input]
# fig: dca_family
# Twenty-four members of the Kunitz family, aligned, and the entropy of each column of the full alignment
groups = {"AVILMFWY": 1, "STNQ": 2, "KRH": 3, "DE": 4, "C": 5, "GP": 6}
group_of = np.zeros(q, int)
for letters, g in groups.items():
    for c in letters: group_of[AA.index(c)] = g
tints = ListedColormap(["#ffffff", "#f6dfc0", "#d5ebd8", "#cfe0f3", "#f6cfcf", "#f5e663", "#e3e3e3"])
rows = np.argsort(-identity)[np.linspace(0, M - 1, 24).astype(int)]

fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 6.6), height_ratios=[3.3, 1], sharex=True, layout="constrained")
a0.imshow(group_of[X[rows]], cmap=tints, vmin=0, vmax=6, aspect="auto", extent=[3.5, 3.5 + L, len(rows) - 0.5, -0.5])
for r, m in enumerate(rows):
    for k in range(L):
        a0.text(res[k], r, AA[X[m, k]], ha="center", va="center", fontsize=7.5, family="monospace")
a0.set(yticks=[0, len(rows) - 1], yticklabels=["BPTI", ""], ylabel="sequences")
a0.tick_params(length=0)
for sp in a0.spines.values(): sp.set_visible(False)
is_cys = fi.reshape(L, q).argmax(1) == AA.index("C")
a1.bar(res, entropy, color=np.where(is_cys, CARDINAL, TEAL), width=0.8)
a1.axhline(np.log(q), color=GRAY, ls="--", lw=1.2)
a1.text(56.4, np.log(q) - 0.08, r"$\ln 21$", ha="right", va="top")
a1.set(xlabel="position (residue number of BPTI)", ylabel="entropy $S_i$", xlim=(3.5, 56.5), ylim=(0, 3.3),
       xticks=range(5, 60, 5))
plt.show()
```

Fig. Top: 24 of the sequences of the Kunitz family, from BPTI itself (first row) to its most distant relatives. Colors mark hydrophobic (orange), polar (green), positive (blue) and negative (red) residues, cysteine (yellow), and glycine and proline (gray). Bottom: the entropy $S_i = -\sum_a f_i(a)\ln f_i(a)$ of each column of the full alignment, in red for the six columns where cysteine is the most common residue.

- **The sequences are far apart.** A typical member shares fewer than four residues in ten with BPTI. All of them fold into the same structure.
- **Some columns are conserved**: four of the six cysteines, the asparagine at position 43, a glycine and two phenylalanines. Their entropy is close to zero. The cysteines of the bond 14-38 are a little less conserved.
- **Most columns vary**, with entropies of 2 and more, near the maximum $\ln 21 = 3.04$. If the columns varied independently, there would be nothing more to learn.
- **They do not vary independently.** When a residue changes, its neighbors in the structure must accommodate it. The alignment stores this as correlations between columns.

The lecture answers three questions.

- **Which pairs of positions are in contact?** The alignment alone will locate them, with no structure as input.
- **Why do correlations between columns not answer this directly**, and what does?
- **What does the fitted model say about sequences**: the cost of a mutation, and the reason why a Boltzmann distribution describes evolution at all.

### Counting: frequencies and mutual information

A sequence is a configuration $\mathbf a = (a_1, \dots, a_L)$ of $L = 53$ variables. Each takes $q = 21$ values, the 20 amino acids and the gap. The alignment is a set of $M$ such configurations. As in Appendix B3, the data enter through their one-site and two-site statistics.

:::{important} **Statistics of an alignment**

$$
f_i(a) = \frac{1}{M_{\rm eff}}\sum_{m=1}^{M}w_m\,\delta\big(a_i^{(m)}, a\big)
$$

$$
f_{ij}(a, b) = \frac{1}{M_{\rm eff}}\sum_{m=1}^{M}w_m\,\delta\big(a_i^{(m)}, a\big)\,\delta\big(a_j^{(m)}, b\big)
$$

$$
\mathrm{MI}_{ij} = \sum_{a, b}f_{ij}(a, b)\,\ln\frac{f_{ij}(a, b)}{f_i(a)\,f_j(b)}
$$

- $f_i(a)$: the frequency of amino acid $a$ in column $i$. $f_{ij}(a, b)$: the frequency of the pair $a$, $b$ in columns $i$ and $j$.
- $w_m$: the weight of sequence $m$, and $M_{\rm eff} = \sum_mw_m$ the effective number of sequences.
- $\mathrm{MI}_{ij}$: the **mutual information** of two columns, the relative entropy $D(f_{ij}\,\|\,f_if_j)$ of [Lecture 1.4](../1_stats/Entropy.md). It is zero when the columns are independent.
- $C_{ij}(a, b) = f_{ij}(a, b) - f_i(a)f_j(b)$: the connected correlation, the analog of $\langle s_is_j\rangle - \langle s_i\rangle\langle s_j\rangle$.

:::

#### Sequences are not independent samples

The configurations of Appendix B3 were drawn independently. Sequences are not. They descend from common ancestors, and the databases hold many copies of well-studied organisms and few of others. Two corrections are standard.

- **Weights.** A sequence that has $n_m$ sequences within 80% identity, itself included, gets the weight $w_m = 1/n_m$. A cluster of close relatives then counts as one sequence. Here the weights reduce the 30 602 sequences to $M_{\rm eff}$ of about 12 600.
- **Pseudocounts.** Most of the $21^2 = 441$ amino acid pairs of two columns never occur in the alignment. A frequency of zero is an infinite energy in a model. The frequencies are therefore mixed with a uniform distribution: $f_i(a) \to (1 - \lambda)f_i(a) + \lambda/q$, and $f_{ij}(a, b) \to (1 - \lambda)f_{ij}(a, b) + \lambda/q^2$.

:::{tip} **Going further: the pseudocount is a prior**
:class: dropdown

**Step 1: the likelihood of one column.** If the residues of a column are $M$ independent draws from unknown probabilities $p_a$, the probability of the counts $n_a$ is multinomial, as in [Lecture 1.1](../1_stats/Probabilities_Counting.md):

$$
P(n\mid p) \propto \prod_ap_a^{\,n_a}
$$

**Step 2: a prior of the same form.** Take the prior $P(p) \propto \prod_ap_a^{\,\alpha - 1}$ on the probabilities, a Dirichlet distribution. By Bayes' theorem ([Appendix B1](01_bayes_maxent.md)) the posterior has the same form with shifted exponents:

$$
P(p\mid n) \propto \prod_ap_a^{\,n_a + \alpha - 1}
$$

**Step 3: the posterior mean.** For a distribution of this form the mean of $p_a$ is its exponent plus one, divided by the sum of these over all states:

$$
\langle p_a\rangle = \frac{n_a + \alpha}{M + q\alpha} = (1 - \lambda)\,\frac{n_a}{M} + \frac{\lambda}{q}
\qquad
\lambda = \frac{q\alpha}{M + q\alpha}
$$

- The pseudocount acts as $\alpha$ observations of every amino acid, made before the alignment was read. This is the conjugate prior of Appendix B1 for a variable with $q$ states.
- With $\alpha = 1$ and $M_{\rm eff} = 12\,600$ the mixing weight is $\lambda = 0.002$. This is the size that a prior belief would justify.
- Mean-field DCA uses $\lambda = 0.5$, far more. There the pseudocount is not a belief. It keeps the correlation matrix invertible (Problem 4).

:::

:::{note} **Example: the mutual information of a disulfide bond**

Residues 14 and 38 of BPTI form a disulfide bond. In the weighted alignment 85.0% of the sequences have cysteine at both positions, 13.1% at neither, 0.7% only at position 14 and 1.1% only at position 38. Treat each column as a variable with two states, cysteine or not, and find the mutual information.

**Solution.** The single-column frequencies of cysteine are $0.850 + 0.007 = 0.857$ and $0.850 + 0.011 = 0.861$. If the columns were independent, both would be cysteine in $0.857 \times 0.861 = 73.8\%$ of the sequences and neither in $0.143 \times 0.139 = 2.0\%$. The four terms of the sum are

$$
\begin{aligned}
\mathrm{MI} = {} & 0.850\ln\frac{0.850}{0.738} + 0.131\ln\frac{0.131}{0.020} \\
& + 0.007\ln\frac{0.007}{0.119} + 0.011\ln\frac{0.011}{0.123}
\end{aligned}
$$

$$
\mathrm{MI} = 0.120 + 0.246 - 0.020 - 0.027 = 0.32
$$

The largest term comes from the sequences that have lost both cysteines. A family member can do without this disulfide bond, but not with half of it: an unpaired cysteine is rare. The maximum for two such columns would be the entropy of one of them, $-0.857\ln0.857 - 0.143\ln0.143 = 0.41$.
:::

```{code-cell} python
:tags: [hide-input]
def mutual_information(fi, fij):
    P = fij.reshape(L, q, L, q).transpose(0, 2, 1, 3)                    # P[i, j, a, b]
    f = fi.reshape(L, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * np.log(P / (f[:, None, :, None] * f[None, :, None, :])), 0.0)
    S = terms.sum((2, 3))
    np.fill_diagonal(S, 0)
    return S

# pairs at least five positions apart with known distance, and whether they are in contact in the crystal structure
iu = np.triu_indices(L, 5)
known = ~np.isnan(D[iu])
pair_i, pair_j = iu[0][known], iu[1][known]
in_contact = D[pair_i, pair_j] < 8.0

def ranked(S):
    """The pairs in the order of decreasing score, and whether each is a contact."""
    order = np.argsort(-S[pair_i, pair_j], kind="stable")
    return pair_i[order], pair_j[order], in_contact[order]

def precision(S, n):
    return ranked(S)[2][:n].mean()

S_mi = mutual_information(fi, fij)
c14, c38 = X[:, col(14)] == AA.index("C"), X[:, col(38)] == AA.index("C")
print("columns 14 and 38: both Cys %.3f, only 14 %.3f, only 38 %.3f, neither %.3f" % tuple(
    w[m].sum() / M_eff for m in (c14 & c38, c14 & ~c38, ~c14 & c38, ~c14 & ~c38)))
print(f"{in_contact.sum()} of the {len(in_contact)} pairs are in contact (heavy atoms within 8 A): {in_contact.mean():.2f}")
print("mutual information: contacts among the top 10, 30, 53 pairs:",
      ", ".join(f"{precision(S_mi, n):.2f}" for n in (10, 30, 53)))
```

```{code-cell} python
:tags: [hide-input]
# fig: dca_mi
# Mutual information of all pairs of columns, and its 53 largest values on the contact map of the crystal structure
def draw_map(a, S_above, S_below=None, n=53):
    """Contacts of the crystal structure in gray. Top n pairs of one score above the diagonal, of another below."""
    a.imshow(np.where(D < 8.0, 0.22, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=[3.5, 56.5, 3.5, 56.5])
    for S, above in ((S_above, True), (S_below, False)):
        if S is None: continue
        i, j, hit = (v[:n] for v in ranked(S))
        x, y = (res[i], res[j]) if above else (res[j], res[i])
        a.scatter(x[hit], y[hit], s=24, color=TEAL, zorder=3, lw=0)
        a.scatter(x[~hit], y[~hit], s=24, color=CARDINAL, zorder=3, lw=0)
    a.set(xlabel="residue", ylabel="residue", xticks=range(10, 60, 10), yticks=range(10, 60, 10))
    for sp in a.spines.values(): sp.set_visible(True)

white_teal = LinearSegmentedColormap.from_list("white_teal", ["white", TEAL])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
im = ax[0].imshow(S_mi, cmap=white_teal, origin="lower", extent=[3.5, 56.5, 3.5, 56.5], vmin=0)
ax[0].set(xlabel="residue", ylabel="residue", xticks=range(10, 60, 10), yticks=range(10, 60, 10))
for sp in ax[0].spines.values(): sp.set_visible(True)
fig.colorbar(im, ax=ax[0], shrink=0.85, label="mutual information")
draw_map(ax[1], S_mi)
plt.show()
```

Fig. Left: the mutual information of all pairs of columns. Right: the contact map of the crystal structure of BPTI (gray: two residues with heavy atoms within 8 Å), with the 53 pairs of largest mutual information among those at least five positions apart. Teal: the pair is a contact. Red: it is not.

- **Mutual information is spread over the matrix.** Most pairs of columns share some. The empty rows are conserved columns, which have no entropy to share.
- **The strongest pairs are contacts.** The first ten all are, with the disulfide bond 14-38 at the top. Of the 53 strongest pairs 44 are contacts, where a random pair has a chance of 0.28.
- **The errors are not random.** Five of the nine false pairs lie among residues 5 to 12, up to 15 Å apart. This is the dark block in the corner of the left panel. Sequences that lack the start of the domain have gaps in all of these columns at once, and a run of gaps is a correlation with no contact behind it.
- **Two of the three disulfide bonds are missed.** The pairs 5-55 and 30-51 rank near the bottom of all 1128 pairs, because their cysteines almost never change.

A small domain with a large alignment is a favorable case, and mutual information gets far here. In general a correlation between two columns can mislead for four reasons, and the rest of the lecture deals with them one at a time.

- **Indirect correlations.** If $i$ touches $k$ and $k$ touches $j$, then $i$ and $j$ are correlated without touching. This is the ring of Appendix B3.
- **Entropy.** Variable columns have larger mutual information with everything, and conserved columns have none, whatever their contacts.
- **Phylogeny and gaps.** Related sequences agree at all positions at once, and gaps come in runs. Both correlate columns for reasons that have nothing to do with structure. The weights reduce the first effect and do not remove it.
- **Finite sampling.** With 441 pair frequencies per pair of columns, even independent columns show a mutual information of about $(q - 1)^2/2M$ (Problem 2).

### The Potts model of a protein family

The first reason is the one that Appendix B3 dealt with. The remedy is the same: fit a model with direct couplings to the one-site and two-site statistics, and read the couplings in place of the correlations. For variables with $q$ states the Ising model becomes a **Potts model**.

:::{important} **The Potts model of a sequence family**

$$
P(\mathbf a) = \frac{1}{Z}\,e^{-E(\mathbf a)}
\qquad
E(\mathbf a) = -\sum_{i}h_i(a_i) - \sum_{i<j}J_{ij}(a_i, a_j)
$$

$$
P_i(a) = f_i(a) \qquad P_{ij}(a, b) = f_{ij}(a, b)
$$

- $h_i(a)$: the **field** at position $i$, the preference of that position for amino acid $a$.
- $J_{ij}(a, b)$: the **coupling**, a $21\times21$ table for every pair of positions. It is the gain when $a$ at position $i$ meets $b$ at position $j$.
- $E$: the energy of a sequence, in units where $k_BT = 1$. Low energy means a sequence that is typical of the family.
- Second line: the fitted model reproduces the one-site and two-site frequencies of the alignment. $P_i$ and $P_{ij}$ are the marginals of the model.

:::

- **It is the maximum entropy model** with these frequencies, and the maximum-likelihood model of this form. Both statements are the theorem of Appendix B1 for the exponential family with the quantities $\delta(a_i, a)$ and $\delta(a_i, a)\delta(a_j, b)$ in the exponent.
- **With $q = 2$ it is the Ising model** (Problem 1). The Potts model of statistical physics is the special case $J_{ij}(a, b) = J\,\delta_{ab}$ on a lattice.
- **Fields alone give a profile model**, $P(\mathbf a) = \prod_if_i(a_i)$, in which every position is independent. This is the null model against which the couplings are judged.
- **The partition function** is a sum over $21^{53} \approx 10^{70}$ sequences. No enumeration is possible here, so the methods of Appendix B3 that avoid $Z$ are needed.

:::{tip} **Going further: the Potts model from maximum entropy**
:class: dropdown

**Step 1: the problem.** Among all distributions $P(\mathbf a)$ over sequences, find the one with the largest entropy $S = -\sum_{\mathbf a}P\ln P$ that reproduces the measured frequencies:

$$
\sum_{\mathbf a}P(\mathbf a)\,\delta(a_i, a) = f_i(a)
\qquad
\sum_{\mathbf a}P(\mathbf a)\,\delta(a_i, a)\,\delta(a_j, b) = f_{ij}(a, b)
$$

**Step 2: Lagrange multipliers.** Give each constraint a multiplier, $h_i(a)$ for the first set and $J_{ij}(a, b)$ for the second, and $\mu$ for the normalization. Setting the derivative with respect to $P(\mathbf a)$ to zero:

$$
-\ln P(\mathbf a) - 1 + \mu + \sum_ih_i(a_i) + \sum_{i<j}J_{ij}(a_i, a_j) = 0
$$

The delta functions have picked out, for each position, the multiplier of the amino acid that the sequence $\mathbf a$ holds there.

**Step 3: solve.**

$$
P(\mathbf a) = \frac{1}{Z}\exp\Big[\sum_ih_i(a_i) + \sum_{i<j}J_{ij}(a_i, a_j)\Big]
$$

**Step 4: the same model from maximum likelihood.** The log-likelihood per sequence of this model is

$$
\ell = \sum_i\sum_ah_i(a)f_i(a) + \sum_{i<j}\sum_{a, b}J_{ij}(a, b)f_{ij}(a, b) - \ln Z
$$

Its derivatives are data frequencies minus model marginals, since derivatives of $\ln Z$ are averages:

$$
\frac{\partial\ell}{\partial h_i(a)} = f_i(a) - P_i(a)
\qquad
\frac{\partial\ell}{\partial J_{ij}(a, b)} = f_{ij}(a, b) - P_{ij}(a, b)
$$

- The multipliers of the maximum entropy problem are the parameters of the maximum-likelihood problem, and the constraints of the first are the stationarity conditions of the second.
- Maximizing $\ell$ minimizes the relative entropy $D(\hat q\,\|\,P)$ between the histogram of the alignment and the model, the rate function of Sanov's theorem in Appendix B1.
- The model makes no statement about triplets of positions. Whatever the alignment says about them beyond what pairs imply is left out.

:::

:::{tip} **Going further: the gauge freedom, and counting the parameters**
:class: dropdown

**Step 1: a change of the parameters that changes nothing.** Pick any functions $K_{ij}(a)$ and constants $c_i$, and set

$$
J_{ij}(a, b) \to J_{ij}(a, b) + K_{ij}(a) + K_{ji}(b)
$$

$$
h_i(a) \to h_i(a) - \sum_{j\neq i}K_{ij}(a) + c_i
$$

In the energy the added terms $\sum_{i<j}[K_{ij}(a_i) + K_{ji}(a_j)] = \sum_i\sum_{j\ne i}K_{ij}(a_i)$ cancel against the change of the fields, and the constants cancel against $Z$. The probability of every sequence is unchanged.

**Step 2: why.** The frequencies are not independent. They obey $\sum_af_i(a) = 1$ and $\sum_bf_{ij}(a, b) = f_i(a)$, so some constraints of the maximum entropy problem repeat others, and their multipliers are not determined. This is a **gauge freedom**, as for the potentials of electrodynamics.

**Step 3: count what is left.** Each position has $q - 1$ independent frequencies, and each pair $(q - 1)^2$ independent pair frequencies:

$$
N_{\rm par} = L\,(q - 1) + \frac{L(L - 1)}{2}\,(q - 1)^2
$$

**Step 4: two common choices.** A gauge is fixed by conditions on the parameters.

$$
\text{reference state: } J_{ij}(a, q) = J_{ij}(q, b) = 0,\quad h_i(q) = 0
$$

$$
\text{zero sum: } \sum_aJ_{ij}(a, b) = \sum_bJ_{ij}(a, b) = 0,\quad \sum_ah_i(a) = 0
$$

- In the reference-state gauge all energies are measured relative to one state, here the gap. This is the lattice gas form of [Lecture 4.1](../4_ising/00_phase_transitions.md).
- The zero-sum gauge is the Ising form: for $q = 2$ it gives $J_{ij}(a, b) = J_{ij}s_is_j$. Among all equivalent tables it has the smallest sum of squares $\sum_{a, b}J_{ij}(a, b)^2$. It puts as much as possible into the fields and leaves in the couplings only what the fields cannot express.
- Energies of sequences and their differences do not depend on the gauge. The size of a coupling table does, so a gauge must be chosen before couplings are compared (see below).

:::

:::{note} **Example: more parameters than data**

Count the parameters of the Potts model of the Kunitz family and compare with the size of the alignment.

**Solution.** With $L = 53$ and $q = 21$,

$$
N_{\rm par} = 53\times20 + \frac{53\times52}{2}\times20^2 = 1060 + 551\,200 = 552\,260
$$

The alignment holds about 12 600 effective sequences of 53 residues, which is $6.7\times10^5$ residues in all, about one per parameter. The 1060 fields are determined well, each by thousands of observations. A coupling table is not: its 400 entries are estimated from 12 600 pairs of residues, most of which fall on the few common pairs. The fit needs a prior on the couplings, a regularization, and the question to ask of it must be modest. Which pairs of positions are coupled is 1378 numbers, not 551 200.
:::

### Mean-field DCA: invert the correlation matrix

Appendix B3 gave two ways around the partition function. The first was mean-field inversion, $J_{ij} \approx -(C^{-1})_{ij}$. For the Potts model the statement is the same with a larger matrix. This is **mean-field direct coupling analysis** (DCA).

:::{important} **Mean-field DCA**

$$
J_{ij}(a, b) \approx -\big(C^{-1}\big)_{ij}(a, b)
\qquad
C_{ij}(a, b) = f_{ij}(a, b) - f_i(a)\,f_j(b)
$$

- $C$: the matrix of connected correlations, with rows and columns labeled by a position and an amino acid. One state of every position, here the gap, is left out. The matrix then has $53\times20 = 1060$ rows.
- $C^{-1}$: its inverse as one matrix, not block by block.
- The frequencies carry a pseudocount of $\lambda = 0.5$.

:::

- **One matrix inversion replaces the learning.** It takes a fraction of a second.
- **Inversion is what removes the indirect correlations.** For Gaussian variables the couplings are exactly minus the inverse of the covariance matrix ([Appendix A1](../appendix_a/a1_gaussian.md)). Mean-field DCA treats the zeros and ones of the alignment as if they were Gaussian.
- **Without the pseudocount there is no inverse.** A pair of amino acids that never occurs gives the model no way to tell a large negative coupling from a very large one.

:::{tip} **Going further: mean-field DCA from linear response**
:class: dropdown

**Step 1: the mean-field equations.** Replace the neighbors of position $i$ by their averages, as in [Lecture 4.4](../4_ising/03_MF.md). Position $i$ then sees the field $h_i(a) + \sum_{j\ne i}\sum_bJ_{ij}(a, b)f_j(b)$. In the reference-state gauge, with the reference state written as 0 and all sums over the other $q - 1$ states,

$$
\frac{f_i(a)}{f_i(0)} = \exp\Big[h_i(a) + \sum_{j\neq i}\sum_{b}J_{ij}(a, b)\,f_j(b)\Big]
$$

**Step 2: solve for the field.**

$$
h_i(a) = \ln\frac{f_i(a)}{f_i(0)} - \sum_{j\neq i}\sum_{b}J_{ij}(a, b)\,f_j(b)
$$

**Step 3: differentiate with respect to a frequency at another position**, $j \ne i$:

$$
\frac{\partial h_i(a)}{\partial f_j(b)} = -J_{ij}(a, b)
$$

**Step 4: use the exact response.** A second derivative of $\ln Z$ is a covariance, so the response of a frequency to a field is a connected correlation, as in Appendix B3:

$$
\frac{\partial f_i(a)}{\partial h_j(b)} = C_{ij}(a, b)
$$

The matrix of derivatives of the fields with respect to the frequencies is the inverse of this one, so $\partial h_i(a)/\partial f_j(b) = (C^{-1})_{ij}(a, b)$. Comparing with step 3:

$$
J_{ij}(a, b) = -\big(C^{-1}\big)_{ij}(a, b) \qquad i \neq j
$$

- The reference state must be left out. With all 21 states the rows of $C$ that belong to one position sum to zero, since $\sum_aC_{ij}(a, b) = 0$, and the matrix has no inverse.
- The approximation is the one of Lecture 4.4: correlations between the neighbors of a position are neglected when their field is computed. It is good for weak couplings and overestimates strong ones.

:::

```{code-cell} python
:tags: [hide-input]
def mean_field_dca(lam=0.5):
    """Couplings J[i, j, a, b] from the inverse of the correlation matrix, the gap as reference state."""
    fi, fij = frequencies(lam)
    C = fij - np.outer(fi, fi)
    keep = (np.arange(L * q) % q) > 0                                     # leave out the gap state of every position
    Jr = -np.linalg.inv(C[np.ix_(keep, keep)])
    J = np.zeros((L, L, q, q))
    J[:, :, 1:, 1:] = Jr.reshape(L, q - 1, L, q - 1).transpose(0, 2, 1, 3)
    return J

J_mf = mean_field_dca()
```

### Pseudolikelihood: predict each residue from the others

The second way around the partition function was the **pseudolikelihood**: predict each variable from all the others. Its normalization is a sum over the 21 states of one position, not over $21^{53}$ sequences.

:::{important} **Pseudolikelihood for the Potts model**

$$
P(a_i = a\mid \text{rest}) = \frac{e^{x_i(a)}}{\sum_ce^{x_i(c)}}
\qquad
x_i(a) = h_i(a) + \sum_{j\neq i}J_{ij}(a, a_j)
$$

$$
\ell_{\rm PL} = \frac{1}{M_{\rm eff}}\sum_mw_m\sum_i\ln P\big(a_i^{(m)}\mid \text{rest}\big) - \gamma\,\big(\|J\|^2 + \|h\|^2\big)
$$

- $x_i(a)$: the local field on state $a$ of position $i$, set by the residues at all other positions of the same sequence.
- First line: the conditional probability of one residue given the rest. It is a Boltzmann distribution over 21 states.
- $\ell_{\rm PL}$: the pseudolikelihood, to be maximized.
- $\|J\|^2$, $\|h\|^2$: the sums of the squares of all couplings and of all fields. $\gamma$: the strength of this regularization, here 0.01.

:::

- **Each position is a classification problem**: guess the residue from its 52 companions. In machine learning this model is called softmax regression.
- **The regularization is a Gaussian prior** on the parameters. It keeps the couplings of unseen pairs finite, and it fixes the gauge: of all equivalent tables the penalty selects the smallest, which is nearly the zero-sum gauge.
- **With enough data the maximum is at the true parameters**, as in Appendix B3. Nothing is assumed about the couplings being weak.
- **The fit is run for every position separately**, which gives two estimates of each table $J_{ij}$, one from predicting $i$ and one from predicting $j$. They are averaged.

:::{tip} **Going further: the gradient of the pseudolikelihood**
:class: dropdown

**Step 1: the conditional probability.** Fix all residues but the one at position $i$. The terms of the energy that contain $a_i$ are $-x_i(a_i)$. All other terms cancel between numerator and denominator:

$$
P(a_i = a\mid\text{rest}) = \frac{P(a_1, \dots, a, \dots, a_L)}{\sum_cP(a_1, \dots, c, \dots, a_L)} = \frac{e^{x_i(a)}}{\sum_ce^{x_i(c)}}
$$

**Step 2: the derivative of one term.** The logarithm is $x_i(a_i) - \ln\sum_ce^{x_i(c)}$. Its derivative with respect to $x_i(a)$ is

$$
\frac{\partial\ln P(a_i\mid\text{rest})}{\partial x_i(a)} = \delta(a_i, a) - P(a\mid\text{rest})
$$

the residue that is there minus the residue that the model expects.

**Step 3: the gradient.** Since $\partial x_i(a)/\partial J_{ij}(a, b) = \delta(a_j, b)$, the average over the alignment gives

$$
\frac{\partial\ell_{\rm PL}}{\partial J_{ij}(a, b)} = f_{ij}(a, b) - \big\langle P(a_i = a\mid\text{rest})\,\delta(a_j, b)\big\rangle_{\rm data} - 2\gamma J_{ij}(a, b)
$$

**Step 4: compare with the exact gradient**, $f_{ij}(a, b) - P_{ij}(a, b)$. The model average over all sequences is replaced by an average over the sequences of the alignment, in which only position $i$ is resampled.

- Every term is an average over the data. No sampling of the model is needed, and each evaluation costs one pass through the alignment.
- The objective is concave in the parameters, so the optimizer cannot get trapped.
- The task of predicting a hidden residue from the rest of the sequence is also how protein language models are trained. There the table of couplings is replaced by a deep network (last section).

:::

```{code-cell} python
:tags: [hide-input]
def pseudolikelihood_dca(gamma=0.01, n_steps=60):
    """Fields h[i, a] and couplings J[i, j, a, b] that maximize the regularized pseudolikelihood."""
    n = L * q
    off_diagonal = 1 - np.kron(np.eye(L, dtype=np.float32), np.ones((q, q), np.float32))
    w32 = (w / M_eff).astype(np.float32)

    def objective(theta):
        W = theta[:n * n].reshape(n, n).astype(np.float32) * off_diagonal      # W[j q + b, i q + a] = J_ij(a, b)
        h = theta[n * n:].astype(np.float32)
        x = (O @ W + h).reshape(M, L, q)                                        # local fields of every sequence
        x -= x.max(2, keepdims=True)
        P = np.exp(x)
        P /= P.sum(2, keepdims=True)                                            # conditional probabilities
        P = P.reshape(M, n)
        log_p = np.log(P[O > 0]).reshape(M, L).sum(1)
        value = -(w32 @ log_p) + gamma * (float((W**2).sum()) + float((h**2).sum()))
        R = P - O                                                               # expected minus observed
        grad_W = (Ow.T @ R) * off_diagonal + 2 * gamma * W
        grad_h = w32 @ R + 2 * gamma * h
        return float(value), np.concatenate([grad_W.ravel(), grad_h]).astype(float)

    fit = minimize(objective, np.zeros(n * n + n), jac=True, method="L-BFGS-B", options=dict(maxiter=n_steps))
    Jsite = fit.x[:n * n].reshape(L, q, L, q).transpose(2, 0, 3, 1)             # [i, j, a, b] from predicting i
    J = 0.5 * (Jsite + Jsite.transpose(1, 0, 3, 2))
    return J, fit.x[n * n:].reshape(L, q), -fit.fun

J_pl, h_pl, ell_pl = pseudolikelihood_dca()
print(f"pseudolikelihood per sequence: {ell_pl:.1f}   (all states equally likely: {-L * np.log(q):.1f})")
```

- **The optimizer starts from zero**, where every residue is predicted with probability $1/21$ and the pseudolikelihood is $-53\ln21 = -161.4$. After 60 steps the model predicts a residue from its companions with a typical probability of $e^{-83/53} \approx 0.2$, four times that of the uniform guess.

### From couplings to contacts

A table of 400 numbers must be turned into one score for the pair $i$, $j$. Two steps are needed.

:::{important} **The coupling score**

$$
F_{ij} = \sqrt{\sum_{a, b}J_{ij}(a, b)^2}
\qquad
F^{\rm c}_{ij} = F_{ij} - \frac{\bar F_i\,\bar F_j}{\bar F}
$$

- $F_{ij}$: the size of the coupling table, its Frobenius norm, taken in the zero-sum gauge and without the gap state.
- $\bar F_i$: the average of $F_{ij}$ over all partners $j$ of position $i$. $\bar F$: the average over all pairs.
- $F^{\rm c}_{ij}$: the corrected score. The pairs with the largest values are the predicted contacts.

:::

- **The gauge matters here.** The norm of a table changes under a gauge transformation, although the model does not. The zero-sum gauge gives the smallest norm, so nothing that a field could express is counted as coupling.
- **The correction removes a background.** Some positions have large scores with all partners, from their entropy or from the phylogeny. The product $\bar F_i\bar F_j/\bar F$ is the score expected from these single-position effects alone. It is called the average product correction.
- **The gap state is left out** because gaps come in runs at the ends of sequences, which couples neighboring positions for a reason that has nothing to do with contacts.

:::{tip} **Going further: the direct information**
:class: dropdown

The first versions of DCA used a different score, built to be independent of the gauge.

**Step 1: a model of two positions.** Keep only the table $J_{ij}$ and give the two positions new fields $\tilde h_i$, $\tilde h_j$:

$$
P^{\rm dir}_{ij}(a, b) = \frac{1}{Z_{ij}}\exp\big[J_{ij}(a, b) + \tilde h_i(a) + \tilde h_j(b)\big]
$$

**Step 2: fix the fields** by demanding that this model has the single-site frequencies of the alignment:

$$
\sum_bP^{\rm dir}_{ij}(a, b) = f_i(a) \qquad \sum_aP^{\rm dir}_{ij}(a, b) = f_j(b)
$$

**Step 3: the direct information** is the mutual information of this two-position model:

$$
\mathrm{DI}_{ij} = \sum_{a, b}P^{\rm dir}_{ij}(a, b)\,\ln\frac{P^{\rm dir}_{ij}(a, b)}{f_i(a)\,f_j(b)}
$$

- $P^{\rm dir}_{ij}$ is the pair distribution that the two positions would have if the direct coupling were the only source of their correlation. The mutual information of the alignment contains all the indirect paths as well.
- A gauge transformation of $J_{ij}$ is absorbed by the fields $\tilde h$ in step 2, so the direct information does not depend on the gauge.
- The corrected Frobenius norm predicts contacts somewhat better in practice and has become the standard.

:::

```{code-cell} python
:tags: [hide-input]
def zero_sum(J):
    return J - J.mean(2, keepdims=True) - J.mean(3, keepdims=True) + J.mean((2, 3), keepdims=True)

def corrected(S):
    """Average product correction of a matrix of scores."""
    S = S.copy()
    np.fill_diagonal(S, 0)
    mean_i = S.sum(0) / (L - 1)
    return S - np.outer(mean_i, mean_i) / mean_i.mean()

def coupling_score(J):
    F = np.sqrt((zero_sum(J)[:, :, 1:, 1:]**2).sum((2, 3)))
    return corrected((F + F.T) / 2)

S_mf, S_pl, S_mic = coupling_score(J_mf), coupling_score(J_pl), corrected(S_mi)
print("contacts among the top   10    30    53   106 pairs")
for name, S in (("mutual information", S_mi), ("the same, corrected", S_mic), ("mean-field DCA", S_mf), ("pseudolikelihood DCA", S_pl)):
    print(f"{name:22s}" + "".join(f"{precision(S, n):6.2f}" for n in (10, 30, 53, 106)))
i, j, hit = ranked(S_pl)
print("ten strongest pairs:", ", ".join(f"{res[a]}-{res[b]} ({D[a, b]:.1f} A)" for a, b in zip(i[:10], j[:10])))
first = np.argmin(hit)
print(f"first pair that is not a contact: rank {first + 1}, {res[i[first]]}-{res[j[first]]} ({D[i[first], j[first]]:.1f} A)")
rank = {(res[a], res[b]): n + 1 for n, (a, b) in enumerate(zip(i, j))}
print("ranks of the disulfide bonds 14-38, 30-51, 5-55:", rank[(14, 38)], rank[(30, 51)], rank[(5, 55)],
      "  by mutual information:", *[{(res[a], res[b]): n + 1 for n, (a, b) in enumerate(zip(*ranked(S_mi)[:2]))}[k] for k in ((14, 38), (30, 51), (5, 55))])
```

```{code-cell} python
:tags: [hide-input]
# fig: dca_contacts
# Top 53 pairs of pseudolikelihood DCA and of mutual information on the contact map, and the fraction of contacts against rank
fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained", width_ratios=[1, 1.15])
draw_map(ax[0], S_pl, S_mi)
ax[0].text(8, 51, "direct couplings", ha="left", va="center")
ax[0].text(56, 26.5, "mutual\ninformation", ha="right", va="center")
n = np.arange(1, 201)
for name, S, c, ls in (("pseudolikelihood DCA", S_pl, TEAL, "-"), ("mean-field DCA", S_mf, PURPLE, "-"),
                       ("MI, corrected", S_mic, ORANGE, "--"), ("mutual information (MI)", S_mi, ORANGE, "-")):
    ax[1].plot(n, np.cumsum(ranked(S)[2])[:200] / n, color=c, ls=ls, label=name)
ax[1].axhline(in_contact.mean(), color=GRAY, ls=":", lw=1.5)
ax[1].text(198, in_contact.mean() - 0.02, "random pairs", ha="right", va="top")
ax[1].axvline(L, color=GRAY, lw=1)
ax[1].set(xlabel="number of predicted pairs", ylabel="fraction that are contacts", ylim=(0, 1.04), xlim=(1, 200))
ax[1].legend(loc="upper right", fontsize=11, borderaxespad=0.1)
plt.show()
```

Fig. Left: the contact map of BPTI (gray) with the 53 strongest pairs of pseudolikelihood DCA above the diagonal and the 53 pairs of largest mutual information below it. Teal: contact. Red: no contact. Right: the fraction of the $n$ highest-ranked pairs that are contacts, for four scores. The vertical line marks $n = 53$, one predicted pair per residue.

- **The direct couplings find the contacts.** The first 39 pairs of the pseudolikelihood are all contacts, and so are 52 of the first 53. The one exception, residues 5 and 30, is a near miss at 8.3 Å. Mutual information has 44 of 53.
- **The predictions cover the whole map.** The lines perpendicular to the diagonal are pairs of antiparallel strands, the central hairpin of residues 18 to 35 among them. The points far from the diagonal are contacts between the two ends of the chain. The disulfide bond 30-51, which mutual information ranked near the bottom, is now among the predictions, and the bond 5-55 follows at rank 55.
- **The two remedies do different jobs.** The background correction alone helps mutual information a little. Fitting the model removes the indirect correlations and the runs of gaps, and that brings the larger gain.
- **Far down the list the scores no longer differ.** After about three pairs per residue the remaining couplings are within the noise.
- **No structure went into the calculation.** The alignment is a list of sequences. The crystal structure was used only to check the result. Across many families the advantage of direct couplings over mutual information is larger than in this small domain (Morcos and coworkers, 2011).

```{code-cell} python
:tags: [hide-input]
# fig: dca_structure
# The C-alpha trace of BPTI with the 30 top pairs of mutual information and of pseudolikelihood DCA drawn as lines
ca = data["ca"][:-1].astype(float)
ca = ca - ca.mean(0)
xy = ca @ np.linalg.svd(ca, full_matrices=False)[2][:2].T                # view along the shortest axis of the molecule
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
for a, S in zip(ax, (S_mi, S_pl)):
    a.plot(*xy.T, color=GRAY, lw=3.5, solid_capstyle="round", zorder=1)
    i, j, hit = (v[:30] for v in ranked(S))
    for a_, b_, ok in zip(i, j, hit):
        a.plot(*xy[[a_, b_]].T, color=TEAL if ok else CARDINAL, lw=1.6, zorder=2 if ok else 3)
    for k, label in ((0, "4"), (-1, "55")):                               # chain ends, labeled away from the center
        a.text(*(xy[k] * (1 + 2.4 / np.linalg.norm(xy[k]))), label, ha="center", va="center")
    a.set_aspect("equal"); a.axis("off")
ax[0].text(0.02, 0.02, "mutual information", transform=ax[0].transAxes)
ax[1].text(0.02, 0.02, "direct couplings", transform=ax[1].transAxes)
plt.show()
```

Fig. The chain of BPTI, drawn through its $\alpha$ carbons from residue 4 to residue 55 and viewed along its shortest axis. Lines join the 30 highest-ranked pairs of mutual information (left) and of pseudolikelihood DCA (right). Teal: the two residues are in contact. Red: they are not.

- **A predicted contact is a short line.** On the right the lines are rungs between neighboring stretches of chain.
- **A false prediction is a long line** across the molecule. Mutual information draws four among its first 30, all from the first residues of the chain.
- **Rungs are restraints.** Correct contacts between distant parts of a chain, used as distance restraints in simulated annealing, are enough to fold it. This is how DCA first produced three-dimensional structures from sequences alone (Marks and coworkers, 2011).

In the widget the three scores rank the pairs. Move the slider to change the number of predicted pairs.

```{anywidget} ../widgets/dca_contacts.mjs
{"pairs": 53}
```

- **Start with ten pairs** and compare the three scores. Mutual information (the button MI) and the pseudolikelihood begin with ten true contacts, the mean field with nine.
- **Raise the number to 53, then to 150.** Watch where the red lines of mutual information go, and how long the direct couplings stay teal.
- **Find the first false prediction of the pseudolikelihood.** How long is its line? A pair just beyond 8 Å counts as a miss, although it reports the same neighborhood.

#### What the couplings say

A coupling table holds more than its size. Its entries say which amino acids go together.

```{code-cell} python
:tags: [hide-input]
# fig: dca_couplings
# Coupling tables J_ij(a, b) of three pairs of positions in contact, in the zero-sum gauge
Jz = zero_sum(J_pl)
by_chemistry = [AA.index(c) for c in "CGPAVILMFYWSTNQHKRDE"]
fig, ax = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained")
for a, (r1, r2) in zip(ax, ((14, 38), (20, 44), (24, 31))):
    table = Jz[col(r1), col(r2)][np.ix_(by_chemistry, by_chemistry)]
    im = a.imshow(table, cmap="RdBu_r", vmin=-1.3, vmax=1.3)
    a.set_xticks(range(20), [AA[k] for k in by_chemistry], fontsize=8)
    a.set_yticks(range(20), [AA[k] for k in by_chemistry], fontsize=8)
    a.set(xlabel=f"residue {r2}", ylabel=f"residue {r1}")
    a.tick_params(length=0)
    for sp in a.spines.values(): sp.set_visible(True)
    best = np.argsort(table.ravel())[::-1][:3]
    print(f"{r1}-{r2}: " + ", ".join(f"{AA[by_chemistry[k // 20]]}{AA[by_chemistry[k % 20]]} {table.ravel()[k]:.2f}" for k in best))
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="coupling $J_{ij}(a, b)$")
plt.show()
```

Fig. The coupling tables of three pairs of positions that are in contact, from the pseudolikelihood fit, in the zero-sum gauge. Rows are the amino acids at the first position, columns at the second, ordered by chemistry. Red: the pair is favored beyond what the fields give. Blue: disfavored.

- **Positions 14 and 38: cysteine with cysteine.** This is the disulfide bond. The model has learned a covalent bond from sequences. The one strongly disfavored entry is glycine at 14 with cysteine at 38, a cysteine without its partner.
- **Positions 20 and 44: arginine with asparagine**, the residues of BPTI itself. Their side chains are hydrogen bonded in the crystal structure. Arginine with arginine is disfavored.
- **Positions 24 and 31: a pattern of charges.** Asparagine goes with glutamate or glutamine, aspartate with lysine or arginine, and aspartate with glutamate is disfavored: a hydrogen bond in some family members, as in BPTI, a salt bridge in others, and never two like charges.
- **The other two disulfide bonds, 5-55 and 30-51, have much weaker couplings**, with cysteine-cysteine entries of 0.3 and 0.4. Their cysteines are almost never absent, so there is little covariation to learn from. Conservation is stored in the fields. Couplings report only what varies together.

### An energy landscape in sequence space

The fitted model gives every sequence of 53 residues an energy, whether or not it exists in nature. Three sets of sequences show what the energy measures.

```{code-cell} python
:tags: [hide-input]
def energy(X, J, h):
    """Energy of sequences, one per row of X: minus the fields and the couplings of all pairs."""
    X = np.atleast_2d(X)
    E = -h[np.arange(L), X].sum(-1)
    for i in range(L - 1):
        E -= J[i, np.arange(i + 1, L), X[:, i, None], X[:, i + 1:]].sum(-1)
    return E

rng = np.random.default_rng(0)
E_natural = energy(X, J_pl, h_pl)
X_shuffled = np.stack([rng.permutation(X[:, i]) for i in range(L)], axis=1)   # each column shuffled by itself
E_shuffled = energy(X_shuffled, J_pl, h_pl)
E_random = energy(rng.integers(1, q, size=(5000, L)), J_pl, h_pl)
E_bpti = energy(bpti, J_pl, h_pl)[0]
for name, E in (("natural sequences", E_natural), ("columns shuffled", E_shuffled), ("random sequences", E_random)):
    print(f"{name:18s} E = {E.mean():7.1f} +- {E.std():.1f}")
print(f"BPTI               E = {E_bpti:7.1f}")

# all single mutants of BPTI
mutants = np.repeat(bpti[None], L * q, axis=0).reshape(L, q, L)
for i in range(L): mutants[i, :, i] = np.arange(q)
dE = energy(mutants.reshape(-1, L), J_pl, h_pl).reshape(L, q) - E_bpti
cost = dE[:, 1:].sum(1) / 19                                                    # mean over the 19 substitutions
print(f"single mutants of BPTI with higher energy: {(dE[:, 1:] > 1e-9).sum() / (19 * L):.2f}")
print("most costly positions:", ", ".join(f"{AA[bpti[i]]}{res[i]} ({cost[i]:.1f})" for i in np.argsort(-cost)[:8]))
print(f"correlation of the mean cost at a position with the entropy of its column: {np.corrcoef(cost, entropy)[0, 1]:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: dca_energy
# Energies of natural, shuffled and random sequences in the fitted Potts model, and the energy change of every single mutation of BPTI
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", width_ratios=[1, 1.9])
bins = np.linspace(-135, 10, 73)
for E, c, name in ((E_random, GRAY, "random"), (E_shuffled, ORANGE, "columns shuffled"), (E_natural, TEAL, "natural")):
    ax[0].hist(E, bins=bins, density=True, color=c, alpha=0.75, weights=w if E is E_natural else None)
ax[0].axvline(E_bpti, color=CARDINAL, lw=1.6)
ax[0].text(E_bpti - 2, 0.070, "BPTI", color=CARDINAL, ha="right")
ax[0].text(-104, 0.037, "natural", ha="right")
ax[0].text(-70, 0.045, "columns\nshuffled", ha="left", va="center")
ax[0].text(-6, 0.060, "random", ha="right")
ax[0].set(xlabel="energy $E$", ylabel="probability density", ylim=(0, 0.075))
im = ax[1].imshow(dE[:, by_chemistry].T, cmap="RdBu_r", vmin=-9, vmax=9, aspect="auto", extent=[3.5, 56.5, 19.5, -0.5])
ax[1].scatter(res[bpti > 0], [by_chemistry.index(a) for a in bpti if a > 0], s=5, color="k")
ax[1].set_yticks(range(20), [AA[k] for k in by_chemistry], fontsize=8)
ax[1].set(xlabel="position (residue number of BPTI)", ylabel="mutated to", xticks=range(5, 60, 5))
ax[1].tick_params(axis="y", length=0)
fig.colorbar(im, ax=ax[1], pad=0.02, label=r"$\Delta E$ of the mutation")
plt.show()
```

Fig. Left: the energies of the natural sequences (teal), of sequences made by shuffling every column of the alignment independently (orange), and of random sequences (gray) in the Potts model fitted by pseudolikelihood. The red line is BPTI. Right: the change of the energy of BPTI for every single substitution. Dots mark the residues of BPTI. Red: the mutation raises the energy.

- **Natural sequences lie about 90 below random ones**, in units of $k_BT$ of this model, with a width of about 12. A random sequence has a probability of order $e^{-90}$ relative to a member of the family.
- **Shuffling the columns keeps every single-site frequency and destroys the covariation.** It costs about 10. Most of the energy is in the fields, the conservation of each position. The couplings supply the rest, and that rest is what locates the contacts.
- **Almost every mutation of BPTI raises the energy.** The sequence sits near a minimum of its landscape, as a stored pattern does in [Appendix B2](02_hopfield.md).
- **The dark columns are the six cysteines**, with glycines and the asparagine at position 43 close behind. The mean cost of mutating a position falls with the entropy of its column.

The energy change $\Delta E$ of a mutation is a prediction that can be tested. In deep mutational scans thousands of single mutants of one protein are made and their function is measured. The $\Delta E$ of Potts models fitted to the family correlate with the measured effects, and they do better than the profile model of independent positions, because the cost of a mutation depends on the rest of the sequence (Figliuzzi and coworkers, 2016; Hopf and coworkers, 2017).

```{code-cell} python
:tags: [hide-input]
def mutate(seq, changes):
    seq = seq.copy()
    for r, a in changes: seq[col(r)] = AA.index(a)
    return seq

dE14 = energy(mutate(bpti, [(14, "A")]), J_pl, h_pl)[0] - E_bpti
dE38 = energy(mutate(bpti, [(38, "A")]), J_pl, h_pl)[0] - E_bpti
dE_both = energy(mutate(bpti, [(14, "A"), (38, "A")]), J_pl, h_pl)[0] - E_bpti
print(f"C14A: {dE14:.2f}   C38A: {dE38:.2f}   both: {dE_both:.2f}   sum of the two: {dE14 + dE38:.2f}")
C, A = AA.index("C"), AA.index("A")
t = J_pl[col(14), col(38)]
print(f"J(C,C) = {t[C, C]:.2f}  J(C,A) = {t[C, A]:.2f}  J(A,C) = {t[A, C]:.2f}  J(A,A) = {t[A, A]:.2f}")
```

:::{note} **Example: a mutation whose cost depends on its partner**

In the fitted model, replacing cysteine 14 of BPTI by alanine raises the energy by 7.57, and replacing cysteine 38 by alanine raises it by 7.25. Replacing both raises it by 12.79. Interpret the three numbers.

**Solution.** If the two positions were independent, the costs would add to $7.57 + 7.25 = 14.82$. The double mutant costs 2.0 less:

$$
\Delta\Delta E = \Delta E_{14, 38} - \Delta E_{14} - \Delta E_{38} = 12.79 - 14.82 = -2.03
$$

Once one cysteine of the pair is gone, the other has lost its partner, and removing it as well costs less. This is **epistasis**: the effect of a mutation depends on the sequence in which it is made. In the Potts model $\Delta\Delta E$ involves only the coupling table of the two positions,

$$
\Delta\Delta E = -\big[J_{ij}(\mathrm A, \mathrm A) - J_{ij}(\mathrm A, \mathrm C) - J_{ij}(\mathrm C, \mathrm A) + J_{ij}(\mathrm C, \mathrm C)\big]
$$

and this combination does not depend on the gauge (Problem 5). The relative probability of the double mutant is $e^{2.03} \approx 7.6$ times what independent positions would give. A profile model has $\Delta\Delta E = 0$ for every pair.
:::

### Why a Boltzmann distribution? Evolution as a stochastic process

The maximum entropy argument explains the form $e^{-E}$ as the least committed description of the data. There is also a dynamical reason. Sequences change by mutation and fixation, a stochastic process on the space of sequences, and under simple assumptions this process has a Boltzmann distribution as its stationary state.

:::{important} **The stationary distribution of fixed sequences**

$$
\pi(\mathbf a) \propto f(\mathbf a)^{N - 1} = e^{(N - 1)\ln f(\mathbf a)}
$$

- $\pi(\mathbf a)$: the probability that a population is fixed for sequence $\mathbf a$, in the long run.
- $f(\mathbf a)$: the **fitness** of the sequence, the rate at which its carriers reproduce.
- $N$: the size of the population.
- Assumptions: mutations are rare enough that each one is lost or fixed before the next arises, and a mutation and its reverse are equally frequent.

:::

- **Minus the logarithm of the fitness is an energy, and the population size is an inverse temperature.** A large population is cold: it stays at the fitness maxima. A small population is hot: chance fixes harmful mutations, and the sequences spread over the landscape.
- **Fitness that depends on folding gives a folding energy landscape.** If $\ln f$ falls in proportion to the energy $E_{\rm N}$ of the native structure, then $\pi \propto e^{-E_{\rm N}(\mathbf a)/k_BT_{\rm sel}}$ with a **selection temperature** $T_{\rm sel}$. The energy of DCA then estimates $E_{\rm N}/k_BT_{\rm sel}$.
- **Selection temperatures have been measured** by comparing DCA energies with a physical energy function. They come out well below the folding temperatures of the proteins (Morcos and coworkers, 2014). Evolution has sampled sequence space at a temperature at which the native structure is strongly favored over the alternatives, which is the statement that natural proteins have the funneled landscapes of Appendix B2.

:::{tip} **Going further: why evolution samples a Boltzmann distribution**
:class: dropdown

**Step 1: the fate of one mutant.** A population of $N$ individuals carries one sequence. A mutant with relative fitness $r = f_{\rm new}/f_{\rm old}$ appears. In the Moran model one individual reproduces and one dies in every step. When the number $n$ of mutants changes, it goes up with probability $r/(1 + r)$ and down with probability $1/(1 + r)$. Let $x_n$ be the probability that the mutants take over, starting from $n$ of them:

$$
x_n = \frac{r}{1 + r}\,x_{n + 1} + \frac{1}{1 + r}\,x_{n - 1}
\quad\Longrightarrow\quad
x_{n + 1} - x_n = \frac{1}{r}\,(x_n - x_{n - 1})
$$

**Step 2: the fixation probability.** The steps of $x_n$ form a geometric series. With $x_0 = 0$ and $x_N = 1$, the probability that a single mutant is fixed is

$$
\rho(r) = x_1 = \frac{1 - 1/r}{1 - 1/r^{N}}
$$

A neutral mutant, $r \to 1$, is fixed with probability $1/N$. This is a first-passage problem of the kind met in [Lecture 6.4](../6_kinetics/04_rates.md).

**Step 3: a Markov chain on sequences.** If mutations are rare, the population is a single sequence almost all the time and jumps from $\mathbf a$ to $\mathbf b$ at the rate

$$
k(\mathbf a \to \mathbf b) = N\mu\;\rho\big(f_{\mathbf b}/f_{\mathbf a}\big)
$$

with $\mu$ the mutation rate per individual. This is a master equation in the sense of [Lecture 6.5](../6_kinetics/05_master_equations.md).

**Step 4: the ratio of forward and backward rates.** Insert $\rho$ and simplify:

$$
\frac{\rho(r)}{\rho(1/r)} = \frac{(1 - 1/r)\,(1 - r^{N})}{(1 - r)\,(1 - r^{-N})} = \frac{-1}{r}\times\big(-r^{N}\big) = r^{N - 1}
$$

**Step 5: detailed balance.** The ratio of the rates is a ratio of one function of the final state and the same function of the initial state:

$$
\frac{k(\mathbf a\to\mathbf b)}{k(\mathbf b\to\mathbf a)} = \frac{f_{\mathbf b}^{\,N - 1}}{f_{\mathbf a}^{\,N - 1}}
\quad\Longrightarrow\quad
\pi(\mathbf a) \propto f(\mathbf a)^{N - 1}
$$

- This is the condition $k_{ab}/k_{ba} = e^{-(E_b - E_a)}$ that a Metropolis rule is built to satisfy ([Lecture 4.3](../4_ising/02_MCMC.md)). The fixation probability is the acceptance rule of evolution. It accepts a harmful mutation with a small probability, and that probability is what keeps the stationary state a distribution and not a single best sequence.
- The result is due to Sella and Hirsh (2005). In other population models the exponent $N - 1$ is replaced by a similar multiple of the population size.
- The real process is not in its stationary state: the members of a family are related by descent. This is the phylogenetic correlation that the sequence weights try to correct.

:::

```{code-cell} python
:tags: [hide-input]
def fixation(r, N):
    """Probability that one mutant of relative fitness r takes over a population of size N."""
    return (1 - 1 / r) / (1 - r**(-float(N)))

def stationary(N, s=0.02, n_sites=20):
    """Distribution of the number k of harmful alleles among n_sites, each lowering ln(fitness) by s."""
    k = np.arange(n_sites + 1)
    up = (n_sites - k) * fixation(np.exp(-s), N)                 # one more harmful allele is fixed
    down = k * fixation(np.exp(s), N)                            # one harmful allele is repaired
    pi = np.concatenate([[1.0], np.cumprod(up[:-1] / down[1:])]) # stationary state of the chain of substitutions
    return pi / pi.sum()

for N in (10, 51, 200):
    print(f"N = {N:3d}: mean number of harmful alleles {stationary(N) @ np.arange(21):5.2f},"
          f" from the Boltzmann distribution {20 / (1 + np.exp((N - 1) * 0.02)):5.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: dca_selection
# Stationary distribution of the number of harmful alleles for three population sizes, and the mean fraction against population size
from scipy.stats import binom
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
k = np.arange(21)
for N, c in ((10, CARDINAL), (51, ORANGE), (200, TEAL)):
    ax[0].bar(k, stationary(N), color=c, alpha=0.55, width=0.9, label=f"$N = {N}$")
    ax[0].plot(k, binom.pmf(k, 20, 1 / (1 + np.exp((N - 1) * 0.02))), "o-", color=c, ms=4, lw=1.2)
ax[0].set(xlabel="number of harmful alleles among 20 sites", ylabel="probability", xticks=range(0, 21, 5))
ax[0].legend()
Ns = np.unique(np.round(np.logspace(0.4, 3, 25)).astype(int))
ax[1].plot(Ns, [stationary(N) @ k / 20 for N in Ns], "o", color=TEAL, label="chain of substitutions")
Nline = np.logspace(0.3, 3, 200)
ax[1].plot(Nline, 1 / (1 + np.exp((Nline - 1) * 0.02)), color=CARDINAL, lw=1.6, label=r"$1/(1 + e^{(N - 1)s})$")
ax[1].set(xscale="log", xlabel="population size $N$", ylabel="fraction of harmful alleles", ylim=(0, 0.55))
ax[1].legend()
plt.show()
```

Fig. A sequence of 20 sites, each with a good and a harmful allele, where every harmful allele lowers $\ln f$ by $s = 0.02$. Left: the stationary distribution of the number of harmful alleles, computed from the rates of substitution (bars), and the Boltzmann distribution $\pi \propto f^{N - 1}$ (dots), for three population sizes. Right: the stationary fraction of harmful alleles against the population size.

- **The chain of substitutions has the Boltzmann distribution as its stationary state**, for every population size. The bars are computed from the fixation probabilities alone.
- **Each site is a two-level system** of [Lecture 3.2](../3_ensembles/nvt.md) with the level spacing $s$ and the inverse temperature $N - 1$. A population of 10 is hot and carries harmful alleles at nearly half of its sites. A population of 200 has almost none.
- **The crossover is at $N \approx 1/s$.** Selection cannot see a fitness difference smaller than about $1/N$. Such mutations drift as if they were neutral.

### From Potts models to protein language models

- **Structure prediction.** Around 2010 DCA made contact prediction from sequences accurate enough to fold proteins. The deep networks that followed took the same input, an alignment of the family, and predicted distances between residues and then coordinates. AlphaFold 2 processes the alignment with attention layers that exchange information between the aligned sequences and a representation of all pairs of residues (Jumper and coworkers, 2021).
- **Design.** A Potts model fitted with the Monte Carlo learning rule of Appendix B3 reproduces the statistics of the family well enough to generate new members. Sequences of chorismate mutase sampled from such a model, different from every natural sequence, were synthesized, and a large fraction of them were functional enzymes (Russ and coworkers, 2020). Problem 7 tests how far the pseudolikelihood model of this page gets.
- **Protein language models.** These are networks trained on millions of unaligned sequences to predict a hidden residue from the rest, the pseudolikelihood task, with a transformer in place of the coupling table. Their attention maps reproduce the contacts of proteins (Rao and coworkers, 2021), and a Potts model itself can be written as a single layer of attention (Bhattacharya and coworkers, 2020). The attention operation is the update of the dense associative memory of Appendix B2.
- **What the pair model leaves out.** It assumes one family and one alignment, it ignores insertions, and it has no interactions of three and more positions. The hidden units of Appendix B3 are one way to add them, and restricted Boltzmann machines trained on protein families find hidden units that correspond to structural and functional motifs (Tubiana and coworkers, 2019).

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Statistics of an alignment
  - $\mathrm{MI}_{ij} = \sum_{a, b}f_{ij}\ln\dfrac{f_{ij}}{f_if_j}$
  - Columns covary. Covariation is spread along chains of contacts.
* - Potts model
  - $E(\mathbf a) = -\sum_ih_i(a_i) - \sum_{i<j}J_{ij}(a_i, a_j)$
  - The maximum entropy model with the one-site and two-site frequencies of the family.
* - Mean-field DCA
  - $J_{ij}(a, b) \approx -(C^{-1})_{ij}(a, b)$
  - Inverting the correlation matrix removes the indirect correlations.
* - Pseudolikelihood
  - $P(a_i = a\mid\text{rest}) = e^{x_i(a)}\big/\sum_ce^{x_i(c)}$
  - Each residue is predicted from the others. No partition function is needed.
* - Coupling score
  - $F^{\rm c}_{ij} = F_{ij} - \bar F_i\bar F_j/\bar F$
  - Strong couplings are contacts in the three-dimensional structure.
* - Mutations
  - $\Delta E = E(\text{mutant}) - E(\text{wild type})$
  - Energy differences estimate the effects of mutations, with epistasis.
* - Evolution
  - $\pi(\mathbf a) \propto f(\mathbf a)^{N - 1}$
  - Fixation obeys detailed balance. The population size is an inverse temperature.
```

Further reading: S. Cocco, C. Feinauer, M. Figliuzzi, R. Monasson and M. Weigt, *Inverse statistical physics of protein sequences: a key issues review*, Rep. Prog. Phys. **81**, 032601 (2018); M. Weigt, R. A. White, H. Szurmant, J. A. Hoch and T. Hwa, Proc. Natl. Acad. Sci. USA **106**, 67 (2009); F. Morcos et al., Proc. Natl. Acad. Sci. USA **108**, E1293 (2011); D. S. Marks et al., PLoS ONE **6**, e28766 (2011); M. Ekeberg, C. Lövkvist, Y. Lan, M. Weigt and E. Aurell, Phys. Rev. E **87**, 012707 (2013); S. D. Dunn, L. M. Wahl and G. B. Gloor, Bioinformatics **24**, 333 (2008); M. Figliuzzi et al., Mol. Biol. Evol. **33**, 268 (2016); T. A. Hopf et al., Nat. Biotechnol. **35**, 128 (2017); G. Sella and A. E. Hirsh, Proc. Natl. Acad. Sci. USA **102**, 9541 (2005); F. Morcos, N. P. Schafer, R. R. Cheng, J. N. Onuchic and P. G. Wolynes, Proc. Natl. Acad. Sci. USA **111**, 12408 (2014); W. P. Russ et al., Science **369**, 440 (2020); J. Tubiana, S. Cocco and R. Monasson, eLife **8**, e39397 (2019); J. Jumper et al., Nature **596**, 583 (2021); R. Rao, J. Meier, T. Sercu, S. Ovchinnikov and A. Rives, *Transformer protein language models are unsupervised structure learners*, ICLR (2021); N. Bhattacharya et al., *Single layers of attention suffice to predict protein contacts*, bioRxiv (2020). The alignment is the Pfam family PF00014 and the structure is PDB entry 5PTI. The script `scripts/make_pf00014.py` of the course repository rebuilds the data file from the two sources.

Both methods of this lecture avoided the partition function by an approximation made for the purpose. [Appendix B5](05_variational.md) puts such approximations on one footing: choose a family of distributions that can be handled, and find the member closest to the target by minimizing a free energy. Mean-field theory is the simplest case, and the same principle trains the latent variable models of machine learning.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The Potts model with two states

Take $q = 2$ and label the states by $s = \pm1$. (a) Count the independent parameters of the Potts model with the formula of this lecture and compare with the Ising model of $L$ spins. (b) Show that in the zero-sum gauge the coupling table has the form $J_{ij}(s, s') = J_{ij}ss'$ and the field $h_i(s) = h_is$. (c) A model is given in the reference-state gauge, with the single nonzero entry $J_{ij}(+, +) = K$ for one pair and no fields. Find the Ising coupling and the Ising fields of the same model.

:::{admonition} **Solution**
:class: dropdown solution

(a) The formula gives $L(q - 1) + \tfrac12L(L - 1)(q - 1)^2 = L + \tfrac12L(L - 1)$: one field per spin and one coupling per pair, as in the Ising model.

(b) The zero-sum conditions are $J_{ij}(+, s') + J_{ij}(-, s') = 0$ for both $s'$ and $J_{ij}(s, +) + J_{ij}(s, -) = 0$ for both $s$. The first says that the table changes sign when $s$ does, the second the same for $s'$. A $2\times2$ table with both properties has one free number:

$$
J_{ij}(s, s') = J_{ij}\,ss'
$$

In the same way $h_i(+) + h_i(-) = 0$ gives $h_i(s) = h_is$.

(c) The entry $K$ is present only when both spins are up. Write this with the occupation numbers $n = (1 + s)/2$:

$$
K\,n_in_j = \frac{K}{4}\,(1 + s_i)(1 + s_j) = \frac{K}{4}\,s_is_j + \frac{K}{4}\,s_i + \frac{K}{4}\,s_j + \frac{K}{4}
$$

The Ising coupling is $J_{ij} = K/4$, both spins get the field $K/4$, and the constant cancels against $Z$. The two forms are the same model in two gauges. The field appears because the reference-state gauge measures energies from the state in which both spins are down. This is the mapping between the lattice gas and the Ising model of [Lecture 4.1](../4_ising/00_phase_transitions.md).

:::

#### Problem 2: Mutual information from noise

Two columns of an alignment are independent, and each amino acid pair has the true probability $p_ap_b$. The alignment holds $M$ independent sequences. (a) Expand the mutual information to second order in the deviations $\delta_{ab} = f_{ij}(a, b) - f_i(a)f_j(b)$. (b) Argue that its expectation is $(q - 1)^2/2M$. (c) Evaluate it for $q = 21$ with $M = 12\,600$ and with $M = 500$, and compare with the mutual information of the disulfide pair 14-38 in the Example. (d) What does the result imply for the number of sequences that a DCA calculation needs?

:::{admonition} **Solution**
:class: dropdown solution

(a) Write $f_{ij} = f_if_j + \delta$ and expand $(x + \delta)\ln[(x + \delta)/x] = \delta + \delta^2/2x + \dots$ with $x = f_if_j$. The linear terms sum to zero, since both $f_{ij}$ and $f_if_j$ are normalized:

$$
\mathrm{MI} \approx \sum_{a, b}\frac{\delta_{ab}^2}{2\,f_i(a)f_j(b)}
$$

This is the quadratic form of the relative entropy near its minimum, the Gaussian regime of Sanov's theorem ([Appendix B1](01_bayes_maxent.md)).

(b) Each $\delta_{ab}$ is a fluctuation of a frequency estimated from $M$ samples, with a variance close to $p_ap_b/M$. Every term of the sum then has the expectation $1/2M$. The terms are not independent: the deviations obey $\sum_b\delta_{ab} = 0$ and $\sum_a\delta_{ab} = 0$, because the single-column frequencies are fitted to the same data. The number of independent deviations is the number of independent pair parameters, $(q - 1)^2$:

$$
\langle\mathrm{MI}\rangle \approx \frac{(q - 1)^2}{2M}
$$

In statistics this is the statement that $2M\,\mathrm{MI}$ follows a chi-square distribution with $(q - 1)^2$ degrees of freedom.

(c) With $q = 21$ the numerator is 400. For $M = 12\,600$ the noise floor is $400/25\,200 = 0.016$, twenty times below the 0.32 of the disulfide pair. For $M = 500$ it is $400/1000 = 0.40$, larger than the signal.

(d) The number of sequences must be large compared with $(q - 1)^2/2 = 200$ divided by the mutual information of a contact, which is a few tenths at best: several thousand effective sequences. Families with a few hundred members are dominated by sampling noise in every pair. Pseudocounts and regularization suppress this noise at the price of shrinking the true couplings.

:::

#### Problem 3: An indirect correlation with 21 states

Three positions form a chain, $1 - 2 - 3$, with the couplings $J_{12}(a, b) = J_{23}(a, b) = J\,\delta_{ab}$, no coupling between 1 and 3 and no fields. Each position has $q$ states. (a) For two coupled positions alone, show that the probability that they hold the same state is $p_{\rm same} = 1/q + (1 - 1/q)\,t$ with $t = (e^J - 1)/(e^J + q - 1)$. (b) Show that positions 1 and 3 of the chain hold the same state with probability $1/q + (1 - 1/q)\,t^2$. (c) Evaluate both for $q = 21$ and $J = 2$, and the mutual information of the two pairs. (d) What would mean-field DCA return for the pair 1-3 if it were exact?

:::{admonition} **Solution**
:class: dropdown solution

(a) Of the $q^2$ configurations of two positions, $q$ have equal states and the weight $e^J$, and $q(q - 1)$ have different states and the weight 1:

$$
p_{\rm same} = \frac{q\,e^J}{q\,e^J + q(q - 1)} = \frac{e^J}{e^J + q - 1}
$$

Inserting $t$ into $1/q + (1 - 1/q)t$ gives $[(e^J + q - 1) + (q - 1)(e^J - 1)]/[q(e^J + q - 1)] = e^J/(e^J + q - 1)$, the same.

(b) Sum over the middle position. The conditional probability of the state of position 2 given position 1 is $P(b\mid a) = t\,\delta_{ab} + (1 - t)/q$: with probability $t$ it copies its neighbor, and otherwise it is drawn uniformly. Check: $P(a\mid a) = t + (1 - t)/q = p_{\rm same}$. The same holds from 2 to 3. Position 3 copies position 1 if both links copy, probability $t^2$, and is uniform otherwise:

$$
P(a_3 = a_1) = t^2 + \frac{1 - t^2}{q} = \frac1q + \Big(1 - \frac1q\Big)t^2
$$

(c) With $e^2 = 7.39$: $t = 6.39/27.39 = 0.233$ and $t^2 = 0.054$. The direct pair agrees with probability $0.048 + 0.952\times0.233 = 0.270$, the indirect pair with $0.048 + 0.952\times0.054 = 0.099$, against $1/21 = 0.048$ for independent positions. For a pair distribution of this symmetric form the mutual information is

$$
\mathrm{MI} = \ln q + p_{\rm same}\ln p_{\rm same} + (1 - p_{\rm same})\ln\frac{1 - p_{\rm same}}{q - 1}
$$

which gives 0.27 for the direct pair and 0.023 for the indirect one.

(d) Zero. The model that generated the data has no coupling between 1 and 3, and an exact inverse method returns the generating model. The indirect mutual information of 0.023 is above the noise floor of Problem 2 for a large alignment, so a ranking by mutual information would list the pair 1-3 as a weak contact. In a real protein each residue has several neighbors, and the indirect paths between two residues are many.

:::

#### Problem 4: The pseudocount as a prior

A column of an alignment holds $M$ independent residues with the counts $n_a$. (a) With the prior $P(p) \propto \prod_ap_a^{\alpha - 1}$, show that the most probable value of $p_a$ is $(n_a + \alpha - 1)/(M + q\alpha - q)$, and explain why $\alpha = 1$ returns the raw frequencies. (b) The posterior mean is $(n_a + \alpha)/(M + q\alpha)$. Find the $\alpha$ that corresponds to the pseudocount $\lambda = 0.5$ of mean-field DCA for $M = 12\,600$ and $q = 21$. (c) Is this a reasonable prior belief? What is it for? (d) A column is perfectly conserved, with the same amino acid in all sequences. What is its row of the correlation matrix without a pseudocount, and what does that do to mean-field DCA?

:::{admonition} **Solution**
:class: dropdown solution

(a) The posterior is $\prod_ap_a^{\,n_a + \alpha - 1}$ with the constraint $\sum_ap_a = 1$. Maximize its logarithm with a Lagrange multiplier $\mu$:

$$
\frac{\partial}{\partial p_a}\Big[\sum_a(n_a + \alpha - 1)\ln p_a - \mu\sum_ap_a\Big] = 0
$$

$$
p_a = \frac{n_a + \alpha - 1}{\mu}
$$

Normalization gives $\mu = M + q\alpha - q$. For $\alpha = 1$ the prior is flat, and the most probable value is the maximum-likelihood estimate $n_a/M$.

(b) From $\lambda = q\alpha/(M + q\alpha)$: $q\alpha = \lambda M/(1 - \lambda) = M$ for $\lambda = 0.5$, so $\alpha = M/q = 600$.

(c) No. It claims 600 prior observations of every amino acid at every position, as many as the whole alignment. Nobody believes that tryptophan is as common as it would then be at a position where 12 600 sequences never show it. The pseudocount of mean-field DCA is a regularization of the matrix inversion. Mean-field theory overestimates strong couplings, and rare pairs give the largest entries of $C^{-1}$. Mixing with a uniform distribution shrinks all correlations by the factor $1 - \lambda$ and adds to the diagonal, which bounds the inverse.

(d) If column $i$ always holds amino acid $a_0$, then $f_i(a_0) = 1$, $f_{ij}(a_0, b) = f_j(b)$, and every $C_{ij}(a, b)$ with this $i$ is zero. The correlation matrix has rows of zeros and no inverse. The couplings of a position that never varies are undetermined: no data distinguish them. This is the continuous version of Problem 3 of Appendix B3, where data that never disagree gave an infinite coupling. With the pseudocount the row becomes small and the inverse exists.

:::

#### Problem 5: Epistasis does not depend on the gauge

Two positions $i$ and $j$ of a sequence hold the amino acids $a$ and $b$. They are mutated to $a'$ and $b'$. (a) Write the energy change of each single mutation and of the double mutation in the Potts model. (b) Show that $\Delta\Delta E = \Delta E_{ij} - \Delta E_i - \Delta E_j$ contains only the table $J_{ij}$. (c) Show that this combination is unchanged by a gauge transformation. (d) The fitted model of this lecture gives, for positions 14 and 38 with C for cysteine and A for alanine, $J(\mathrm C, \mathrm C) = 1.82$, $J(\mathrm C, \mathrm A) = -0.13$, $J(\mathrm A, \mathrm C) = -0.06$ and $J(\mathrm A, \mathrm A) = 0.02$. Compute $\Delta\Delta E$ and compare with the Example.

:::{admonition} **Solution**
:class: dropdown solution

(a) Collect the terms of the energy that contain position $i$, with all other positions $k$ holding $a_k$:

$$
\Delta E_i = -\big[h_i(a') - h_i(a)\big] - \sum_{k\neq i}\big[J_{ik}(a', a_k) - J_{ik}(a, a_k)\big]
$$

and the same for $\Delta E_j$ with $b \to b'$. In the double mutant every term is as in the two single mutants, with one exception: the table $J_{ij}$ is evaluated at $(a', b')$.

(b) In the sum $\Delta E_i + \Delta E_j$ the pair $i$, $j$ contributes $-[J_{ij}(a', b) - J_{ij}(a, b)] - [J_{ij}(a, b') - J_{ij}(a, b)]$, and in $\Delta E_{ij}$ it contributes $-[J_{ij}(a', b') - J_{ij}(a, b)]$. Everything else is the same on both sides:

$$
\Delta\Delta E = -\big[J_{ij}(a', b') - J_{ij}(a', b) - J_{ij}(a, b') + J_{ij}(a, b)\big]
$$

(c) A gauge transformation adds $K_{ij}(a) + K_{ji}(b)$ to $J_{ij}(a, b)$. In the combination of four entries each $K_{ij}$ appears twice with opposite signs, $K_{ij}(a') - K_{ij}(a') - K_{ij}(a) + K_{ij}(a) = 0$, and the same for $K_{ji}$. The combination is a second difference of the table, and a gauge transformation adds only terms that depend on one index.

(d) $\Delta\Delta E = -[0.02 - (-0.06) - (-0.13) + 1.82] = -2.03$, in agreement with the Example, as it must be. This is the quantity that a double mutant cycle measures in the laboratory: the free energy of interaction of two side chains, free of everything that each mutation does by itself.

:::

#### Problem 6: Project, another family

Repeat the analysis of this page for another protein domain. Good choices with many sequences and known structures are the response regulator receiver domain (Pfam PF00072), the SH3 domain (PF00018) and the PDZ domain (PF00595). (a) Change the two addresses in `scripts/make_pf00014.py` to the family and to a crystal structure of one of its members, build the data file, and report $M$, $M_{\rm eff}$ and $L$. (b) Compute the fraction of contacts among the top $L$ pairs for mutual information, mean-field DCA and pseudolikelihood DCA. (c) Look at the highest-ranked pairs that are not contacts in your structure. Find out whether the domain forms dimers or has a second conformation, and whether these pairs are in contact there. (d) Draw a random subset of the alignment with $M_{\rm eff}$ of 2000, 500 and 100, and plot the fraction of contacts among the top $L$ pairs against $M_{\rm eff}$. Compare with the estimate of Problem 2.

#### Problem 7: Project, sequences from the model

Sample sequences from the Potts model fitted by pseudolikelihood. (a) Write a Gibbs sampler that resamples one position at a time from $P(a_i\mid\text{rest})$, and run 500 chains from random sequences until the mean energy no longer changes. (b) Compare the single-site frequencies and the connected correlations $C_{ij}(a, b)$ of the samples with those of the alignment in two scatter plots. Which of the two does the model reproduce, and which does it underestimate? Explain the role of the regularization. (c) Compare the energies of the samples with those of the natural sequences, and find the identity of each sample to its closest natural sequence. (d) Sample at the temperatures $T = 0.5$ and $T = 2$ by dividing all parameters by $T$. Describe what happens to the diversity of the samples and to the number of cysteines. (e) Outline how the learning rule of Appendix B3, with these Monte Carlo averages, would correct what (b) found.

#### Problem 8: Reading the contact map

Use the widget of this lecture. (a) For each of the three scores, find the largest number of pairs for which all predictions are contacts. (b) At 53 pairs, count the false predictions of each score and describe where in the chain they lie. (c) The three disulfide bonds of BPTI join residues 5-55, 14-38 and 30-51. At what rank does each appear in the direct couplings, and why do the three differ so much? (d) At 150 pairs the direct couplings have made about 50 false predictions. Look at the structure panel: are these lines long or short? What does this say about a threshold of 8 Å as the definition of a contact?
