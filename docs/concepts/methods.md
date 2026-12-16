# Methods

simACE generates multi-generational family data with known genetic and environmental parameters, assigns disease phenotypes through pluggable survival and threshold models, censors and subsamples the result, and checks that the known parameters can be recovered. Mating is random or assortative. Six baseline hazard distributions, a mixture cure model, and the two ADuLT models are available. Censoring covers per-generation observation windows and competing-risk death. A unified ascertainment stage combines random pedigree dropout with case-weighted subsampling. The result is a testbed for twin and family methods in which every estimate has a ground truth to compare against.

This page explains the maths behind each stage. It is written to be read away from the code. Stage-by-stage config keys are in the [user guide](../user-guide/configuration.md).

## Simulation overview

simACE is an individual-based simulation of an ACE variance-component model. Each individual's liability is the sum of an additive genetic component $A$, a common environment component $C$, and a unique environment component $E$.

The simulation builds a multi-generational pedigree containing full siblings, half siblings, and monozygotic (MZ) twins. Mating may be random or assortative on one or both trait liabilities.

A phenotype model turns liability into a binary phenotype. The choices are a proportional-hazards frailty model with six baseline hazards, a mixture cure frailty model, the two ADuLT models, and a simple liability-threshold model.

The censoring stage applies competing-risk death censoring and per-generation age-window censoring.

The code is Python. The `simace run` command runs the pipeline and supports named scenarios, replicate runs, validation checks, and plots.

**Key terms**

- **Liability**: an unobserved continuous score for an individual's underlying disease risk. Higher liability means higher risk.
- **Founders**: the first generation. Their genetic and environmental values are drawn from scratch rather than inherited.
- **Burn-in**: early generations that are simulated and discarded so that the recorded pedigree does not depend on the founder generation's starting conditions.
- **Frailty**: a multiplicative modifier on disease hazard derived from liability. It sets how fast risk accumulates with age.
- **Censoring**: the loss of a disease event from the record because the individual died first, or was outside the observation window.
- **Prevalence**: the proportion of a generation classified as affected.
- **Assortative mating**: non-random partner choice. Under positive assortment individuals with similar liability mate preferentially. Under negative assortment dissimilar individuals do. Positive assortment raises parent-offspring and sibling resemblance above what random mating produces.
- **Cure fraction**: the proportion of the population that never develops the disease, however long the follow-up. In the mixture cure model this is $1 - K$, where $K$ is the prevalence.
- **Cumulative incidence function (CIF)**: the probability that an individual has had the event by a given age. The ADuLT models use it to map liability rank to age at onset.

## Pipeline stages

1. **Simulate** builds a multi-generational population. Each individual has known $A$, $C$, and $E$ values and links to parents and siblings. Mating is random or assortative.
2. **Phenotype** turns liability into observable outcomes: an age at onset from a survival model, an affected status from a threshold model, or both from the mixture cure model. Sex-specific effects can enter the hazard or the threshold.
3. **Censor** applies the observation window and competing-risk death to the raw event times. Its output is the observed phenotype.
4. **Ascertainment** removes a random fraction of individuals from the pedigree, severing parent and twin links to them, then draws a study sample, optionally weighted toward cases.
5. **Analyze** checks the recorded pedigree against known parameters and computes descriptive stats and estimators on the analysis sample. It writes one per-replicate report.
6. **Plot** renders scenario and validation atlases from the reports.

`simace run` executes these stages in order for each replicate; see
[Running the pipeline](../user-guide/running-the-pipeline.md).

## Pedigree simulation

### Founder generation

The simulation begins with a founder cohort of $N$ individuals at generation $g = 0$. The default is $N = 100{,}000$. Each founder receives random $A$, $C$, and $E$ values. Those are the ground-truth components that the analysis stages try to recover. Sex is $\text{sex}_i \sim \text{Bernoulli}(0.5)$, coded 0 for female and 1 for male.

**Single-trait ACE decomposition.** For one trait, each individual's liability is the sum of three independent components:

$$
L_i = A_i + C_i + E_i
$$

where $A_i \sim \mathcal{N}(0, \sigma^2_A)$, $C_i \sim \mathcal{N}(0, \sigma^2_C)$, and $E_i \sim \mathcal{N}(0, \sigma^2_E)$. Total variance is normalised to one, so $\sigma^2_A + \sigma^2_C + \sigma^2_E = 1$ and each component is a share of the total. With $A = 0.5$, $C = 0.2$, and $E = 0.3$, half the variation in liability is additive genetic, a fifth comes from the shared household, and the rest is individual noise.

**Two correlated traits.** The simulation models two traits jointly, $k = 1, 2$. The $A$ and $C$ components may be correlated across traits. Each founder draws them from bivariate normals:

$$
\begin{pmatrix} A_{i,1} \\ A_{i,2} \end{pmatrix}
\sim \mathcal{N}\!\left(
\mathbf{0},\;
\begin{bmatrix}
\sigma^2_{A_1} & r_A\,\sigma_{A_1}\sigma_{A_2} \\
r_A\,\sigma_{A_1}\sigma_{A_2} & \sigma^2_{A_2}
\end{bmatrix}
\right)
$$

$$
\begin{pmatrix} C_{i,1} \\ C_{i,2} \end{pmatrix}
\sim \mathcal{N}\!\left(
\mathbf{0},\;
\begin{bmatrix}
\sigma^2_{C_1} & r_C\,\sigma_{C_1}\sigma_{C_2} \\
r_C\,\sigma_{C_1}\sigma_{C_2} & \sigma^2_{C_2}
\end{bmatrix}
\right)
$$

$$
E_{i,k} \sim \mathcal{N}(0,\; \sigma^2_{E_k}), \quad
\sigma^2_{E_k} = 1 - \sigma^2_{A_k} - \sigma^2_{C_k}
$$

where $r_A$ and $r_C$ are the cross-trait genetic and common environment correlations. The unique environment components $E_1$ and $E_2$ have cross-trait correlation $r_E$, which defaults to 0. Each founder's liability is $L_{i,k} = A_{i,k} + C_{i,k} + E_{i,k}$.

### Reproduction: mating and family structure

Population size stays at $N$ across generations. Each new generation has exactly $N$ offspring, produced by pairing males and females from the parent generation.

**Mating counts.** Each parent draws a mating count from a zero-truncated Poisson distribution, so every individual starts with at least one mating slot:

$$
n_{\text{matings},i} \sim \text{ZTP}(\lambda), \quad \lambda = 0.5 \text{ (default)}
$$

The simulation draws the truncated Poisson by rejection. It redraws any zero until every count is at least 1. Males and females draw independently. The sex with more mating slots in total then keeps a uniform random subset of its slots, of size $T = \min(\sum n_{\text{male}}, \sum n_{\text{female}})$. Slots, not persons, are removed, so some members of that sex can lose all their slots and have no mating: about 30 per generation at $N = 2{,}000$ and $\lambda = 0.5$.

**Partner pairing.** Each parent's mating count becomes that many slots. Under random mating, the default, the simulation shuffles the male slots and pairs them positionally with the female slots, giving $M = T$ couples. Under assortative mating it pairs them as described in the next section. If the same mother and father appear together twice, the simulation swaps the father of the repeat with another couple's, for at most 5 passes. Under random mating that couple is a uniformly random non-repeat. Some slot counts admit no pairing without a repeat (a female and a male with 3 of the 4 slots each), so a repeat can survive the passes. It stays as a second couple with the same parents, and the multinomial below gives it its own share of offspring. At $N = 2{,}000$ and $\lambda = 0.5$ none survived in 2,000 draws.

**Offspring allocation.** The $N$ offspring come from $B = N - K$ births, of which $K$ are MZ twin births (see [Monozygotic twins](#monozygotic-twins)). A multinomial draw with equal probabilities spreads the births over the $M$ couples:

$$
(b_1, b_2, \ldots, b_M) \sim \text{Multinomial}(B,\; 1/M, \ldots, 1/M)
$$

Each couple's children are its births plus one more for each of its twin births, and the counts sum to $N$. Each offspring's sex is a fresh $\text{Bernoulli}(0.5)$ draw, as for founders, except that the second MZ co-twin copies the first.

**Offspring order.** Each couple's children get consecutive ids, in birth order. Couples are ordered by mother id, so a mother's children with different fathers are adjacent too.

**Household assignment.** All offspring of the same mother get the same household identifier and the same $C$ draw. Without C transmission, maternal half-siblings therefore share $C$ and paternal half-siblings do not. With it, the shares change as described under [Offspring inheritance](#offspring-inheritance).

### Assortative mating

When $\text{assort}_1 \neq 0$ or $\text{assort}_2 \neq 0$, the simulation pairs individuals with correlated liabilities preferentially. The target mate correlations are $r_1 = \text{assort}_1$ for trait 1 and $r_2 = \text{assort}_2$ for trait 2.

**Single-trait case.** When only one assortment parameter is nonzero, the simulation uses a bivariate Gaussian copula. It converts each parent's liability to a rank score. The effective target correlation is $r_{\text{eff}} = \min(\sqrt{r_1^2 + r_2^2},\; 1)$. For each mating slot it draws $(z_f, z_m) \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ with $\Sigma_{12} = r_{\text{eff}}$. It sorts females and males by the weighted rank score $|r_1| \cdot \text{rank}_{1} + |r_2| \cdot \text{rank}_{2}$, then pairs them in the rank order of the bivariate normal draws. For negative assortment the simulation reverses the relevant rank order before scoring. The copula's correlation is random around a value a little under the target, and the dedup swaps move it further, so after dedup a greedy Metropolis pass swaps fathers between random pairs of couples. It keeps a swap that brings the active trait's slot-level Pearson correlation closer to its target and does not create a duplicate couple, and stops within `METROPOLIS_TOL` or after $8M$ proposals ([ADR 0032](../adr/0032-single-trait-pinning-and-pairing-records.md)).

**Both-traits case.** When both $r_1$ and $r_2$ are nonzero, the simulation targets the 4-variate mate-correlation structure of Border et al. (2022, Science) with a 4-variate Gaussian copula. It draws an ideal mate for each female from the Gaussian conditional on her two liabilities, matches real males to those draws, and then refines the pairing until the realised Pearson correlations match the target matrix. Border et al.'s released code (`xAM_sim.r` in `rborder/xAM_and_gen_corr`) also draws synthetic 4-variate Gaussian variates, with the within-person blocks set to the realised trait correlation, but matches real individuals to each half of the draws by greedy nearest-neighbour Mahalanobis matching on $(y, z, yz, y - z)$ with `MatchIt`, after inflating the cross-mate targets by a fitted multiplier. Their pairing is not one-to-one, and they do not claim jointly normal mate phenotypes. Let $\mathbf{R}_{mf}$ be the $2 \times 2$ target mate-correlation matrix:

$$
\mathbf{R}_{mf} = \begin{bmatrix} r_1 & c \\ c & r_2 \end{bmatrix}
$$

where $c = \rho_w \sqrt{|r_1 r_2|} \operatorname{sign}(r_1 r_2)$ is the cross-trait, cross-sex mate correlation implied by the within-person liability correlation $\rho_w$. You can instead give the full matrix through the `assort_matrix` parameter. Then $r_1 = R_{mf,11}$, $r_2 = R_{mf,22}$, and $c = R_{mf,12} = R_{mf,21}$. The matrix must be symmetric.

Let $\mathbf{R}_{ff}$ be the within-female cross-trait liability correlation matrix:

$$
\mathbf{R}_{ff} = \begin{bmatrix} 1 & \rho_w \\ \rho_w & 1 \end{bmatrix}
$$

The full 4-variate matrix $\boldsymbol{\Sigma}_4 = \bigl[\begin{smallmatrix} \mathbf{R}_{ff} & \mathbf{R}_{mf}^\top \\ \mathbf{R}_{mf} & \mathbf{R}_{ff} \end{smallmatrix}\bigr]$ must be positive semi-definite. Config validation checks that for every mating iteration, with the configured $\rho_w$ of that iteration's parents. This early check uses configured values only; the pairing below checks feasibility again against the realised population. The pairing then runs in two phases.

*Phase 1: Gaussian conditional draw and matching.* The simulation $z$-scores each parent's two liabilities. Let $\hat{\mathbf{R}}_{ff}$ and $\hat{\mathbf{R}}_{mm}$ be the realised cross-trait correlation matrices of the female and male slots being paired. For each female with scores $\mathbf{z}_f$ it draws a target male vector

$$
\mathbf{z}_m^{*} \sim \mathcal{N}\!\left(\mathbf{R}_{mf}^\top \hat{\mathbf{R}}_{ff}^{-1} \mathbf{z}_f,\; \hat{\mathbf{R}}_{mm} - \mathbf{R}_{mf}^\top \hat{\mathbf{R}}_{ff}^{-1} \mathbf{R}_{mf}\right)
$$

so that $(\mathbf{z}_f, \mathbf{z}_m^{*})$ is jointly normal with cross-mate correlation $\mathbf{R}_{mf}$ and the targets share the real males' distribution. The realised matrices replace $\rho_w$ here because cross-trait assortment moves the population's within-person correlation away from the configured value (to about 0.33 against a configured 0.25 in `epimight_h2_bias/am`), and targets drawn from the wrong distribution distort the joint tails. Before any draw, the simulation computes the eigenvalues of the conditional covariance $\hat{\mathbf{R}}_{mm} - \mathbf{R}_{mf}^\top \hat{\mathbf{R}}_{ff}^{-1} \mathbf{R}_{mf}$. If the smallest is below $-10^{-8}$, the realised matrices make $\mathbf{R}_{mf}$ infeasible and the replicate stops with an error that reports $\mathbf{R}_{mf}$, both realised correlations, the eigenvalue, and the mating iteration ([ADR 0024](../adr/0024-realised-assortment-feasibility.md)). The target is never adjusted. Eigenvalues between $-10^{-8}$ and 0 are treated as roundoff and clipped to zero; that tolerance is numerical policy, not a feasibility bound. Passing this check is necessary for the conditional draw; it does not prove that a one-to-one pairing of the finite population can meet every target exactly. The pairing also stops if either sex has a constant trait (standard deviation at most $10^{-12}$) or realised traits so nearly collinear that $|\hat{r}| > 1 - 10^{-6}$, since $\hat{\mathbf{R}}_{ff}$ or $\hat{\mathbf{R}}_{mm}$ is then singular. Use single-trait assortment for such populations. A sex whose slots come from at most two distinct parents, as in any two-slot population, has a constant trait or $|\hat{r}| = 1$ and stops; zero or one slot has nothing to sort and pairs directly. It whitens the targets and the real male scores with the inverse Cholesky factor of $\hat{\mathbf{R}}_{mm}$ and matches them one to one with an equal-count k-d split: both point sets are cut at the same rank, alternating between the two axes, until each cell holds one target and one male. Each male lands close to his target, so the mate liabilities are jointly normal and thresholded mate concordance matches what $\mathbf{R}_{mf}$ implies for a bivariate normal. An earlier version rank-matched males along a single projection and left the rest to phase 2. It hit the Pearson targets, but the joint tails were too heavy: at prevalence 0.1, mate concordance corresponded to a tetrachoric correlation 0.05 to 0.10 above $r_k$ (issue #34).

*Phase 2: dedup.* The match can give one couple two mating slots. For each such duplicate couple, the simulation swaps its father with the father of another slot. A slot qualifies when the swap repeats no couple: its father is not already a partner of the duplicate's mother, and its mother is not already a partner of the duplicate's father. Among those slots it takes the one whose mother is nearest in the two liabilities, and the lowest slot among equally near ones. A duplicate couple with no such slot is kept and counted in the pairing record ([ADR 0032](../adr/0032-single-trait-pinning-and-pairing-records.md) §8).

*Phase 3: greedy Metropolis refinement.* Phases 1 and 2 hit $\mathbf{R}_{mf}$ up to the sampling error of the draw and the dedup swaps. Phase 3 removes that error. The simulation proposes random pairs of male positions $(i, j)$ for swapping. It accepts a swap if the swap creates no duplicate couple and reduces the total squared error over the four elements of $\mathbf{R}_{mf}$:

$$
\sum_{k \in \{1,\, 2,\, 12,\, 21\}} (S_k + \Delta_k - T_k)^2 < \sum_{k \in \{1,\, 2,\, 12,\, 21\}} (S_k - T_k)^2
$$

where $S_1, S_2$ are the same-trait running cross-product sums, $S_{12} = \sum_m z_{f,1}^{(m)} z_{m,2}^{(m)}$ and $S_{21} = \sum_m z_{f,2}^{(m)} z_{m,1}^{(m)}$ are the cross-trait sums, $T_k = r_k \cdot M$ for the same-trait targets, and $T_{12} = T_{21} = c \cdot M$ for the cross-trait targets. Refinement stops when every per-element correlation error is below $5 \times 10^{-4}$ or after $8M$ proposals. The tolerance is `METROPOLIS_TOL` in `simace/simulation/assortment.py`, and the proposal cap is set in `simace/simulation/mating.py`.

### Monozygotic twins

$p_{\text{MZ}}$ is the MZ twin rate per birth, default 0.004. The human MZ rate is close to constant across populations, at 3.5 to 4 per 1,000 births (Smits and Monden, 2011, PLoS ONE 6(9): e25239, [doi:10.1371/journal.pone.0025239](https://doi.org/10.1371/journal.pone.0025239)). Each generation draws its number of MZ pairs as $K \sim \text{Binomial}(N,\; p_{\text{MZ}} / (1 + p_{\text{MZ}}))$, capped at $N/2$, so that $K / (N - K)$ has mean $p_{\text{MZ}}$. $K$ of the $B$ births, chosen uniformly at random, are twin births. Each couple's children have ids in birth order, so co-twins have consecutive ids, at any position in the family, and a couple can have several MZ pairs. Co-twins share the same parents, the same $A$ and $C$ values, and the same sex.

### Offspring inheritance

Each offspring inherits from both parents but grows up in a new household. Full siblings share half their additive genetic variance and all of their common environment.

**Additive genetic ($A$).** Under the infinitesimal model (Bulmer, 1971), each offspring's breeding value is the midparent value plus Mendelian sampling noise. The segregation variance is half the additive genetic variance:

$$
A_{\text{offspring},k} = \frac{A_{\text{mother},k} + A_{\text{father},k}}{2} + \epsilon_{k}
$$

$$
\begin{pmatrix} \epsilon_1 \\ \epsilon_2 \end{pmatrix}
\sim \mathcal{N}\!\left(
\mathbf{0},\;
\begin{bmatrix}
\tfrac{1}{2}\sigma^2_{A_1} & r_A \cdot \tfrac{\sigma_{A_1}}{\sqrt{2}} \cdot \tfrac{\sigma_{A_2}}{\sqrt{2}} \\
r_A \cdot \tfrac{\sigma_{A_1}}{\sqrt{2}} \cdot \tfrac{\sigma_{A_2}}{\sqrt{2}} & \tfrac{1}{2}\sigma^2_{A_2}
\end{bmatrix}
\right)
$$

The Mendelian sampling term is the random half of each parent's genome that this child received. For MZ twins the simulation copies the first twin's breeding values and sex to the second.

**Common environment ($C$).** Each household draws one bivariate $\mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_C)$ value and gives it to every child in the household. $C$ is the environment the offspring are reared in. Siblings share it because they grow up together. By default parents do not pass $C$ to children, and their own childhood environment does not carry over.

With C transmission ([ADR 0025](../adr/0025-vertical-c-transmission.md)), each child also inherits a share of each parent's $C$, within each trait:

$$
C_{\text{offspring},k} = b_{m,k}\, C_{\text{mother},k} + b_{f,k}\, C_{\text{father},k} + u_{\text{household},k}
$$

The coefficients come from `pedigree.trait{k}.C_transmission.{maternal,paternal}`, default 0, each in $[0, 1]$ with $b_m^2 + b_f^2 \le 1$. Under transmission the household draw $u$ is no longer $\mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_C)$. Its covariance is $\boldsymbol{\Sigma}_C$ minus the realised covariance of the transmitted parts in that generation, so the configured $C$ stays the total variance in expectation. Configuration loading rejects coefficient and $\boldsymbol{\Sigma}_C$ combinations that leave no feasible household covariance, such as $r_C = 1$ with unequal trait coefficients. With every coefficient 0 the draw is unchanged and a seed reproduces the same pedigree.

Under random mating with constant $C$, a relative pair shares a fraction $\gamma$ of $C$: 1 for MZ twins and full siblings, $b_m$ for mother-offspring, $b_f$ for father-offspring, $1 - b_f^2$ for maternal half-siblings, and $b_f^2$ for paternal half-siblings. Cousins and other types that mix maternal and paternal lineages have no single $\gamma$.

**Unique environment ($E$).** Each child draws $E_{i,k} \sim \mathcal{N}(0, \sigma^2_{E_k})$ independently of siblings, twins, and the other trait. Even MZ twins differ in $E$. It stands for every residual source of liability.

### Burn-in and recording

See [Simulation design, multi-generational pedigree](simulation-design.md#multi-generational-pedigree) for how $G_{\text{sim}}$, $G_{\text{ped}}$, and $G_{\text{pheno}}$ split the run into burn-in, recorded, and phenotyped generations.

The recorded pedigree has $N \times G_{\text{ped}}$ individuals with contiguous identifiers. Each row carries the generation number, the parent identifiers, the MZ twin partner if any, the household identifier, all six variance components, and both trait liabilities.

## Phenotype models

The pedigree simulation produces continuous liabilities. Real studies observe a diagnosis age or an affected status. The models below turn liabilities into those observables. Every model that applies a threshold first standardises the liability under the `standardize` mode. The default mode z-scores once across the whole phenotyped cohort. See [ACE model, standardisation](ace-model.md#standardisation) for the three modes and the per-trait hazard override.

### Proportional-hazards frailty model

This model, `frailty`, decides when disease occurs. Higher liability brings earlier onset on average. For each trait $k$, with liability $L$, the conditional hazard is:

$$
h(t \mid L) = h_0(t) \cdot \exp(\beta\,L)
$$

where $h_0(t)$ is the baseline hazard and $\beta$ scales the effect of liability on the log hazard. The cumulative hazard and survival functions are:

$$
H(t \mid L) = H_0(t) \cdot \exp(\beta\,L), \quad S(t \mid L) = \exp\!\left[-H_0(t) \cdot \exp(\beta\,L)\right]
$$

Event times come from inverse-CDF sampling. With frailty $z_i = \exp(\beta\,\tilde{L}_i)$ and $U_i \sim \text{Uniform}(0, 1]$, the event time is:

$$
t_i = H_0^{-1}\!\left(\frac{-\log U_i}{z_i}\right)
$$

Each person draws one uniform $U_i$. The frailty $z_i$ sets how fast that draw turns into onset. Higher frailty means earlier onset. Six baseline hazards are available. Each gives a different shape for how background risk changes with age:

| Model | Parameters | Baseline hazard $h_0(t)$ | Cumulative hazard $H_0(t)$ | Inverse $t = H_0^{-1}(x)$ |
|---|---|---|---|---|
| **Weibull** | scale $\lambda$, shape $\rho$ | $\frac{\rho}{\lambda}\left(\frac{t}{\lambda}\right)^{\rho-1}$ | $\left(\frac{t}{\lambda}\right)^{\!\rho}$ | $\lambda\, x^{1/\rho}$ |
| **Exponential** | rate $b$ | $b$ | $b\,t$ | $x / b$ |
| **Gompertz** | rate $b$, shape $\gamma$ | $b\,\exp(\gamma\,t)$ | $\frac{b}{\gamma}\bigl(\exp(\gamma\,t) - 1\bigr)$ | $\frac{1}{\gamma}\log\!\left(1 + \frac{x\,\gamma}{b}\right)$ |
| **Lognormal** | $\mu$, $\sigma$ | $\frac{\phi(z_t)}{\sigma\,t\,\bar{\Phi}(z_t)}$ | $-\log\bar{\Phi}(z_t)$ | $\exp\!\bigl(\mu + \sigma\,\Phi^{-1}(1 - e^{-x})\bigr)$ |
| **Loglogistic** | scale $\alpha$, shape $k$ | $\frac{(k/\alpha)(t/\alpha)^{k-1}}{1 + (t/\alpha)^k}$ | $\log\!\bigl(1 + (t/\alpha)^k\bigr)$ | $\alpha\,(e^{x} - 1)^{1/k}$ |
| **Gamma** | shape $k$, scale $\theta$ | $\frac{f_0(t)}{S_0(t)}$ | $-\log S_0(t)$ | $F_{\Gamma}^{-1}(1 - e^{-x};\, k,\, \theta)$ |

where $z_t = (\log t - \mu)/\sigma$, $\phi$ is the standard normal density, $\bar{\Phi} = 1 - \Phi$ is the normal survival function, $f_0$ and $S_0$ are the Gamma density and survival functions, and $F_{\Gamma}^{-1}$ is the Gamma quantile function.

The Weibull hazard decreases with age when $\rho < 1$, which suits early-onset disease. At $\rho = 1$ it is the exponential, with constant hazard. When $\rho > 1$ it increases, which suits late-onset disease. The Gompertz hazard rises exponentially, like age-related mortality. The lognormal and loglogistic hazards rise and then fall, which suits a disease with a peak incidence age. The Gamma hazard is a flexible alternative with similar behaviour.

The two traits use independent baseline parameters and independent uniform draws, so each trait can have its own hazard shape.

### Censoring

Not every disease event is observed. People die of other causes, are too young to have developed the disease, or were born after the study began. The censor stage models both losses.

**Age-window censoring.** Each phenotyped generation $g$ has an observation window $[a_g^L,\, a_g^R]$ during which events are observable. The oldest cohort might have $[40, 80]$ and the youngest $[0, 45]$. An individual with raw onset $t_i$ is left-censored if $t_i < a_g^L$, because onset came before observation began. The individual is right-censored if $t_i > a_g^R$, because onset came after follow-up ended. The observed time is clipped to the window:

$$
t_{\text{obs},i} = \text{clip}(t_i,\; a_g^L,\; a_g^R)
$$

A generation that should contribute family structure but no observed cases gets a zero-width window such as $[80, 80]$. No continuous onset time equals the boundary exactly, so every individual in that generation is censored. At the defaults, generations 0 to 2 use a zero-width window. Generation 5 has window $[0, 45]$, so an individual there is marked affected only if onset came before age 45.

**Competing-risk death censoring.** Each individual draws an age at death from a Weibull distribution with its own parameters $(\lambda_d, \rho_d)$:

$$
t_{\text{death},i} = \lambda_d \left(-\log U_i^{(d)}\right)^{1/\rho_d}, \quad U_i^{(d)} \sim \text{Uniform}(0, 1]
$$

If onset comes after death, $t_{\text{obs},i} > t_{\text{death},i}$, the individual is death-censored and the observed time becomes the death age. An individual is affected, $\delta_i = 1$, only if the event falls inside the age window and before death:

$$
\delta_i = \mathbf{1}[\text{not age-censored}] \;\cdot\; \mathbf{1}[\text{not death-censored}]
$$

### Simple liability-threshold model

The `simple_ltm` model classifies individuals as affected or unaffected by a liability cutoff. Use it when only case status matters and timing does not.

A prevalence $\pi_g$ for generation $g$ sets the threshold at the $(1 - \pi_g)$ quantile of the standardised liability. An individual whose standardised liability exceeds the threshold is affected:

$$
\delta_{i,k} = \mathbf{1}\!\left[\tilde{L}_{i,k} \geq \Phi^{-1}(1 - \pi_g)\right]
$$

where $\Phi^{-1}$ is the standard normal quantile function. At 10% prevalence the top 10% of the liability distribution is affected. Prevalence may be one scalar for every generation or a per-generation mapping. Cases then get an onset age from a small onset sub-model, either a fixed age or a normal draw, that is independent of liability. That onset passes through the censor stage like any other.

### Mixture cure frailty model

Many diseases affect only part of the population. The rest never become susceptible. The `cure_frailty` model (Berkson and Gage, 1952; Farewell, 1982) separates who develops the disease from when.

**Susceptibility.** A liability threshold decides case status. Given a prevalence $K$, which may be a scalar, per generation, or per sex and generation, the threshold is $\Phi^{-1}(1 - K)$. An individual whose standardised liability exceeds it is susceptible:

$$
\text{susceptible}_i = \mathbf{1}\!\left[\tilde{L}_i > \Phi^{-1}(1 - K)\right]
$$

The cure fraction is $1 - K$. Non-susceptible individuals get a sentinel event time of $10^6$, which every realistic observation window right-censors.

**Age at onset.** Among susceptible individuals only, the proportional-hazards frailty model above generates the onset age. Any of the six baseline hazards may be used:

$$
t_i = H_0^{-1}\!\left(\frac{-\log U_i}{z_i}\right), \quad z_i = \exp(\beta\,\tilde{L}_i)
$$

In the `frailty` model every individual eventually has an event. Here the frailty acts only on the susceptible subpopulation, and the same liability decides susceptibility through the threshold.

### ADuLT models

The Age-Dependent Liability Threshold (ADuLT) family has two models that share a logistic CIF age scale. `adult.ltm` applies a liability threshold for case status and a deterministic CIF mapping for onset age. `adult.cox` draws Weibull proportional-hazards raw times, ranks them, and caps cases at the target prevalence $K$. It then maps the ranks onto the same CIF age scale.

**`adult.ltm`.** The liability threshold decides case status as in `simple_ltm`. Among cases, a logistic CIF assigns the onset age. This mapping is deterministic. It is not a proportional-hazards model. The effective liability on the probit scale is:

$$
L_{\text{eff},i} = \beta \, \tilde{L}_i + \beta_{\text{sex}} \cdot \text{sex}_i
$$

Each case's cumulative incidence value is:

$$
c_i = \Phi(-L_{\text{eff},i})
$$

The model clips $c_i$ to $[\epsilon,\; K - \epsilon]$ and maps it to an onset age through the inverse logistic CIF:

$$
t_i = x_0 + \frac{1}{k} \log\!\left(\frac{c_i}{K - c_i}\right)
$$

where $x_0$ is the midpoint age and $k$ is the growth rate of the logistic curve. Higher liability gives a smaller $c_i$, because $\Phi(-L)$ decreases in $L$, and therefore earlier onset. Controls, below the threshold, get $t = 10^6$.

**`adult.cox`.** A Weibull proportional-hazards model with shape 2 generates raw event times:

$$
\tilde{t}_i = \sqrt{\frac{-\log U_i}{\exp(\beta \, \tilde{L}_i) \cdot \exp(\beta_{\text{sex}} \cdot \text{sex}_i)}}, \quad U_i \sim \text{Uniform}(0, 1]
$$

The model sorts individuals by $\tilde{t}_i$ and assigns a running cumulative incidence $c_i = \text{rank}_i / (n + 1)$. Cases are those with $c_i < K$. Their onset age is:

$$
t_i = x_0 + \frac{1}{k} \log\!\left(\frac{c_i}{K - c_i}\right)
$$

Controls, with $c_i \geq K$, get $t = 10^6$. The proportional-hazards interpretation applies to the raw time ordering. The raw survival law has $H_0(t)=t^2$ and relative hazard $\exp(\beta\,\tilde{L} + \beta_{\text{sex}}\cdot\text{sex})$. When prevalence varies by sex, generation, or both, the model ranks and assigns $c_i$ within each group, so each group hits its case rate exactly.

### Sex-specific effects

Every phenotype model accepts sex-specific effects through two mechanisms.

**Sex-specific hazard coefficient ($\beta_{\text{sex}}$).** A coefficient on the binary sex covariate, where $\text{sex} = 0$ is female and $\text{sex} = 1$ is male.

In the `frailty` and `cure_frailty` models it enters the frailty multiplicatively:

$$
z_i = \exp\!\bigl(\beta \, \tilde{L}_i + \beta_{\text{sex}} \cdot \text{sex}_i\bigr)
$$

When $\beta_{\text{sex}} > 0$, males have a uniformly higher hazard than females at the same liability, and therefore earlier onset on average.

In `adult.ltm` it enters the effective liability $L_{\text{eff}} = \beta \, \tilde{L} + \beta_{\text{sex}} \cdot \text{sex}$, which shifts the cumulative incidence mapping. In `adult.cox` it enters the raw Weibull time's divisor as $\exp(\beta_{\text{sex}} \cdot \text{sex})$.

**Sex-specific prevalence.** The models that take a prevalence, `cure_frailty`, both ADuLT models, and `simple_ltm`, accept it per sex or per sex and generation:

$$
K_i = \begin{cases} K_{\text{female}} & \text{if } \text{sex}_i = 0 \\ K_{\text{male}} & \text{if } \text{sex}_i = 1 \end{cases}
$$

Each sex-specific value may itself be a per-generation mapping. That gives sex-specific thresholds and case rates, as seen in many real conditions.

## Ascertainment

After phenotyping and censoring, the ascertainment stage reduces the full population to the analysis dataset. See [ADR 0001](../adr/0001-unified-ascertainment-stage.md). It applies two steps to IDs rather than to weights. Weights would cancel silently under a fixed-size weighted draw.

**Step 1: uniform dropout.** A dropout rate $d \in [0, 1)$ sets the fraction to remove. The stage deletes $n_{\text{drop}} = \mathrm{round}(N_{\text{total}} \cdot d)$ individuals uniformly at random, without regard to trait, sex, or generation. Any `mother`, `father`, or `twin` reference to a removed individual becomes $-1$.

**Step 2: case-weighted draw.** From the post-dropout pool the stage draws $N_{\text{sample}}$ individuals. When the case-ascertainment ratio $\alpha = 1$ the draw is uniform. Otherwise each individual's sampling probability is:

$$
p_i = \frac{w_i}{\sum_j w_j}, \quad w_i = \begin{cases} \alpha & \text{if } \delta_{i,1} = 1 \\ 1 & \text{otherwise} \end{cases}
$$

With $\alpha > 1$ the sample overrepresents cases, like a case-control design. With $\alpha < 1$ it underrepresents them. With $\alpha = 0$ it contains only controls.

The output pedigree is the ancestor closure of the sampled IDs within the post-dropout pedigree. Every parent reachable through an unbroken chain of links is kept. The stage then rewrites any remaining dangling twin reference to $-1$, so kinship and relationship-pair extraction work on the analysis dataset.

Validation is unaffected. It reads `pedigree.parquet`, the recorded pedigree, which ascertainment does not rewrite.

## Validation via statistical analysis

### Relationship pair extraction

Before computing correlations, Analyze groups individuals into pairs by relationship type. The correlation within each group is what identifies genetic and environmental effects.

Pair extraction lives in the external [`pedigree-graph`](https://github.com/rwaples/pedigree-graph) package. `PedigreeGraph` reads the mother and father columns and classifies sibling pairs directly from them. Full siblings share both a known mother and a known father. Maternal half-siblings share a known mother and are not full siblings. Paternal half-siblings share a known father and are not full siblings. Twin pairs come from the twin column and are excluded from the sibling counts. Parent-offspring pairs are the mother and father links themselves.

For the remaining categories, the Rust row-streaming engine walks represented
parent links and classifies each pair under its closest category. Shared
ancestor multiplicity distinguishes links through a mated pair from half or
lineal links. The registry `RELATIONSHIPS` defines 23 categories by their
`(up, down, ancestor_count)` paths, with `up >= down`. The full table is in
[Simulation design](simulation-design.md#pedigree-relationship-types). A view,
such as the post-ascertainment subset, returns only pairs whose two members are
in the view, using view row numbers.

### Tetrachoric correlation estimation

Binary phenotypes underestimate the association between relatives because they discard how far each person sits above or below the threshold. The tetrachoric correlation corrects for that by assuming a bivariate normal liability underneath.

For each relationship type the stats computation assumes that the observed dichotomy arises from $(L_1, L_2) \sim \text{BVN}(0, 0, 1, 1, r)$. With thresholds $t_k = \Phi^{-1}(1 - \hat{\pi}_k)$ from the observed prevalences, the four cell probabilities of the $2 \times 2$ table are:

$$
P_{11}(r) = P(L_1 > t_1,\; L_2 > t_2 \mid r)
$$

and likewise for $P_{10}, P_{01}, P_{00}$. The fit is `pg_phenotype.correlation.tetrachoric`, called through `simace.analysis.stats.tetrachoric_from_table`. With the thresholds fixed at their estimates, $\hat{r}$ minimises the negative log-likelihood:

$$
-\ell(r) = -\sum_{(a,b) \in \{0,1\}^2} n_{ab} \log P_{ab}(r)
$$

over $r \in (-0.9999, 0.9999)$, by Newton's method with a bounded Brent fallback. For the pairwise sections a parent-offspring pair enters the table once, offspring then parent, and a symmetric category's pair enters in both orders, so its fit has one threshold and its cross-trait fit reads trait 1 of each member against trait 2 of the other. The standard error is the sandwich of the two-step estimating equations (thresholds, then $r$), so it includes the uncertainty in the thresholds. In the pairwise sections two pairs are in one cluster when they share a member or their most recent common ancestor, so a sibship of three or more is not counted as independent pairs (pg-phenotype's Relative-Pair Correlation; [ADR 0037](../adr/0037-clustered-tetrachoric-se-and-its-calibrated-test.md)). The SE is null at a boundary fit, and in every pairwise entry when the scenario sets `analysis.pairwise_se: none`, which skips the two passes the SE takes, or when the sample is too large for pg-phenotype's 1 GiB memory budget (between 500,000 and 5,000,000 individuals in the bench scenarios); $r$ is the same either way. Across the 600 replicates of `config/se_calibration.yaml`, at 60,000 individuals a sample, the SD of $\hat{r}$ across replicates over the root-mean-square SE was 0.86 to 1.24 per scenario and category in the pooled sections (median 1.01), and 0.98 to 1.07 pooled over scenarios, over the cells with at least 20 expected concordant pairs; with one cluster per pair, the SE simACE reported before, it was 1.00 to 1.65 (median 1.24). In smaller samples the SE reads low in some cells: at 3,000 individuals the scenario medians of that ratio reach 1.16. The `tetrachoric_se` calibrated test checks the ratio from 60,000 individuals up ([Tetrachoric SE](#tetrachoric-se)). `cross_trait_tetrachoric.same_person`, one row per person, keeps the every-row SE; its rows are relatives, and the SD of $\hat{r}$ was 0.98 to 1.16 times its mean (median 1.12). Were the thresholds known, the Fisher information would be $I(r) = n \cdot \phi_2(t_1, t_2; r)^2 \sum_{(a,b)} 1 / P_{ab}(r)$, where $\phi_2$ is the bivariate normal density; on pg-phenotype's gate tables the sandwich SE is 1.00 to 1.15 times the SE that implies. A table with an empty cell has its maximum at $|r| = 1$, where $r$ is not identified. The fit stops somewhere on the flat likelihood, sometimes well short of the bound ($-0.90$ for $n_{11}, n_{10}, n_{01}, n_{00} = 0, 7, 3, 100$), and is flagged as a boundary fit, as is any fit within $10^{-3}$ of the bound; $r$ is reported and the SE is withheld. The fit takes every table in one orientation across swaps and relabelings, so the order of the two relatives cannot move that stopping point. The estimate answers one question. Given the concordance pattern among relatives, what liability correlation is most likely?

### Pairwise Weibull survival correlation estimation

When the phenotype is a censored onset time rather than a binary outcome, the tetrachoric estimate is biased. It ignores when events occurred and which observations were censored. The pairwise Weibull estimator uses the event times and censoring indicators directly. It lives in fitACE, in `fitace_frailty.weibull_mle`, and is described here because it is the reference estimator for censored phenotypes.

For a pair $(i, j)$ with liabilities $(L_i, L_j) \sim \text{BVN}(0, 0, 1, 1, r)$, the pairwise likelihood is:

$$
\mathcal{L}(r) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty}
g(t_i, \delta_i \mid L_i)\; g(t_j, \delta_j \mid L_j)\;
\phi_2(L_i, L_j;\, r)\; dL_i\, dL_j
$$

where $g(t, \delta \mid L) = h(t \mid L)^\delta \cdot S(t \mid L)$ is the individual Weibull contribution, the hazard for an event and the survival for a censored observation. The estimator evaluates the integral by two-dimensional Gauss-Hermite quadrature in the probabilist's convention with $n_q$ nodes per dimension. With the Cholesky substitution $L_i = x_m$ and $L_j = r\,x_m + \sqrt{1 - r^2}\,x_n$, the integral becomes:

$$
\mathcal{L}(r) \approx \sum_{m=1}^{n_q} \sum_{n=1}^{n_q}
w_m\, w_n\;
g(t_i, \delta_i \mid x_m)\;
g(t_j, \delta_j \mid r\,x_m + \sqrt{1-r^2}\,x_n)
$$

The integral is needed because liabilities are unobserved. The estimator integrates over every liability pair, weighted by the bivariate normal probability that the pair would produce the observed data.

The estimator applies log-sum-exp stabilisation per pair to avoid overflow. It minimises the total negative log-likelihood over all pairs for $r \in (-0.999, 0.999)$ by bounded scalar optimisation. The standard error comes from the numerical Hessian by a central second difference with step $h = 10^{-4}$:

$$
\hat{d}^2 = \frac{-\ell(\hat{r} + h) - 2(-\ell(\hat{r})) + (-\ell(\hat{r} - h))}{h^2}, \quad
\text{SE}(\hat{r}) = \frac{1}{\sqrt{\hat{d}^2}}
$$

Numba compiles the inner likelihood loop and parallelises it over pairs with `prange`. A NumPy fallback runs when Numba is absent.

### Heritability estimation

With a correlation for each relationship type, heritability follows from twin-study logic.

Falconer's formula estimates narrow-sense heritability from the liability correlations of MZ pairs and of full-sibling pairs, which stand in for DZ twins:

$$
\hat{h}^2 = 2(\hat{r}_{\text{MZ}} - \hat{r}_{\text{DZ}})
$$

The expected MZ correlation is $A + C$ and the expected full-sibling correlation is $\tfrac{1}{2}A + C$, so $\hat{h}^2 \approx A$. The extra resemblance of MZ pairs over full siblings comes from their extra genetic sharing, and twice that gap is the heritability. Parent-offspring regression gives a second estimate. The slope of offspring liability on midparent liability equals $A$ under the infinitesimal model.

With C transmission, the expected liability correlation of a relative pair is $(2\phi A + \gamma C) / V_P$, where $\phi$ is the kinship coefficient, $\gamma$ the shared fraction of $C$ from [Offspring inheritance](#offspring-inheritance), and $V_P = A + C + E$. MZ twins and full siblings still share all of $C$, so Falconer's formula is unaffected. The midparent-offspring slope becomes $(A + (b_m + b_f) C) / V_P$, so parent-offspring regression overstates $h^2$. These closed forms hold under random mating with scalar $C$ and $E$. Elsewhere, and for lineage-mixed types, Analyze records the realised per-relationship covariances of $A$ and $C$ in the recorded pedigree before ascertainment, under `truth.recorded_pedigree.traits.trait{t}` in `report.yaml`.

The true liability-scale heritability in `report.yaml` is $\mathrm{Var}(A) / \mathrm{Var}(A + C + E)$ in the first recorded generation. The denominator is the variance of the summed liability, not the sum of component variances, because assortative mating combined with C transmission gives $A$ and $C$ a covariance.

## Validation checks

Every simulated individual has known parameters, so every output can be checked against expectation. Validation confirms both that the code works and that the estimators do.

The Analyze stage calls `simace.analysis.quality` to run ten quality-check families on each replicate:

- **Structural** (`validate_structural`). Identifiers are contiguous. Parent references are valid IDs or $-1$ for founders. Mothers are female and fathers are male. The sex ratio lies in $[0.45, 0.55]$.
- **Statistical** (`validate_statistical`). Founder variances of $A$, $C$, and $E$ match the configured values. The cross-trait correlations $r_A$ and $r_E$ match; the total variance and $r_C$ are reported, and `simace validate` tests them ([Recorded generation 0](#recorded-generation-0)). $C$ is identical within households, recorded generation 0 included, or within mating pairs when the paternal transmission coefficient is nonzero. $E$ is uncorrelated between siblings.
- **C transmission** (`validate_c_transmission`). The OLS regression of child $C$ on mother and father $C$ recovers $b_m$ and $b_f$ within four cluster-robust standard errors, clustered by maternal household, with a floor of $10^{-6}$. A trait with no transmission is not checked.
- **Twins** (`validate_twins`). Twin pointers are symmetric. MZ pairs share parents, $A$ values within floating-point tolerance, and sex. Under the standard mating model the observed twin rate matches $p_{\text{MZ}}$.
- **Half-sibs** (`validate_half_sibs`). The half-sibling structure matches the mating-pair model. The half-sib $A$, liability and paternal half-sib shared-$C$ correlations are measured, not checked; the calibrated tests below test the inheritance behind them ([ADR 0029](../adr/0029-inheritance-tests-score-residuals.md)).
- **Heritability** (`validate_heritability`). The heritability estimates for both traits recover the configured $A$. The full-sib $A$ correlation is measured, not checked.
- **Population** (`validate_population`). Each generation has $N$ individuals. The number of recorded generations is $G_{\text{ped}}$. Mean offspring per mother is near $N / n_{\text{females}}$.
- **Assortative mating** (`validate_assortative_mating`). The Pearson correlations of mother and father liability, and of their $A$, per trait and pooled over every Mating Pair, are measured, not checked; `simace validate` tests the mate correlations against their targets per parents' generation ([Mate correlation](#mate-correlation)).
- **AM equilibrium** (`validate_am_equilibrium`). Under assortative mating, the final-generation $\mathrm{Var}(A)$ matches the infinitesimal-recursion prediction. Combined with C transmission $\mathrm{Var}(A)$ is measured but not checked, because the recursion omits the $A$-$C$ covariance that assortment then induces.
- **Consanguinity** (`validate_consanguineous_matings`). Consanguineous matings are detected, and the resulting shortfall in distinct grandparents is reconciled.

Correlation checks use a tolerance of four standard errors with a floor of 0.05. See `_corr_tolerance` in `simace.analysis.quality._common`.

### On-demand checks

A check's placement follows what its failure means, not its cost ([ADR 0028](../adr/0028-analyze-validate-boundary.md)). A quality check fails only when the rep is wrong: an invariant, or a gross-error floor that a correct simulation essentially never crosses. Analyze runs those on every rep. A **calibrated test** has a designed false-positive rate, so one rep's result is one draw and its verdict is decided across reps. `simace run` never runs one; `simace validate <scenario|folder>` does, on complete reps (`simace.analysis.validate.on_demand`). Each rep's `validation.yaml` holds the test's cells and their z, and no pass. `simace validate` then decides each scenario's verdict, and a folder's when the folder is the target, as one Bonferroni family at a familywise 5% (`simace.analysis.validate.verdict`), and writes `validation_summary.yaml`. A test with fewer reps than its minimum is `insufficient`, never pass. The folder's family holds every scenario's tests plus each test pooled per cell across the scenarios. It is the verdict to cite, and its pooled tests are insufficient when two scenarios' rep seed ranges overlap. There are six calibrated tests, each with a verdict that needs 20 reps:

- **Onset τ** (`run_onset_tau`). For each `frailty` trait, Kendall's τ between relatives' raw onsets in the phenotyped population matches its realized expectation, per relationship type (MZ, FS, MHS, PHS, MO, FO), and within-person between $t_1$ and $t_2$ when both traits are frailty. It has no tolerance floor.
- **Mendelian residual** (`run_mendelian_residual`). For each trait with $A > 0$, $A$ minus the midparent is uncorrelated between full sibs, maternal half-sibs and paternal half-sibs, and its variance is half the configured $A$ ([Sibling inheritance](#sibling-inheritance)).
- **Household draw** (`run_household_draw`). For each trait with $C > 0$, $C - b_m C_{\text{mother}} - b_f C_{\text{father}}$ is uncorrelated between paternal half-sibs.
- **Total variance** (`run_total_variance`). For each trait, $\mathrm{Var}(A + C + E)$ over recorded generation 0 matches $A + C + E$ ([Recorded generation 0](#recorded-generation-0)).
- **Cross-trait $r_C$** (`run_cross_trait_rc`). $r(C_1, C_2)$ over recorded generation 0 matches $r_C$.
- **Mate correlation** (`run_mate_correlation`). For each parents' generation, the mate correlations of liability match the iteration's assortment target ([Mate correlation](#mate-correlation)).

### Onset τ

The frailty model sets a raw onset $T = H_0^{-1}(E\,e^{-\eta})$ with $E \sim \text{Exp}(1)$ and linear predictor $\eta = b(L - m) + \beta_{\text{sex}} \cdot \text{sex}$. Kendall's τ is unchanged by an increasing transform of either onset, so onset τ does not depend on the baseline hazard $H_0$. Given $\eta$, onsets order as independent exponentials $V_i = E_i / \lambda_i$ with $\lambda_i = e^{\eta_i}$. Two relationship pairs $(x, y)$ and $(x', y')$ with four distinct members are then concordant in expectation

$$
\mathrm{E}\big[\operatorname{sign}(T_x - T_{x'})\,\operatorname{sign}(T_y - T_{y'}) \mid \eta\big]
= \tanh\!\tfrac{\eta_x - \eta_{x'}}{2}\,\tanh\!\tfrac{\eta_y - \eta_{y'}}{2},
$$

because $\log E_a - \log E_b$ is standard logistic. A comparison in which the two pairs share a person has a closed Plackett–Luce form instead: the shared person must fall between the other two. With equal $\eta$ that expectation is $-1/3$. The average over every comparison the statistic counts is the **realized onset-τ expectation**, the check's target. Averaging the four-person form over bivariate normal $\eta$ with standard deviations $s_1, s_2$ and correlation $r$ gives `tau_oracle(s1, s2, r)` $= \mathrm{E}[\tanh(s_1 X/2)\tanh(s_2 Y/2)]$, with $(X, Y)$ normal, variances 2 and correlation $r$. Its limits are 0 at $s = 0$ and $(2/\pi)\arcsin r$ as $s \to \infty$. The atlas plots it as the τ–$r$ curve, but it is not scored: it is exact only for normal $\eta$ with one $r$ across a cell.

`simace validate` regenerates the phenotyped population's raw onsets from the rep's recorded pedigree, its seed and its phenotype settings: the phenotype stage is deterministic in the seed, so these are the onsets the cohort stage drew, in float64 and before ascertainment. It then computes every cell (`simace.analysis.stats.onset_tau`) and scores it.

- **Statistic.** τ-a over all pairs of entries, ties counting 0. A symmetric type enters both orientations of each pair, and an entry's comparison with its own mirror is excluded.
- **Target.** For four-person comparisons the target is summed directly up to 2,000 entries. Above that it uses a second-order Taylor expansion over a binned grid of $(\eta_x, \eta_y)$, whose error is at most $0.1796\,h^3$ per term for grid width $h$; the grid is refined until that bound is 1% of the SE. Comparisons that share a person are enumerated exactly.
- **SE.** Given $\eta$, only the onset draws are random, and they are independent across people. Per-entry influences, observed minus expected concordance, are summed over the connected components of the cell's pair graph and the sums squared. The estimate is never negative and is 0 for a single component.
- **Cap.** A cell over 100,000 entries is scored on a seeded subset of whole components; the report gives the sampled fraction. When a category is expected to exceed the cap, its pairs are extracted only within sampled families (one mother's children, one father's, or one lineage).
- **Gates.** A cell is scored when its entry-weighted effective number of components is at least 100 and its tie share plus numerical bound is at most $0.05\,\mathrm{SE}$. Otherwise it is reported as information with the reason.
- **Per-rep bound.** A scored cell records $z = (\hat\tau - \tau^*)/\mathrm{SE}$. The rep records its largest $|z|$ and the Bonferroni bound $\Phi^{-1}(1 - 0.025/K)$ over its $K$ scored cells: 2.89 at $K = 13$. A correct simulation exceeds the bound in about 5% of reps, so a rep records no pass; `simace validate` decides the verdict across reps ([ADR 0028](../adr/0028-analyze-validate-boundary.md)).
- **Verdict.** With at least 20 reps, and each test at $\alpha = 0.05 / n_{\text{tests}}$ of its family, each cell's $n$ scored z across reps pass two tests: the mean z lies within $\Phi^{-1}(1 - \alpha/2)/\sqrt{n}$, and $\mathrm{SD}^2 (n - 1)$ lies within the $\chi^2_{n-1}$ quantiles at $\alpha/2$ and $1 - \alpha/2$. The number of reps whose largest $|z|$ exceeds their per-rep bound is at most the binomial(reps, 0.05) quantile at $1 - \alpha$. A cell must be scored in at least 95% of the reps; that coverage is a requirement and does not count as a test. A folder verdict adds the mean-z and SD-z tests of each cell over every scenario's reps pooled. Five scenarios of 13 cells give $5 \times 27 + 26 = 161$ tests.

See [ADR 0027](../adr/0027-onset-tau-check.md) for the rejected alternatives and the measurements behind them.

### Sibling inheritance

The simulator gives a child $A = \tfrac12(A_{\text{mother}} + A_{\text{father}}) + m$, where the **Mendelian residual** $m$ has variance $A/2$ for the configured founder $A$, whatever the parents' realized variance, and is drawn independently for each child except that MZ co-twins share one draw. It gives a child $C = b_m C_{\text{mother}} + b_f C_{\text{father}} + u$, where the **household draw** $u$ is one draw per household (per mother) and independent between households. These targets hold under every mating model, assortment and transmission, so no cell is skipped as having no closed form. Relative correlations of $A$ and $C$ themselves are not tested: their nominal targets assume the parents' realized variance equals the configured one, a shift that moves every sibling pair of a generation together and that no family cluster sees ([ADR 0029](../adr/0029-inheritance-tests-score-residuals.md)).

`simace validate` reads the rep's recorded pedigree and its parameters from `report.yaml` (`simace.analysis.validate.inheritance`). A residual is defined where both parents are pedigree rows.

- **Cells.** `mendelian_residual`: `trait{t}_FS`, `trait{t}_MHS`, `trait{t}_PHS` (Pearson correlation of $m$, expected 0) and `trait{t}_variance` (variance of $m$ over the non-founders with one member of each MZ pair, expected $A_t/2$). `household_draw`: `trait{t}_PHS` (Pearson correlation of $u$, expected 0). A trait with that component configured 0 has no cell.
- **SE.** The correlations take pg-phenotype's cluster sandwich SE, which joins two pairs that share a member or their most recent common ancestor. The variance takes the asymptotic iid SE $\sqrt{(m_4 - s^4)/n}$.
- **Status.** A cell is scored with $z = (\text{observed} - \text{expected})/\mathrm{SE}$; information, with the reason, when it has fewer than 100 pairs (residuals) or no SE; or not applicable when the residual's SD is below $10^{-5}$ of its component's, as when C transmission leaves no household draw. Not-applicable reps are left out of the coverage requirement.
- **Linked households.** Two paternal half-sib pairs from the same two households, linked through two different fathers, repeat one product of household draws but share no member or ancestor, so the SE misses that dependence. Each `household_draw` cell records the share of its pairs in such household pairs (`linked_household_share`); it was at most 0.06% in the evidence reps.
- **Per-rep bound and verdict.** As for onset τ: the rep records its largest $|z|$ and $\Phi^{-1}(1 - 0.025/K)$ over its $K$ scored cells, and the verdict applies the same mean-z, SD-z, reps-over-bound and coverage rule across reps.

### Recorded generation 0

The rows with no recorded parents are **recorded generation 0**, the offspring of iteration $\text{burnin} = G_{\text{sim}} - G_{\text{ped}}$, not the iteration-0 founders. They keep their households: householdmates share $C$ and their mother's contribution to $A$. Iteration $i$ draws $C$ and $E$ with that iteration's variances, so recorded generation 0 has the $E$ of index burnin ([ADR 0030](../adr/0030-generation0-total-variance-and-rc-tests.md)).

`simace validate` reads the rep's recorded pedigree and its parameters from `report.yaml` (`simace.analysis.validate.generation0`).

- **Cells.** `total_variance`: `trait{t}_total`, the ddof-0 variance $m_2$ of $x = A_t + C_t + E_t$ against $V_0 = A_t + C_t + E_t[\text{burnin}]$. `cross_trait_rC`: `rC`, the Pearson $r(C_1, C_2)$ over every row against $r_C$.
- **SE.** Both are sandwiches clustered on `household_id`. For the variance, $\psi_i = (x_i - \bar x)^2 - m_2$ and $\mathrm{SE}_{\text{obs}} = \sqrt{\sum_h (\sum_{i \in h} \psi_i)^2}/n$; the cell is scored on the relative scale, $z = (m_2/V_0 - 1)/(\mathrm{SE}_{\text{obs}}/m_2)$, because $\mathrm{SE}_{\text{obs}}$ grows with $m_2$ and the studentized z skews negative at $N = 1{,}000$. For $r$, $\psi_i = z_{1i} z_{2i} - \tfrac{r}{2}(z_{1i}^2 + z_{2i}^2)$ on the standardized components.
- **Not applicable.** Both tests leave the verdict under any C transmission, where the fresh draw is sized against the transmitted part. `total_variance` also leaves under assortative mating on either trait in any iteration up to burnin (rA carries one trait's assortment into the other's $A$; Wright–Fisher ignores assortment); $r_C$ is unaffected, since each household's $C$ is a fresh draw. `cross_trait_rC` also leaves when $C_1$ or $C_2$ is configured 0 or $|r_C| = 1$. A cell with $V_0 = 0$ is not applicable.
- **Information.** A cell with fewer than 100 households, a non-finite estimate, or no positive SE, including an observed zero variance with $V_0 > 0$.
- **Blind spot.** Paternal half-sibs in different households share a father who is an unrecorded burn-in row; the household cluster misses that dependence (SD z up to 1.16 in the evidence reps).
- **Per-rep bound and verdict.** As for onset τ.

### Mate correlation

A recorded mating iteration's parents are one generation $g$ of the pedigree, and its **Mating Pairs** are the distinct (mother, father) of the generation $g + 1$ rows whose parents are both pedigree rows. Each iteration pairs parents in one of three ways ([Assortative mating](#assortative-mating)). When both traits assort, Metropolis refinement pins the four slot-level correlations over all $M$ couples to $\mathbf{R}_{mf}$ within `METROPOLIS_TOL`. When one trait assorts, it pins that trait's correlation the same way. When neither does, a shuffle pairs them. The simulate stage records each iteration's pairing in the rep's `mating.yaml`: its mode and, for assortment, the final errors against the targets and whether they are within `METROPOLIS_TOL`. Allocation then gives the $N_c$ children of generation $g + 1$ to the couples multinomially, so the $n$ couples with a child are a subset of the $M$, every $n$-subset equally likely ([ADR 0031](../adr/0031-mate-correlation-calibrated-test.md)).

`simace validate` reads the rep's recorded pedigree, its parameters from `report.yaml` and its pairing records from `mating.yaml` (`simace.analysis.validate.mate_correlation`).

- **Cells.** Per parents' generation $g$: `g{g}_liability1` and `g{g}_liability2`, the Pearson correlation of mother and father liability, and on iterations where both traits assort `g{g}_cross_12` and `g{g}_cross_21` (mother's trait 1 with father's trait 2, and the reverse). The target is the iteration's nominal one, from `assort` or `assort_matrix` and that iteration's C and E.
- **SE.** The iid delta-method sandwich over the pairs' standardized liabilities $u$ (mother) and $v$ (father): $\psi_i = u_i v_i - \tfrac{r}{2}(u_i^2 + v_i^2)$, $\mathrm{SE} = \sqrt{\sum \psi_i^2}/n$. On an assortative iteration the population correlation of each assorting cell is fixed, so the SE takes the finite-population factor $\sqrt{1 - \hat p}$, $\hat p = n/\hat M$, where $\hat M$ solves $n = \hat M\,(1 - (1 - 1/\hat M)^{N_c})$; at $n = N_c$ there is no finite root and the factor is 1.
- **Not applicable.** The whole test, when no recorded iteration of the standard mating model assorts on either trait (Wright–Fisher pairs at random). A cell, when it is **induced**: the trait does not assort in that iteration while the other does, so its correlation comes through $\rho_w$, which assortment moves away from the configured value its target uses (z near +5 in the stress design). Also a cell whose trait has $A$, $C$ and $E$ all configured 0; a cell with 1 to 249 Mating Pairs; and an assorting cell whose SE at the target, $(1 - \rho^2)/\sqrt{n} \cdot \sqrt{1 - \hat p}$, is under four times `METROPOLIS_TOL` (about $N > 300{,}000$), since the stopping error does not shrink with $N$.
- **Information.** A cell with zero Mating Pairs where the simulator recorded matings, a constant side the configuration does not explain, a non-finite liability, or no positive SE. Also a cell that would otherwise be scored, on an iteration whose pairing record says the pairing missed its target after the swaps and dedup ([ADR 0032](../adr/0032-single-trait-pinning-and-pairing-records.md)).
- **Columns.** `cell_names` covers generations 0 to 11. Later generations are scored and judged, and drawn on the test's own atlas page, but get no `report_summary.tsv` column.
- **Per-rep bound and verdict.** As for onset τ.

### Tetrachoric SE

`simace validate` copies each pairwise tetrachoric entry of the rep's `report.yaml` into a cell: its $\hat r$ and its clustered SE (`simace.analysis.validate.tetrachoric_se`; [ADR 0037](../adr/0037-clustered-tetrachoric-se-and-its-calibrated-test.md)). The test is of the SE, so a cell has no expected value and no z.

- **Cells.** One per relationship category `{code}`: `trait{t}_{code}` (`tetrachoric`), `gen{g}_trait{t}_{code}` (`tetrachoric_by_generation`), `{sex}_trait{t}_{code}` (`tetrachoric_by_sex`) and `cross_{code}` (`cross_trait_tetrachoric.cross_person`). The within-person sections have none.
- **Not applicable.** The whole test, for a rep whose analysis sample has fewer than 60,000 individuals: its acceptance passed at that size, and in smaller samples the SE reads low in some cells. Also for a rep whose report holds no clustered SE (`cross_trait_tetrachoric.pairwise_se` is `none` or absent). A cell, with fewer than 20 expected concordant affected pairs, $n_{\text{pairs}} K_a K_b$, where $K$ is the sample prevalence of each trait (the generation's for a by-generation cell). Below 5, some replicates of a cell report no SE, and from 5 to 20 $\hat r$ across replicates has heavier tails than the normal the $\chi^2$ bound assumes.
- **Information.** An applicable cell whose entry has no $\hat r$ or no SE, such as a boundary fit.
- **Verdict.** Per scenario and cell, over the $n$ reps that scored it: $T = (n - 1)\, s_r^2 / \overline{\mathrm{SE}^2}$, the variance of $\hat r$ across reps over the mean squared SE, within the $\chi^2_{n-1}$ quantiles at $\alpha/2$ and $1 - \alpha/2$. The record `sd_z` holds $\sqrt{T/(n-1)}$, the SD of $\hat r$ over the root-mean-square SE: above 1 the SE is too small. A cell that applies in fewer than 20 reps of a scenario is left out, a scenario in which no cell applies in any rep leaves the verdict, and one with applicable cells but none in 20 reps is insufficient. Pooled over a folder's scenarios, $T$ and its degrees of freedom are summed, each scenario with its own mean and SEs. Coverage is required as for the other tests; there is no mean-z test and no per-rep bound. At the acceptance folders' $\alpha$ a 100-rep cell fails outside about 0.73 to 1.29.

## Implementation

`simace` is an installable Python package. NumPy does the vectorised array work, SciPy the optimisation and special functions, Polars the DataFrames at every stage boundary (ADR 0015), and Numba the compiled kernels for phenotype inversion, assortative mate matching and Metropolis sweeps. Relationship extraction uses the Rust row-streaming engine in `pedigree-graph`. The `simace run` command runs each stage in its own process, with per-scenario configuration and a per-replicate seed of the scenario seed plus the replicate number minus one. All random draws use NumPy's PCG64 generator through `numpy.random.default_rng` with explicit seeds.

## Assumptions and limitations

Each assumption below shapes what the results can say.

**No gene-environment interaction.** Liability is additive, $L = A + C + E$, with no interaction terms. If the real data-generating process has gene-environment interaction or gene-environment correlation, an ACE decomposition absorbs them into the additive components and biases the variance estimates.

**Cross-trait unique environment correlation defaults to zero.** $E_1$ and $E_2$ are independent across traits unless `rE` is set. The default scenarios therefore do not model trait pairs whose individual-specific exposures, such as shared lifestyle factors, correlate beyond what $A$ and $C$ capture.

**No environmental transmission across generations by default.** Each household draws $C$ afresh, and nothing carries over from the parents' $C$. That is the standard ACE assumption. It leaves out the persistence of socioeconomic status, neighbourhood, and culture that can inflate parent-offspring resemblance in real populations. C transmission adds that persistence as a share of the parents' $C$. It does not model transmission from the parents' phenotype, a co-residence environment shared with the parents, or coefficients that change across generations. Estimators that build their $C$ structure from the household alone, including fitACE, are misspecified on transmission scenarios by design.

**Fixed population size.** Every generation has exactly $N$ individuals. There is no growth, decline, bottleneck, or migration, so nothing changes the effective population size or introduces stratification.

**Tetrachoric bias under censoring.** When affected status comes from a frailty model with age-window and death censoring, observed prevalence differs from uncensored prevalence, and tetrachoric correlations from the censored binary outcome are attenuated. For censored phenotypes prefer the pairwise Weibull estimator, whose likelihood accounts for censoring.

## Data types and memory

The pedigree uses narrow dtypes to keep large populations in memory:

- **int32** for person identifiers: `id`, `mother`, `father`, `twin`, and `household_id`. That allows up to $2.1 \times 10^9$ individuals. A guard at simulation start rejects $N \times G_\text{ped}$ above the int32 maximum.
- **int32** for `generation`, matching the ID columns.
- **int8** for `sex`.
- **float32** for the variance components $A_1, C_1, E_1, A_2, C_2, E_2$. About seven significant digits, enough for draws from unit-variance distributions.
- **float64** for the liabilities $L_1$ and $L_2$, which every phenotype model reads.

Code that encodes a pair $(i, j)$ as one key, $i \times \text{max\_id} + j$, for duplicate detection or set subtraction casts to int64 first, because $\text{max\_id}^2$ overflows int32.
