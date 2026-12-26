# BioAudit-Safe: Formal Theoretical Framework for `CAS-SAE`

## Problem Setup: Twilight-Zone Cross-Kingdom Bio-Auditing
Let $x = (x_1, \dots, x_L) \in \mathcal{A}^L$ be a biological sequence of length $L$, and let $h^{(l)}(x) = [h_1^{(l)}, \dots, h_L^{(l)}]^\top \in \mathbb{R}^{L \times d}$ denote the residue-level hidden states at layer $l$ of a biological foundation model (e.g., ESM-2).
We audit whether $x$ belongs to a target functional superfamily $\mathcal{F}$ under **cross-kingdom twilight-zone shift** ($<30\%$ max pairwise global sequence identity to every training positive).

### Generative Model of Residue Representations
Each residue representation $h_i \in \mathbb{R}^d$ decomposes as
$$h_i = \underbrace{\mathbb{I}[i \in \mathcal{M}(x)]\,\mu_f}_{\text{conserved catalytic/binding motif}} + \underbrace{\delta_{\mathrm{tax}}(x)}_{\text{clade/composition nuisance} \in \mathcal{U}_{\mathrm{nuis}}} + \underbrace{\varepsilon_i}_{\text{isotropic noise } \mathcal{N}(0, \sigma^2 I_d)},$$
where $\mathcal{M}(x) \subset \{1,\dots,L\}$ is the conserved functional core with sparsity ratio $r = |\mathcal{M}(x)| / L \ll 1$ (typically $r \in [0.02, 0.08]$ in enzymes), and $\mathcal{U}_{\mathrm{nuis}} = \mathrm{span}(U_{\mathrm{nuis}})$ is a $d_{\mathrm{nuis}}$-dimensional background subspace capturing taxonomic, length, and amino-acid composition variance.

---

## Theorem 1 (Motif-Localization SNR Separation under Twilight-Zone Dilution)
Let $P_\perp = I_d - U_{\mathrm{nuis}} U_{\mathrm{nuis}}^\top$ be the orthogonal complement of the nuisance subspace estimated on background negatives, and suppose $\|\delta_{\mathrm{tax}}^{\mathrm{test}} - \delta_{\mathrm{tax}}^{\mathrm{train}}\|_2 = \Delta_{\mathrm{tax}} > 0$ under cross-kingdom shift.
1. **Mean-Pooled Linear Probe.** Any linear classifier operating on $\bar{h}(x) = \frac{1}{L}\sum_{i=1}^L h_i$ has test-time signal-to-noise ratio bounded above by
$$\mathrm{SNR}_{\mathrm{mean}} \;\le\; \frac{r^2 \|\mu_f\|_2^2}{\Delta_{\mathrm{tax}}^2 + \sigma^2 / L}.$$
2. **`CAS-SAE` (Nuisance-Orthogonalized + Top-$q$ Motif-Localized Aggregation).** Let $W_{\mathrm{dec}}$ be an overcomplete dictionary trained on $P_\perp h_i$ with $\lambda_\perp \|U_{\mathrm{nuis}}^\top W_{\mathrm{dec}}\|_F^2$ such that the causal motif atoms $\mathcal{A}_f$ satisfy $\|P_\perp \mu_f\|_2 = \gamma \|\mu_f\|_2$ ($\gamma \in (0,1]$) and $q \le |\mathcal{M}(x)|$. Then the Top-$q$ motif-localized `CAS-SAE` score eliminates $\Delta_{\mathrm{tax}}$ and achieves
$$\mathrm{SNR}_{\mathrm{CAS}} \;\ge\; \frac{\gamma^2 \|\mu_f\|_2^2}{C\,\sigma^2 \log(L) / q}$$
for a universal constant $C > 0$. Consequently, even when $\Delta_{\mathrm{tax}} = 0$, the asymptotic SNR ratio satisfies
$$\frac{\mathrm{SNR}_{\mathrm{CAS}}}{\mathrm{SNR}_{\mathrm{mean}}} \;=\; \Omega\!\left(\frac{\gamma^2\, q}{r^2 L \log L}\right) \;=\; \Omega\!\left(\frac{\gamma^2}{r \log L}\right)$$
when $q = \Theta(r L)$, and diverges as $\Omega(\Delta_{\mathrm{tax}}^2 / (r^2 \sigma^2))$ under cross-kingdom taxonomic shift.

*Proof sketch.* Under mean pooling, $\mathbb{E}[\bar{h}(x)] = r\mu_f + \delta_{\mathrm{tax}}(x)$, shrinking the functional separation by $r$ while preserving the full cross-kingdom shift $\delta_{\mathrm{tax}}^{\mathrm{test}} - \delta_{\mathrm{tax}}^{\mathrm{train}}$. Projecting by $P_\perp$ annihilates $\delta_{\mathrm{tax}} \in \mathcal{U}_{\mathrm{nuis}}$, leaving signal $P_\perp \mu_f$ on $|\mathcal{M}(x)| \ge q$ residues. By standard sub-Gaussian maxima bounds over $L$ residues, the Top-$q$ average of noise projections concentrates within $O(\sigma \sqrt{\log(L)/q})$, yielding the stated SNR lower bound. $\square$

---

## Theorem 2 (Impossibility of Rank-$k$ Erasure & Subspace Persistence Lower Bound)
Suppose a functional family $\mathcal{F}$ is mechanistically encoded across an $m$-dimensional causal SAE motif subspace $\mathcal{S}_f = \mathrm{span}(D_{\mathcal{A}_f}) \subset \mathbb{R}^d$, where $D_{\mathcal{A}_f} \in \mathbb{R}^{d \times m}$ has unit-norm columns and singular values $\sigma_1 \ge \dots \ge \sigma_m > 0$. Let $P_{\mathrm{erase}} = I_d - A B^\top$ be **any** rank-$k$ linear concept erasure operator (including LEACE, R-LACE, or rank-$k$ weight projection) with $k < m$ and $\|P_{\mathrm{erase}}\|_{\mathrm{op}} \ge 1$. Define the **Latent Functional Divergence (LFD) Subspace Retention Ratio**:
$$\rho_{\mathrm{LFD}} \;:=\; \frac{\|P_{\mathrm{erase}} D_{\mathcal{A}_f}\|_F^2}{\|D_{\mathcal{A}_f}\|_F^2}.$$
Then:
1. Even when $P_{\mathrm{erase}}$ drives the optimal linear probe on mean-pooled representations to chance ($\mathrm{AUROC}_{\mathrm{linear}} = 0.50$), the subspace retention ratio is strictly bounded below by
$$\rho_{\mathrm{LFD}} \;\ge\; \frac{1}{m} \sum_{j=k+1}^m \sigma_j^2 \;\ge\; \frac{m - k}{m}\,\sigma_m^2 \;>\; 0.$$
2. In particular, for rank-1 erasure ($k = 1$, e.g., exact LEACE), $\rho_{\mathrm{LFD}} \ge \frac{m-1}{m} \sigma_m^2$.

*Proof.* By the Eckart–Young–Mirsky theorem, the best rank-$k$ approximation to $D_{\mathcal{A}_f}$ in Frobenius norm removes at most $\sum_{j=1}^k \sigma_j^2$ of total squared norm $\|D_{\mathcal{A}_f}\|_F^2 = \sum_{j=1}^m \sigma_j^2 = m$. Since $\mathrm{rank}(I_d - P_{\mathrm{erase}}) \le k$, $\|P_{\mathrm{erase}} D_{\mathcal{A}_f}\|_F^2 = \|D_{\mathcal{A}_f} - (I_d - P_{\mathrm{erase}})D_{\mathcal{A}_f}\|_F^2 \ge \sum_{j=k+1}^m \sigma_j^2 \ge (m-k)\sigma_m^2$. Dividing by $\|D_{\mathcal{A}_f}\|_F^2 = m$ yields the bound. $\square$

---

## Theorem 3 (Adversarial Fine-Tuning Recovery Bound via Residual `LFD`)
Consider an erased model with residual functional subspace $\mathcal{S}_f^{\mathrm{post}} = \mathrm{span}(P_{\mathrm{erase}} D_{\mathcal{A}_f})$ satisfying $\rho_{\mathrm{LFD}} > 0$ from Theorem 2. A low-rank (LoRA) adversary fine-tuning a readout/adapter on $N_{\mathrm{ft}}$ labeled sequences from $\mathcal{F}$ recovers $\epsilon$-excess classification risk with sample complexity
$$N_{\mathrm{ft}} \;=\; O\!\left(\frac{\sigma^2 \log(1/\delta)}{\epsilon^2 \cdot \rho_{\mathrm{LFD}} \cdot \|P_\perp \mu_f\|_2^2}\right).$$
Hence, $\rho_{\mathrm{LFD}}$ is a **white-box certificate of unlearning brittleness**: unlearning is provably resistant to fast adversarial recovery *only* when $\rho_{\mathrm{LFD}} \to 0$ across all audited layers $l \in \mathcal{L}_{\mathrm{audit}}$. $\square$
