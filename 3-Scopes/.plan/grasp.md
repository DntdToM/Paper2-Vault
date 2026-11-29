# Implementation Plan: Rebuilding GRASP (IJCAI 2026 Machine Learning Robustness Benchmark Baseline)

## Goal Description

The objective is to faithfully implement the **GRASP** (*Gradient-seeded Reinforcement Learning And Stealthy Pruning*) empirical robustness evaluation framework published at **IJCAI 2026** ([grasp.pdf](file:///home/db/nghien_cuu/adv_malware/Paper2-Vault/3-Scopes/PE/grasp.pdf)) in the designated directory:
`Paper2-Vault/baselines/PE/GRASP`

GRASP represents the state-of-the-art (SOTA) in **Hard-Label Black-Box Adversarial Robustness Assessment for Windows PE Classifiers**, designed specifically to evaluate detector vulnerability against format-preserving binary perturbations:
1. **Combinatorial explosion in fixed-region discrete feature spaces** (section slack space, DOS stub, timestamps, header metadata) where query-limited hard-label black-box exploration collapses to random search.
2. **Excessive file-size overhead and noisy benign byte transplantation** (e.g., in GAMMA, MiniMal) that dilutes perturbation utility and creates unnecessary structural expansion.

GRASP resolves these challenges through a 3-stage cascaded evaluation pipeline:
- **Stage A (Gradient-based Warm-Up):** Resolves non-differentiability using **Gumbel-Softmax relaxation** over discrete surrogate representations (MalConv on raw byte embeddings, EMBER-DNN on structural features) to optimize sample features toward the classifier decision boundary with **0 target detector queries** and **0 file-size overhead**.
- **Stage B (Reinforcement Learning Refinement):** Employs a **Stateless Multi-Armed Bandit (MAB) with Bayesian Thompson Sampling** to test decision boundary crossing, accelerated by a dynamically maintained **Perturbation Library $\mathcal{L}$** (capacity $M=150$, initialized with 50 benign donor seeds, utility scoring $s_c = \alpha_c / \beta_c$) that caches and reuses validated high-utility byte segments.
- **Stage C (Perturbation Minimization):** Implements a **coarse-to-fine sliding-window deletion schedule** across appended overlay segments (local query budget $\le 30$ queries for ML classifiers, $\le 5$ queries for multi-engine services) to eliminate redundant bytes while maintaining test sample validity, feeding compact patterns back into $\mathcal{L}$.

The implementation architecture follows the publication-grade modular layout established by **VERITAS**.

> [!IMPORTANT]
> ### Complete End-to-End Robustness Evaluation Pipeline: Phase Offline + Phase Online (MalConv Target)
> The framework provides a **fully operational, self-contained robustness evaluation benchmark** covering both phases to generate and evaluate test instances ($x_{\text{adv}}$):
> 1. **Phase Offline (Stage A Gradient Warm-Up):** Optimizes fixed-region header and byte parameters (`SA`, `DA`, `VM`, `TM`) against internal differentiable surrogates (`MalConvSurrogate` and `EmberDNNSurrogate`) with 0 target queries and 0 file growth, producing pre-conditioned test binaries $x_{\text{warm}}$.
> 2. **Phase Online (Stage B MAB Refinement & Stage C Perturbation Minimization):** Actively queries the **MalConv Target Classifier** (`models/targets/malconv_target.py`, loaded from pretrained weights `malconv.pth`) under strict black-box hard-label binary feedback ($Q \le 250$). Stage B optimizes the sample across the decision boundary ($f_{\text{MalConv}}(x) = 0$), and Stage C minimizes redundant overlay data ($\le 30$ queries) to output **compact adversarial evaluation samples ($x_{\text{adv}}$)** organized into dataset partitions: `outputs/aes/{family}/{sample_name}`.

---

## Technical Specifications & Parameter Disclosure (Strict R4 Compliance)

> [!IMPORTANT]
> ### 1. Official Repository Status
> Although the paper cites `https://github.com/liuyutong619/GRASP` (Footnote 1, Page 2), inspection of the remote repository confirms that the authors have only provided a placeholder `README.md` with zero source code. Therefore, a complete, self-contained implementation from first principles (grounded in the paper, CSV specifications, and VERITAS architecture) is mandatory.

> [!WARNING]
> ### 2. Formal Analysis & Default Configurations
> In accordance with scientific reproducibility standards: **100% adherence to the paper, zero speculation/hallucination; undisclosed implementation details are explicitly designated as `[DEFAULT CONFIGURATION]`**:
> 1. **Figure 1(C) vs. Section 4.4 Schedule Ordering:** Figure 1(C) in the paper visually lists window sizes from top to bottom as $l_n \rightarrow l_2 \rightarrow l_1$, whereas Section 4.4 text explicitly specifies: *"Starting from a coarse window size, we slide the window from left to right... We then progressively decrease the window size to refine the solution from coarse to fine"*. The implementation strictly follows **coarse-to-fine** ($l_1 > l_2 > \dots > l_n$).
> 2. **Undisclosed Sliding-Window Schedule:** The paper does not specify the exact numeric window sequence ($l_1, \dots, l_n$) nor the step size. We implement `[DEFAULT CONFIGURATION]`: an adaptive schedule based on the appended overlay size $K$:
>    $$l_1 = \min(4096, \max(512, 2^{\lfloor \log_2(K/4) \rfloor})), \quad l_{k+1} = \lfloor l_k / 2 \rfloor$$
>    stepping non-overlapping blocks across the overlay until $l_k < 64$ or the 30-query budget is exhausted.
> 3. **Undisclosed Stage A Loss Function:** Section 4.2 states *"backpropagate the adversarial loss to update $\theta_i$"* without giving an explicit equation. We implement `[DEFAULT CONFIGURATION]`: standard Binary Cross-Entropy with Logits directed toward benign classification ($y=0$):
>    $$\mathcal{L}_{\text{adv}} = \log(1 + e^{z_{\text{mal}}})$$
>    where $z_{\text{mal}}$ denotes the logit output from the surrogate neural network.
> 4. **Dual-Role of Slack-Append (SA):** Table 1 lists `SA: Slack-Append` under "Grad.-based" actions, but Section 4.3 and Section 5.4 clarify that `SA` is *also* evaluated in Stage B using donor byte patterns from the Perturbation Library $\mathcal{L}$. Our implementation supports `SA` in both Stage A (gradient-optimized) and Stage B (MAB library injection).
> 5. **Undisclosed Proxy Distribution Initialization Logits:** Section 4.2 states $\theta_i$ is *"initialized to approximate the one-hot encoding of the original value"* without providing exact numeric values. We implement `[DEFAULT CONFIGURATION]`: $\theta_{i,k} = 10.0$ if $k = \text{original\_val}$ else $0.0$.
> 6. **Undisclosed Gumbel-Softmax Temperature & Annealing Schedule:** Section 4.2 notes $\tau$ as the temperature parameter but provides no numeric schedule. We implement `[DEFAULT CONFIGURATION]`: $\tau_0 = 1.0$, annealed by factor $0.95$ per iteration down to $\tau_{\min} = 0.2$.
> 7. **Undisclosed Stage A Optimizer, Learning Rate & Steps:** Section 4.2 omits optimizer type, learning rate, and iteration count. We implement `[DEFAULT CONFIGURATION]`: Adam optimizer with $\text{lr} = 0.05$ running for $N_{\text{warmup}} = 50$ iterations.
> 8. **Undisclosed Discretization Bins $V$ for Feature Warm-Up:** Section 4.2 states $V$ values are uniformly selected from $[\min_i, \max_i]$ for continuous features VM/TM (while $V=256$ is fixed for byte values), but omits the numeric count for features. We implement `[DEFAULT CONFIGURATION]`: $V = 100$ bins.
> 9. **Undisclosed Surrogate EMBER-DNN Architecture:** Section 5.1 specifies a *"local surrogate 3-layer DNN model on the Ember feature space using Sorel20M"* but omits layer widths and activations. We implement `[DEFAULT CONFIGURATION]`: Fully-connected MLP $2381 \rightarrow 512 \rightarrow 256 \rightarrow 1$ with ReLU activations, Dropout $0.2$, and Sigmoid output.
> 10. **Undisclosed MAB Prior $(\alpha_0, \beta_0)$:** Section 4.3 defines $\text{Beta}(\alpha, \beta)$ tracking successes and failures without stating the prior. We implement `[DEFAULT CONFIGURATION]`: standard uninformative uniform prior $\text{Beta}(1, 1)$ ($\alpha_0 = 1, \beta_0 = 1$).
> 11. **Undisclosed Benign Seed Size Range:** Section 4.3 specifies 50 benign entries extracted from benign PE executables (Section 5.1: *"same benign section contents"*). We implement `[DEFAULT CONFIGURATION]`: benign section fragments extracted between 512 and 4096 bytes.
> 12. **Surrogate Architecture Focus (MalConv + EMBER-DNN):** To preserve implementation clarity and empirical relevance, Stage A relies on `MalConvSurrogate` for raw byte operations (`SA`, `DA`) and `EmberDNNSurrogate` for numerical header operations (`VM`, `TM`). AvastNet is retained as a reference architecture citation.
> 13. **MAB Reference Architecture (`evasion-models/MAB-malware-shorted`):** GRASP's bandit refinement engine directly builds upon the Multi-Armed Bandit framework by Song et al. [2022] (Section 4.3). We adapt the local implementation at `evasion-models/MAB-malware-shorted` (`core/bandit.py`, `core/arm.py`) for:
> - The core Bayesian Thompson Sampling selection logic: `samples = [np.random.beta(alpha, beta) for ...]`.
> - Arm state representation and Beta posterior update mechanism ($\alpha \leftarrow \alpha + 1$ on boundary crossing, $\beta \leftarrow \beta + 1$ on retention).
> - We extend this structure with GRASP's dynamic **Perturbation Library $\mathcal{L}$** (capacity $M=150$, unverified benign seed initialization, utility-based scoring $s_c = \alpha_c / \beta_c$, and Stage C minimized pattern caching).
> 14. **Online Benchmark Target Model (MalConv Baseline):** The online evaluation harness is configured with **MalConv** (the byte-level detector evaluated in Table 2, achieving 95.02% benchmark ASR). The framework bundles `models/targets/malconv_target.py` loading pretrained `malconv.pth` to evaluate query-budget efficiency under hard-label access.
> 15. **Decoupled Codebase Implementation & Dataset Training:** The primary build delivers 100% functional, runnable code (all 10 format-preserving actions, coarse-to-fine pruning, differentiable surrogates, MAB engine with Perturbation Library, and pipeline orchestrators) validated with unit tests and existing local weights (`binary_malconv`, local EMBER). Large-scale retraining of surrogate weights will be executed in a subsequent experimental phase.
> 16. **Clean Repository Structure:** Non-runtime assets such as `paper.tex`, `q.md`, and `bib.bib` are omitted from the baseline execution directory.

---

## Reference Architecture (VERITAS Alignment)

The baseline is organized following the modular layout standard established by **VERITAS**:

![VERITAS Directory Structure](/home/db/.gemini/antigravity/brain/267bf051-c957-43a6-8135-0c1a0ef6e335/veritas_structure.jpg)

### Structural Mapping: VERITAS vs. GRASP

| Component / Layer | VERITAS Reference | GRASP Baseline Implementation | Role in GRASP |
| :--- | :--- | :--- | :--- |
| **`actions/`** | `pe_mutator.py`, `base_action.py`, `cfg_nop_actions.py`... | `pe_mutator.py`, `base_action.py`, `overlay_pruner.py`, `benign_extractor.py` | 10 format-preserving PE modifications (Table 1) + Stage C sliding-window pruning + benign seed harvesting |
| **`agent/`** | `veritas_agent.py`, `agent_network.py`, `per_buffer.py` | `warmup_agent.py`, `mab_agent.py`, `perturbation_library.py`, `grasp_pipeline.py` | Stage A Gumbel-Softmax optimizer + Stage B Thompson Sampling MAB + Dynamic Perturbation Library $\mathcal{L}$ + 3-Stage orchestrator |
| **`env/`** | `malware_env.py`, `adv_RL_env/` | `malware_env.py`, `target_detector.py`, `surrogate_detector.py` | Hard-label black-box environment ($Q=250$), Target classifier interface, Differentiable PyTorch surrogates |
| **`features/`** | `state_builder.py` | `ember_extractor.py`, `byte_extractor.py`, `pe_structure.py` | EMBER 2381-dim feature extractor, Raw 2MB byte sequence extractor, LIEF/pefile structural parser |
| **`models/`** | `checkpoints/` | `surrogates/` (MalConv, EMBER-DNN), `targets/` (`malconv_target.py`), `checkpoints/` | Neural architectures and weights for internal Stage A surrogates & online MalConv target detector |
| **`outputs/`** | `outputs/evasive/`, `outputs/aes/` | `outputs/aes/{family}/`, `outputs/logs/`, `outputs/metrics/` | Evaluated adversarial test samples ($x_{\text{adv}}$) partitioned by dataset family, query trajectories, and benchmark metrics |
| **`configs/`** | `train.yaml`, `test.yaml` | `default.yaml`, `attack_malconv.yaml` | Attack configurations, query budgets ($Q=250$, Stage C $\le 30$), library capacities ($M=150$), and MalConv target paths |
| **`data/`** | `benign_content/`, `dataset/` | `benign_seeds/`, `samples/` | 50 initial benign seeds for $\mathcal{L}$, evaluation test binaries |
| **`scripts/`** | `train.py`, `test.py`, `prepare_benign_content.py` | `run_grasp.py`, `eval_batch.py`, `extract_benign_seeds.py`, `verify_evaded_pe.py`, `train_surrogates.py` | End-to-end evaluation, seed preparation, format & sandbox verification, surrogate training |
| **`utils/`** | `RetDec/`, `upx/` | `pe_utils.py`, `logger.py`, `metrics.py` | Safe PE binary I/O in `/dev/shm`, metrics computation (ASR, $Q_{\text{used}}$, Perturbation Rate $P$) |
| **Root Files** | `README.md`, `how-to-run.md`, `requirements.txt` | `README.md`, `how-to-run.md`, `requirements.txt` | Reproducibility documentation, step-by-step execution guide, environment dependencies |

---

## Detailed Algorithmic & Mathematical Specifications

### 0. Robustness Benchmark Formulation (Section 3, Eq. 1)
Given an initial test binary $x$, the evaluation objective is to discover a format-preserving perturbation $\delta$ to construct an adversarial instance $x_{\text{adv}}$ that evaluates classifier decision boundaries under semantic invariance constraints $\mathcal{F}(x)$ and query budget $Q$:
$$\min_{\delta} \frac{\text{size}(x_{\text{adv}}) - \text{size}(x)}{\text{size}(x)}, \quad \text{s.t.} \begin{cases} f(x_{\text{adv}}) \neq f(x) \\ \mathcal{F}(x_{\text{adv}}) = \mathcal{F}(x) \\ q \le Q \end{cases} \quad (1)$$

```mermaid
flowchart TD
    subgraph PhaseOffline["Phase 1 (Offline): Gradient-based Warm-Up (0 Target Queries, 0 Overhead)"]
        RawPE["Input PE Binary x"] --> LIEFParse["LIEF / pefile Structural Parser"]
        LIEFParse --> ByteBranch["Bytes-level Branch (SA, DA)"]
        LIEFParse --> FeatBranch["Feature-level Branch (VM, TM)"]
        
        ByteBranch --> GS_Byte["Gumbel-Softmax Relaxation<br/>D_shared in R^(256x8) (MalConv Surrogate)"]
        FeatBranch --> GS_Feat["Uniform Discretization V bins<br/>D_i in R^(Vx1) (EMBER-DNN Surrogate)"]
        
        GS_Byte --> BackpropA["Backpropagate Adversarial Loss<br/>L_adv = log(1 + exp(z_mal))"]
        GS_Feat --> BackpropA
        BackpropA --> UpdateProxy["Update proxy distribution theta_i with Adam"]
        UpdateProxy --> SampleDiscrete["Sample discrete values from converged theta_i<br/>Reconstruct warm-started PE x_warm"]
    end

    subgraph PhaseOnlineB["Phase 2 (Online): RL-based Refinement (Querying MalConv Target, Q <= 250)"]
        SampleDiscrete --> TargetCheckA{"Query MalConv Target<br/>f_MalConv(x_warm) == 0?"}
        TargetCheckA -- "Yes (Already crosses boundary)" --> SkipB["Skip Stage B"]
        TargetCheckA -- "No (Detected)" --> MABLoop["Stateless Multi-Armed Bandit Loop"]
        
        PertLib[("Perturbation Library L<br/>Capacity M=150<br/>50 Benign Seeds<br/>Score s_c = alpha_c / beta_c")] <--> MABLoop
        
        MABLoop --> ArmSelect["Thompson Sampling:<br/>Sample theta_k ~ Beta(alpha_k, beta_k)<br/>k* = argmax theta_k"]
        ArmSelect --> ArmType{"Arm Type?"}
        ArmType -- "Generic (Exploration)" --> FreshContent["Sample fresh donor slice on-the-fly"]
        ArmType -- "Specific (Exploitation)" --> CachedContent["Retrieve high-utility pattern from L"]
        
        FreshContent --> ApplyAction["Apply Action a in {OA, AS, SR, RC, RD, BC, SA}"]
        CachedContent --> ApplyAction
        
        ApplyAction --> QueryTarget["Query MalConv Target Detector<br/>f_MalConv(x_candidate)<br/>q = q + 1"]
        QueryTarget --> EvalVerdict{"f_MalConv == 0?"}
        EvalVerdict -- "No (Fail)" --> UpdateBeta["beta_k* = beta_k* + 1<br/>Check if q >= 250"]
        UpdateBeta --> MABLoop
        EvalVerdict -- "Yes (Boundary crossed)" --> UpdateAlpha["alpha_k* = alpha_k* + 1<br/>Advance to Stage C"]
    end

    subgraph PhaseOnlineC["Phase 3 (Online): Perturbation Minimization (Querying MalConv Target, Budget <= 30)"]
        UpdateAlpha --> OverlayCheck{"Overlay Appended?"}
        SkipB --> SaveFinal["Final Adversarial Test Sample x_adv<br/>Export to outputs/aes/family/sample.exe"]
        OverlayCheck -- "No" --> SaveFinal
        OverlayCheck -- "Yes" --> SlideWindow["Coarse-to-Fine Sliding Window<br/>l_1 > l_2 > ... > l_n"]
        
        SlideWindow --> TentativeDelete["Tentatively remove window bytes [o, o+l)"]
        TentativeDelete --> QueryMinTarget["Query MalConv Target<br/>f_MalConv(x_candidate)<br/>q_C = q_C + 1"]
        QueryMinTarget --> StillEvades{"Still Valid?<br/>f_MalConv == 0"}
        StillEvades -- "Yes" --> AcceptDelete["Accept deletion (retain smaller candidate)"]
        StillEvades -- "No" --> RestoreBytes["Reject deletion (restore bytes)"]
        
        AcceptDelete --> CheckMinBudget{"q_C >= 30 or window < 64?"}
        RestoreBytes --> CheckMinBudget
        CheckMinBudget -- "No" --> SlideWindow
        CheckMinBudget -- "Yes" --> InsertLib["Insert minimized compact pattern c_min into L"]
        InsertLib --> SaveFinal
    end
```

### 1. Stage A: Gradient-based Warm-Up

- **Objective:** Move the candidate $x$ toward the classifier decision boundary without consuming target queries (0 target queries, 0 file growth).
- **Differentiable Relaxation Equation (Section 4.2, Eq. 2):**
  $$w_{i,k} = \frac{\exp((\theta_{i,k} + g_{i,k}) / \tau)}{\sum_{j=1}^V \exp((\theta_{i,j} + g_{i,j}) / \tau)} \quad (2)$$
  where:
  - $\theta_i \in \mathbb{R}^V$ is the learnable proxy distribution for perturbable feature/byte index $i \in \mathcal{I}$, initialized to approximate the one-hot encoding of the original value (Section 4.2). `[DEFAULT CONFIGURATION: \theta_{i,k} = 10.0 if k = original_val else 0.0]`.
  - $g_{i,k} \sim \text{Gumbel}(0, 1) = -\log(-\log(u_{i,k}))$ with $u_{i,k} \sim \mathcal{U}(0, 1)$ (Section 4.2).
  - $\tau$ denotes the Gumbel-Softmax temperature parameter (Section 4.2). `[DEFAULT CONFIGURATION: \tau_0 = 1.0, decayed by 0.95 per iteration to 0.2]`.
- **Embedding Reconstruction:**
  - **Bytes-level (SA, DA):** Shared embedding matrix $D_{\text{shared}} \in \mathbb{R}^{256 \times 8}$ ($V=256, H=8$) from surrogate model (MalConv) (Section 4.2 & 5.1).
    $$e_i = w_i^\top D_{\text{shared}} \in \mathbb{R}^8 \quad (\forall i \in \mathcal{I}_{\text{bytes}})$$
    $$e_j = D_{\text{shared}}[F_j] \quad (\forall j \notin \mathcal{I}_{\text{bytes}})$$
  - **Feature-level (VM, TM):** For each scalar feature $F_i$, uniform discretization dictionary $D_i \in \mathbb{R}^{V \times 1}$ ($H=1$) over $[\min_i, \max_i]$ (Section 4.2). `[DEFAULT CONFIGURATION: V = 100 bins]`.
    $$e_i = w_i^\top D_i \in \mathbb{R}^1 \quad (\forall i \in \mathcal{I}_{\text{features}})$$
- **Optimization:** Gradient backpropagation updating $\theta_i$ (Section 4.2). `[DEFAULT CONFIGURATION: Adam optimizer (lr = 0.05), N_warmup = 50 iterations, optimizing BCE-with-logits loss \mathcal{L}_{\text{adv}} = \log(1 + e^{z_{\text{mal}}})]`.
- **Reconstruction:**
  $$F_i^* = \arg\max_k \theta_{i,k} \quad (\forall i \in \mathcal{I})$$
  Reconstructed PE binary written back via LIEF/pefile maintaining checksum and section alignment.

### 2. Stage B: Reinforcement Learning Refinement (Stateless MAB)

- **Search Space:** Arms represent action-content pairs $\langle a, c \rangle$ (Section 4.3).
  Candidate actions $\mathcal{A}_{\text{RL}} = \{\text{OA}, \text{AS}, \text{SR}, \text{RC}, \text{RD}, \text{BC}, \text{SA}\}$ (Table 1, Section 4.3 & 5.4).
- **Two Arm Modalities (Section 4.3):**
  1. **Generic Arms (Exploration):** Content $c$ dynamically extracted on-the-fly (e.g., random benign slice, randomized section name).
  2. **Specific Arms (Exploitation):** Content $c$ is a cached entry retrieved from the Perturbation Library $\mathcal{L}$.
- **Posterior Tracking & Thompson Sampling (Section 4.3):**
  Each arm maintains $(\alpha_k, \beta_k)$ counting successful boundary crossings and retention events. `[DEFAULT CONFIGURATION: Initialized to uninformative prior (1, 1)]`.
  At each step:
  $$\theta_k \sim \text{Beta}(\alpha_k, \beta_k) \quad \forall k$$
  $$k^* = \arg\max_k \theta_k$$
- **Reward & Feedback (Section 4.3 & 5.4):**
  - Standard ML detector (Hard-Label, Section 4.3):
    - If $f(x_{\text{adv}}) = 0$: $\alpha_{k^*} \leftarrow \alpha_{k^*} + 1$ (Boundary crossed $\rightarrow$ advance to Stage C).
    - If $f(x_{\text{adv}}) = 1$: $\beta_{k^*} \leftarrow \beta_{k^*} + 1$ (Continue if total queries $q < Q=250$).
  - Multi-Engine Evaluation Mode (Section 5.4):
    - If $\text{Detection\_Score}_{t} < \text{Detection\_Score}_{t-1}$: positive reward ($\alpha_{k^*} \leftarrow \alpha_{k^*} + 1$).
    - Else: negative reward ($\beta_{k^*} \leftarrow \beta_{k^*} + 1$). Budget: 15 queries.

### 3. Dynamic Perturbation Library $\mathcal{L}$

- **Capacity Limit:** $M = 150$ entries (Section 4.3).
- **Initialization:** 50 content entries extracted from benign PE executables (Section 4.3 & 5.1). `[DEFAULT CONFIGURATION: Benign section fragments between 512 and 4096 bytes]`.
- **Utility Scoring (Section 4.3):**
  For any stored content entry $c \in \mathcal{L}$:
  $$\alpha_c = \sum_{a} \alpha_{a, c}, \quad \beta_c = \sum_{a} \beta_{a, c}, \quad s_c = \frac{\alpha_c}{\beta_c}$$
  *(Implementation detail: $s_c = \frac{\alpha_c}{\beta_c + \epsilon}$ with $\epsilon = 10^{-6}$ to prevent division by zero).*
- **Dynamic Eviction Policy (Section 4.3):**
  When a new compact pattern $c_{\text{new}}$ arrives from Stage C and $|\mathcal{L}| \ge M$:
  1. *Preferential Eviction:* Search for unverified benign seeds (entries in $\mathcal{L}$ that have never been selected in any MAB arm). Evict the first unverified seed found.
  2. *Utility Eviction:* If all entries have been registered and tested, evict the lowest-utility content:
     $$c_{\text{remove}} = \arg\min_{c \in \mathcal{L}} s_c$$

### 4. Stage C: Coarse-to-Fine Sliding-Window Overlay Pruning

- **Input:** Test instance $x_{\text{adv}}$ having appended overlay bytes of length $K$ (Section 4.4). If no overlay was appended during Stage B, Stage C is bypassed.
- **Local Query Budget:** $Q_C = 30$ queries for ML classifiers (Section 5.2), $Q_C = 5$ queries for multi-engine services (Section 5.4).
- **Window Schedule:** Coarse-to-fine sliding window (Section 4.4 text: *"Starting from a coarse window size... progressively decrease the window size to refine the solution from coarse to fine"*).
  `[DEFAULT CONFIGURATION: Adaptive halving schedule]`:
  $$l_1 = \min(4096, \max(512, 2^{\lfloor \log_2(K/4) \rfloor})), \quad l_{k+1} = \lfloor l_k / 2 \rfloor$$
  down to $l_{\min} = 64$ bytes.
- **Sliding Deletion (Section 4.4):**
  For each window size $l$:
  Slide left-to-right across the overlay at offset $o = 0, l, 2l, \dots$
  Tentatively remove bytes in $[o, o+l)$:
  - Query target detector $f(x_{\text{candidate}})$.
  - If $f(x_{\text{candidate}}) == 0$ (evasion boundary maintained): Commit deletion.
  - If $f(x_{\text{candidate}}) == 1$ (re-detected): Revert deletion.
  - Decrement remaining budget; terminate immediately if $q_C \ge Q_C$ or window is too small ($l < 64$).
- **Library Feedback (Section 4.4 & Figure 1):** Extract remaining minimized overlay $c_{\text{min}}$, register it into $\mathcal{L}$ as validated compact donor content.

---

## Detailed Component Specifications & Code Blueprint

The following files will be implemented inside `Paper2-Vault/baselines/PE/GRASP`:

```
Paper2-Vault/baselines/PE/GRASP/
├── actions/
│   ├── __init__.py
│   ├── base_action.py
│   ├── pe_mutator.py
│   ├── overlay_pruner.py
│   └── benign_extractor.py
├── agent/
│   ├── __init__.py
│   ├── warmup_agent.py
│   ├── mab_agent.py          # Grounded in evasion-models/MAB-malware-shorted/core/bandit.py
│   ├── perturbation_library.py
│   └── grasp_pipeline.py
├── env/
│   ├── __init__.py
│   ├── malware_env.py
│   ├── target_detector.py    # Online black-box target interface with budget tracking (Q <= 250)
│   └── surrogate_detector.py
├── features/
│   ├── __init__.py
│   ├── ember_extractor.py
│   ├── byte_extractor.py
│   └── pe_structure.py
├── models/
│   ├── __init__.py
│   ├── surrogates/
│   │   ├── malconv_surrogate.py     # Stage A offline byte surrogate (differentiable PyTorch)
│   │   └── ember_dnn_surrogate.py   # Stage A offline feature surrogate (differentiable PyTorch)
│   ├── targets/
│   │   └── malconv_target.py        # Stage B/C online target detector (MalConv, threshold=0.5)
│   └── checkpoints/
│       └── malconv.pth              # Pretrained MalConv checkpoint (from MAB-malware-shorted)
├── configs/
│   ├── default.yaml
│   └── attack_malconv.yaml          # Online evaluation configuration targeting MalConv
├── outputs/
│   ├── aes/                         # Evaluated adversarial PE test samples (x_adv) partitioned by family
│   │   ├── <Family_1>/              # e.g., dataset partition directories
│   │   └── <Family_2>/
│   ├── logs/                        # Per-family and per-sample evaluation trajectory logs
│   └── metrics/                     # Benchmark ASR, Q_used, Perturbation Rate summaries
├── scripts/
│   ├── extract_benign_seeds.py
│   ├── train_surrogates.py          # Trains local Stage A surrogate models (EMBER-DNN & MalConv)
│   ├── run_grasp.py                 # Single-instance end-to-end execution (Offline -> Online -> x_adv)
│   ├── eval_batch.py                # Batch evaluation producing evaluated instances in outputs/aes/
│   └── verify_evaded_pe.py
├── utils/
│   ├── __init__.py
│   ├── pe_utils.py
│   ├── logger.py
│   └── metrics.py
├── tests/
│   ├── test_actions.py
│   ├── test_gumbel_warmup.py
│   ├── test_mab_library.py
│   ├── test_pruning.py
│   ├── test_functionality.py        # Dynamic format and behavior retention verification
│   └── test_end_to_end_malconv.py   # Smoke test generating verified test instance against MalConv
├── .gitignore
├── how-to-run.md
├── README.md
└── requirements.txt
```

### 1. `actions/pe_mutator.py` & `actions/base_action.py`
Implements the 10 format-preserving actions from Table 1, strictly maintaining PE structural integrity:

```python
# Exact 10 format-preserving actions mapped from Table 1:
1. grasp_sa_slack_append(binary_bytes, slack_bytes) -> bytes
   # Modifies content in section slack space (SizeOfRawData - VirtualSize).
   # Does NOT increase disk file size. Preserves FileAlignment.
2. grasp_da_dos_append(binary_bytes, dos_bytes) -> bytes
   # Modifies unused DOS stub region between 0x40 and e_lfanew.
   # Preserves 'MZ' header magic and e_lfanew pointer at 0x3C.
3. grasp_vm_ver_modify(binary_bytes, version_tuple) -> bytes
   # Modifies MajorImageVersion, MinorImageVersion, MajorLinkerVersion,
   # MinorLinkerVersion, MajorOperatingSystemVersion, MinorOperatingSystemVersion.
4. grasp_tm_time_modify(binary_bytes, timestamp_int) -> bytes
   # Modifies TimeDateStamp in IMAGE_FILE_HEADER.
5. grasp_oa_overlay_app(binary_bytes, overlay_bytes) -> bytes
   # Appends bytes to the end of the PE file (EOF).
6. grasp_as_add_section(binary_bytes, section_name, section_bytes) -> bytes
   # Adds a new section table entry and raw section body using LIEF.
7. grasp_sr_sect_rename(binary_bytes, old_name, new_name) -> bytes
   # Renames an existing section header (<= 8 ASCII bytes).
8. grasp_rc_rm_cert(binary_bytes) -> bytes
   # Zeroes out DataDirectory[IMAGE_DIRECTORY_ENTRY_SECURITY].
9. grasp_rd_rm_debug(binary_bytes) -> bytes
   # Zeroes out DataDirectory[IMAGE_DIRECTORY_ENTRY_DEBUG].
10. grasp_bc_brk_chksum(binary_bytes) -> bytes
   # Zeroes out CheckSum field in Optional Header (strictly CheckSum = 0 as defined in Table 1).
```

### 2. `actions/overlay_pruner.py`
Implements the Stage C coarse-to-fine sliding window deletion on the appended overlay.
```python
class SlidingWindowOverlayPruner:
    def __init__(self, target_detector, max_queries=30, min_window=64):
        self.target_detector = target_detector
        self.max_queries = max_queries  # Budget: <= 30 for ML targets, <= 5 for VT (Section 5.2 & 5.4)
        self.min_window = min_window    # [DEFAULT CONFIGURATION: 64 bytes]

    def prune(self, pe_bytes: bytes, original_len: int) -> Tuple[bytes, bytes, int]:
        # Identifies overlay: pe_bytes[original_len:]
        # Computes adaptive window schedule l_1 > l_2 > ... > l_n [DEFAULT CONFIGURATION]
        # Iteratively deletes windows tentatively; accepts if target_detector returns 0
        # Returns (minimized_pe_bytes, compact_overlay_bytes, queries_used)
```

### 3. `agent/warmup_agent.py`
Implements the Gumbel-Softmax relaxation and surrogate backpropagation:
```python
class GumbelSoftmaxWarmUp:
    def __init__(self, surrogate_model, tau=1.0, lr=0.05, num_steps=50):
        self.surrogate = surrogate_model
        # [DEFAULT CONFIGURATION: tau=1.0, lr=0.05, num_steps=50, loss=BCEWithLogits]
        self.tau = tau
        self.lr = lr
        self.num_steps = num_steps

    def optimize_bytes(self, raw_bytes: bytes, perturbable_indices: List[int]) -> bytes:
        # Initializes theta_i for i in perturbable_indices (approx one-hot, [DEFAULT CONFIGURATION: 10.0 vs 0.0])
        # Uses Gumbel-Softmax reparameterization with D_shared in R^(256x8)
        # Minimizes surrogate loss; samples argmax theta_i on convergence
        
    def optimize_features(self, ember_features: np.ndarray, target_indices: List[int]) -> np.ndarray:
        # Uniformly discretizes continuous features into V bins [DEFAULT CONFIGURATION: V=100]
        # Optimizes proxy distributions theta_i against EMBER-DNN surrogate
```

### 4. `agent/mab_agent.py` & `agent/perturbation_library.py`
Stateless Thompson Sampling Multi-Armed Bandit and Dynamic Perturbation Library $\mathcal{L}$:
- **Inherited MAB Core:** Directly adopts the Bayesian Thompson Sampling decision loop (`numpy.random.beta(alpha, beta)`) and Beta posterior updates from the validated Song et al. [2022] baseline.
- **GRASP Enhancements:** Extends the arm architecture to support **Generic Arms** (sampling fresh donor content on-the-fly) and **Specific Arms** (retrieving cached patterns from $\mathcal{L}$), with dynamic arm registration and utility tracking $s_c = \alpha_c / \beta_c$.
```python
class PerturbationLibrary:
    def __init__(self, capacity=150):
        self.capacity = capacity  # Capacity M = 150 (Section 4.3)
        self.entries = {}  # content_id -> {'bytes': bytes, 'is_seed': bool, 'actions': set()}

    def add_entry(self, content: bytes, is_seed=False):
        # Preferentially evicts unverified seed if at capacity; else evicts argmin s_c (Section 4.3)

    def get_utility(self, content_id: str, arm_stats: Dict[Tuple[str, str], Tuple[int, int]]) -> float:
        # s_c = sum(alpha_{a,c}) / sum(beta_{a,c}) (Section 4.3)

class ThompsonSamplingMAB:
    def __init__(self, library: PerturbationLibrary, actions: List[str]):
        self.library = library
        self.actions = actions
        self.arm_stats = {}  # (action, content_id) -> [alpha, beta], prior [1, 1] [DEFAULT CONFIGURATION]

    def select_arm(self) -> Tuple[str, bytes]:
        # Generates generic arms (on-the-fly) and specific arms (from library L) (Section 4.3)
        # Samples theta_k ~ Beta(alpha, beta); returns arm with highest sample
```

### 5. `env/target_detector.py` & `models/targets/malconv_target.py` (Phase Online Target Oracle)
Provides the hard-label black-box target oracle for Stage B (MAB Refinement) and Stage C (Minimization):
- `MalConvTarget` (`models/targets/malconv_target.py`):
  - Wraps the PyTorch MalConv classifier loaded from `models/checkpoints/malconv.pth` (from `evasion-models/MAB-malware-shorted/models/malconv/malconv.pth`).
  - Processes raw binary byte streams (up to 2,000,000 bytes), evaluates softmax prediction, and compares against threshold $0.5$.
  - Returns binary decision $f(x) \in \{0, 1\}$ ($0$: Evasive/Negative, $1$: Detected/Positive).
- `TargetDetector` (`env/target_detector.py`):
  - Acts as the query-controlled environment wrapper.
  - Implements SHA-256 query caching to ensure deterministic, query-efficient evaluation.
  - Strictly enforces the total query budget ($Q \le 250$) and the Stage C minimization budget ($Q_C \le 30$).
  - Logs per-query verdicts and detection probabilities for trajectory analysis.
- `SurrogateDetector` (`env/surrogate_detector.py`):
  - Exposes the internal differentiable PyTorch computation graph used strictly *internally* by GRASP's Stage A warm-up agent:
    - `MalConvSurrogate`: Differentiable byte embedding graph ($D_{\text{shared}} \in \mathbb{R}^{256 \times 8}$) providing gradient backpropagation into relaxed byte distribution $w_i$.
    - `EmberDNNSurrogate`: 3-layer MLP on 2381 EMBER features ($2381 \rightarrow 512 \rightarrow 256 \rightarrow 1$), providing gradients for discrete header modifications.

### 6. `scripts/run_grasp.py` & `scripts/eval_batch.py` (End-to-End Robustness Evaluation)
Executes the unified 3-stage pipeline to evaluate detector boundary properties:
1. **Partitioned Dataset Input:** Ingests benchmark samples organized by dataset directories (e.g., `--input_dir dataset-3-2026/Test/Family_A --family Family_A` or `--input_dir dataset-3-2026/Test` traversing all partition subdirectories).
2. **Phase Offline:** Runs Stage A Gumbel-Softmax Warm-Up $\rightarrow$ generates pre-conditioned test candidate $x_{\text{warm}}$.
3. **Phase Online:** Queries `MalConvTarget`. If $f(x_{\text{warm}}) == 0$, immediately advances to minimization. Otherwise, activates Stage B MAB loop with Perturbation Library $\mathcal{L}$ until $f(x_{\text{candidate}}) == 0$ or $q \ge 250$.
4. **Phase Online Minimization:** Runs Stage C sliding window deletion on added overlay ($\le 30$ queries against MalConv) to eliminate redundant bytes while maintaining the evaluation status.
5. **Partition-Preserved Output Export:** Saves the finalized adversarial test instance $x_{\text{adv}}$ directly into its corresponding directory: `outputs/aes/{family}/{sample_name}`.
6. **Benchmark Metrics Reporting:** Computes and writes evaluation summaries (ASR, $Q_{\text{used}}$, Perturbation Rate $P$) both globally and broken down by individual test partition into `outputs/metrics/summary_by_family.json` and `outputs/logs/`.

---

## Verification & Testing Protocol

To satisfy rigorous empirical verification standards, the implementation includes comprehensive test suites:

### 1. Structural Invariants & Action Unit Tests (`tests/test_actions.py`)
- Test that every one of the 10 atomic actions produces a valid PE binary verifiable by `lief.PE.parse` and `pefile.PE`.
- Verify `grasp_sa_slack_append` does NOT increase total file size (`os.path.getsize(mod) == os.path.getsize(orig)`).
- Verify `grasp_da_dos_append` preserves `MZ` header (`b"MZ" == bytes[:2]`) and valid `e_lfanew` pointer at `0x3C`.
- Verify CheckSum (zeroed out for BC), DataDirectory (zeroed for RC/RD), and section header invariants (SR/AS).

### 2. Gradient Flow & Warm-Up Differentiability (`tests/test_gumbel_warmup.py`)
- Verify that `theta.grad` is strictly non-zero and non-NaN during backward passes through `GumbelSoftmaxWarmUp` on both MalConv and EMBER-DNN.
- Confirm that 50 warm-up iterations shift the surrogate prediction downward without corrupting file structural validity.

### 3. MAB & Library Maintenance (`tests/test_mab_library.py`)
- Test Thompson sampling arm selection under known $(\alpha, \beta)$ priors.
- Verify that when library capacity $M=150$ is exceeded, an unverified benign seed is evicted first.
- Verify that when all entries are verified, the lowest utility score $s_c = \alpha_c / \beta_c$ is evicted.

### 4. Sliding-Window Overlay Pruning (`tests/test_pruning.py`)
- Attach a dummy 50KB overlay to a test binary.
- Run `SlidingWindowOverlayPruner` with a mock detector; verify that redundant segments are deleted, file size decreases, and query budget $\le 30$ is strictly respected.

### 5. Semantic & Behavioral Consistency Protocol (`tests/test_functionality.py`, Section 5.5)
Strictly matches the paper's dynamic verification methodology:
- **Execution Platform:** Isolated Dynamic Sandbox Environment (Threatbook Cloud Sandbox API / local Cuckoo Sandbox).
- **Test Sample Size:** 50 randomly sampled benchmark binaries.
- **Evaluation Variants:** 4 variants evaluated per binary:
  1. Post-Warm-up variant (Stage A).
  2. Post-RL Refinement variant (Stage B).
  3. Post-Perturbation Minimization variant (Stage C).
  4. Individual action variants for each action in Table 1.
- **Consistency Criterion:** The behavioral execution profile returned for the perturbed variant must retain **100% of all baseline behavioral signatures** recorded for the unmodified sample.

### 6. Online MalConv End-to-End Smoke Test (`tests/test_end_to_end_malconv.py`)
- Verifies the full pipeline end-to-end on a test sample from `dataset-3-2026/Test/`:
  1. Runs Stage A warm-up.
  2. Queries `MalConvTarget`.
  3. Executes Stage B MAB until decision boundary is crossed.
  4. Executes Stage C pruning ($\le 30$ queries).
  5. Verifies the output binary is saved to `outputs/aes/{family}/{sample_name}`, parses cleanly with `lief` and `pefile`, and confirms $f_{\text{MalConv}}(x_{\text{adv}}) == 0$.

### 7. End-to-End Benchmark Replication (`scripts/eval_batch.py`)
Strictly matches experimental setup in Section 5.1 & Table 2:
- **Corpus & Filtering:** VirusShare-499 benchmark package (Aug 2025), filtered to binaries classified as positive by BOTH MalConv and EMBER (3,921 candidate samples).
- **Benchmark Evaluation Set:** Fixed random subset of 1,024 samples (budget $Q=250$, Stage C budget $\le 30$).
- **Multi-Engine Evaluation Set:** 99 samples flagged by $>50$ engines (budget 15 RL + 5 Stage C).
- **Comparative Baselines:** GAMMA-section, GAMMA-overlay, MAB, MalwareTotal, MiniMal.
- **Hardware Environment:** Ubuntu 20.04.5 LTS, Intel Xeon Platinum 8470Q CPU, NVIDIA RTX 5090 GPU (32GB), 90 GB RAM.
- **Target Metrics to Verify (Table 2 & Table 3):**
  - **EMBER Target:** ASR = 93.65%, $Q_{\text{used}} = 59.43$, $P = 35.44\%$
  - **MalConv Target:** ASR = 95.02%, $Q_{\text{used}} = 47.41$, $P = 8.39\%$
  - **Ablation Studies (Table 3):** w/o Warm-up, w/o library, w/o Minimization.
- Generate structured execution traces matching the VERITAS logging format.
