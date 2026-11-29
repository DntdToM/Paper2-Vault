# Implementation Plan: Rebuilding GRASP (IJCAI 2026 SOTA Hard-Label PE Evasion Baseline)

## Goal Description

The objective is to faithfully rebuild the **GRASP** (*Gradient-seeded Reinforcement Learning And Stealthy Pruning*) framework published at **IJCAI 2026** ([grasp.pdf](file:///c:/Users/Hacker.Nasa/Documents/Tài%20liệu%20Khoa%20học/Paper2/3-Scopes/PE/grasp.pdf)) in the designated directory:
`Paper2-Vault/baselines/PE/GRASP`

GRASP represents the state-of-the-art (SOTA) in **Hard-Label Black-Box Adversarial PE Malware Generation**, designed specifically to solve two acute dilemmas in existing black-box attacks:
1. **Combinatorial explosion in fixed-region discrete actions** (slack space, DOS stub, timestamps, header versions) where query-limited hard-label exploration collapses to random search.
2. **Excessive file-size inflation and noisy benign byte transplantation** (e.g., in GAMMA, MiniMal) that dilutes adversarial utility and creates high transmission/detection overhead.

GRASP addresses these through a 3-stage cascaded pipeline:
- **Stage A (Gradient-based Warm-Up):** Bypasses non-differentiability using **Gumbel-Softmax relaxation** over discrete surrogate inputs (MalConv on bytes, EMBER-DNN on features) to push malware near the decision boundary with **0 target queries** and **0 file overhead**.
- **Stage B (RL-based Refinement):** Uses a **Stateless Multi-Armed Bandit (MAB) with Thompson Sampling** to cross the boundary, accelerated by a dynamically maintained **Perturbation Library $\mathcal{L}$** (capacity $M=150$, initialized with 50 benign seeds, utility scoring $s_c = \alpha_c / \beta_c$) that caches and reuses verified high-utility byte chunks.
- **Stage C (Perturbation Minimization):** Employs a **coarse-to-fine sliding-window deletion strategy** across appended overlay bytes (budget $\le 30$ queries for ML models, $\le 5$ queries for VirusTotal) to prune redundant bytes while preserving evasion, feeding compact patterns back into $\mathcal{L}$.

The target directory structure will follow the modular, publication-grade standard established by **VERITAS** as referenced by the user.

> [!IMPORTANT]
> **Pure Attacker Model Scope (No Target Building):**
> This repository strictly builds the **GRASP Adversarial Evasion Model** (Stage A Warm-Up Agent with internal surrogates, Stage B MAB Agent with Perturbation Library $\mathcal{L}$, Stage C Sliding-Window Overlay Pruner, and PE mutation actions). Target detectors (victim models such as EMBER LightGBM or MalConv targets) are **NOT built, bundled, or trained** in this repository; the environment interacts with victim models purely via an external black-box oracle callback (`oracle_fn(pe_bytes) -> int`).

---

## User Review Required

> [!IMPORTANT]
> ### 1. Official Repository Status
> Although the paper cites `https://github.com/liuyutong619/GRASP` (Footnote 1, Page 2), inspection of the remote repository confirms that the authors have only committed a placeholder `README.md` with zero source code. Therefore, a complete, self-contained rebuild from first principles (grounded in the paper, CSV specifications, and VERITAS architecture) is mandatory.

> [!WARNING]
> ### 2. Discrepancies & Undisclosed Parameters in the Paper (Strict R4 Golden Rule Compliance)
> In accordance with our inviolable rule: **100% adherence to the paper, zero speculation/hallucination; undisclosed details are explicitly designated as `[DEFAULT CONFIGURATION]`**:
> 1. **Figure 1(C) vs. Section 4.4 Inversion:** Figure 1(C) in the paper visually labels window sizes from top to bottom as $l_n \rightarrow l_2 \rightarrow l_1$, whereas Section 4.4 text explicitly states: *"Starting from a coarse window size, we slide the window from left to right... We then progressively decrease the window size to refine the solution from coarse to fine"*. Our rebuild strictly implements **coarse-to-fine** ($l_1 > l_2 > \dots > l_n$).
> 2. **Undisclosed Sliding-Window Schedule:** The paper does not specify the exact numeric window sizes ($l_1, \dots, l_n$) nor the step size. We implement `[DEFAULT CONFIGURATION]`: an adaptive schedule based on the appended overlay size $K$:
>    $$l_1 = \min(4096, \max(512, 2^{\lfloor \log_2(K/4) \rfloor})), \quad l_{k+1} = \lfloor l_k / 2 \rfloor$$
>    stepping non-overlapping blocks across the overlay until $l_k < 64$ or the 30-query budget is exhausted.
> 3. **Undisclosed Stage A Adversarial Loss:** Section 4.2 states *"backpropagate the adversarial loss to update $\theta_i$"* without giving an explicit equation. We implement `[DEFAULT CONFIGURATION]`: standard Binary Cross-Entropy with Logits towards benign label $y=0$:
>    $$\mathcal{L}_{\text{adv}} = \log(1 + e^{z_{\text{mal}}})$$
>    where $z_{\text{mal}}$ is the malicious logit from the surrogate model.
> 4. **Dual-Role of Slack-Append (SA):** Table 1 lists `SA: Slack-Append` under "Grad.-based" actions, but Section 4.3 and Section 5.4 state that `SA` is *also* executed in Stage B using byte content from the Perturbation Library $\mathcal{L}$. Our implementation supports `SA` in both Stage A (gradient-optimized) and Stage B (MAB library injection).
> 5. **Undisclosed Proxy Distribution Initialization Logits:** Section 4.2 states $\theta_i$ is *"initialized to approximate the one-hot encoding of the original value"* without providing the numeric values. We implement `[DEFAULT CONFIGURATION]`: $\theta_{i,k} = 10.0$ if $k = \text{original\_val}$ else $0.0$.
> 6. **Undisclosed Gumbel-Softmax Temperature & Annealing Schedule:** Section 4.2 notes $\tau$ as the temperature parameter but provides no numeric values. We implement `[DEFAULT CONFIGURATION]`: $\tau_0 = 1.0$, annealed by factor $0.95$ per iteration down to $\tau_{\min} = 0.2$.
> 7. **Undisclosed Stage A Optimizer, Learning Rate & Steps:** Section 4.2 omits optimizer type, learning rate, and iteration count. We implement `[DEFAULT CONFIGURATION]`: Adam optimizer with $\text{lr} = 0.05$ running for $N_{\text{warmup}} = 50$ iterations.
> 8. **Undisclosed Discretization Bins $V$ for Feature Warm-Up:** Section 4.2 states $V$ values are uniformly selected from $[\min_i, \max_i]$ for continuous features VM/TM (while $V=256$ is fixed for bytes), but omits the numeric count for features. We implement `[DEFAULT CONFIGURATION]`: $V = 100$ bins.
> 9. **Undisclosed Surrogate EMBER-DNN Architecture:** Section 5.1 specifies a *"local surrogate 3-layer DNN model on the Ember feature space using Sorel20M"* but omits layer widths and activations. We implement `[DEFAULT CONFIGURATION]`: Fully-connected MLP $2381 \rightarrow 512 \rightarrow 256 \rightarrow 1$ with ReLU activations, Dropout $0.2$, and Sigmoid output.
> 10. **Undisclosed MAB Prior $(\alpha_0, \beta_0)$:** Section 4.3 defines $\text{Beta}(\alpha, \beta)$ tracking successes and failures without stating the prior. We implement `[DEFAULT CONFIGURATION]`: standard uninformative uniform prior $\text{Beta}(1, 1)$ ($\alpha_0 = 1, \beta_0 = 1$).
> 11. **Undisclosed Benign Seed Size Range:** Section 4.3 specifies 50 benign entries extracted from benign PE executables (Section 5.1: *"same benign section contents"*). We implement `[DEFAULT CONFIGURATION]`: benign section fragments extracted between 512 and 4096 bytes.

---

> [!NOTE]
> ### 3. MAB Reference Architecture (`evasion-models/MAB-malware-shorted`)
> GRASP's RL refinement stage directly builds upon the Multi-Armed Bandit (MAB) framework by Song et al. [2022] (Section 4.3). We explicitly reference the existing local implementation at `evasion-models/MAB-malware-shorted` (`core/bandit.py`, `core/arm.py`) for:
> - The core Bayesian Thompson Sampling selection logic: `samples = [np.random.beta(alpha, beta) for ...]`.
> - Arm state representation and Beta posterior update mechanism ($\alpha \leftarrow \alpha + 1$ on evasion success, $\beta \leftarrow \beta + 1$ on failure).
> - We extend this foundation with GRASP's dynamic **Perturbation Library $\mathcal{L}$** (capacity $M=150$, unverified benign seed initialization, utility-based scoring $s_c = \alpha_c / \beta_c$, and Stage C minimized overlay registration).

> [!NOTE]
> ### 4. Decoupled Codebase Implementation & Dataset Training
> Full codebase implementation (all 10 actions + pruning, differentiable surrogate forward/backward computation graphs for MalConv and EMBER-DNN, MAB engine with Perturbation Library, and pipeline orchestrators) will be constructed and verified using unit tests and existing local weights (`binary_malconv`, local EMBER). The formal training of surrogate weights will be executed using `scripts/train_surrogates.py` once the research group finalizes the benchmark dataset.

---

## Reference Architecture (VERITAS Alignment)

The baseline will be organized following the modular, publication-grade standard established by **VERITAS**:

### Structural Mapping: VERITAS vs. GRASP

| Component / Layer | VERITAS Reference | GRASP Baseline Implementation | Role in GRASP |
| :--- | :--- | :--- | :--- |
| **`actions/`** | `pe_mutator.py`, `base_action.py`, `cfg_nop_actions.py`... | `pe_mutator.py`, `base_action.py`, `overlay_pruner.py`, `benign_extractor.py` | 10 atomic PE actions (Table 1) + Stage C sliding-window pruning + benign fragment harvesting |
| **`agent/`** | `veritas_agent.py`, `agent_network.py`, `per_buffer.py` | `warmup_agent.py`, `mab_agent.py`, `perturbation_library.py`, `grasp_pipeline.py` | Stage A Gumbel-Softmax optimizer + Stage B Thompson Sampling MAB + Dynamic Perturbation Library $\mathcal{L}$ + 3-Stage orchestrator |
| **`env/`** | `malware_env.py`, `adv_RL_env/` | `malware_env.py`, `surrogate_detector.py` | Hard-label black-box environment ($Q=250$), external oracle callback interface, Differentiable PyTorch surrogates |
| **`features/`** | `state_builder.py` | `ember_extractor.py`, `byte_extractor.py`, `pe_structure.py` | EMBER 2381-dim feature extractor, Raw 2MB byte sequence extractor, LIEF/pefile structural parser |
| **`models/`** | `checkpoints/` | `surrogates/` (MalConv, EMBER-DNN), `checkpoints/` | Neural weights and architectures for internal Stage A surrogate models |
| **`configs/`** | `train.yaml`, `test.yaml` | `default.yaml`, `attack.yaml` | Attack configurations, query budgets, library capacities, and surrogate configs |
| **`data/`** | `benign_content/`, `dataset/` | `benign_seeds/`, `samples/` | 50 initial benign seeds for $\mathcal{L}$, evaluation malware binaries |
| **`scripts/`** | `train.py`, `test.py`, `prepare_benign_content.py` | `run_grasp.py`, `eval_batch.py`, `extract_benign_seeds.py`, `verify_evaded_pe.py`, `train_surrogates.py` | End-to-end evaluation, seed preparation, structural & sandbox verification, surrogate training |
| **`utils/`** | `RetDec/`, `upx/` | `pe_utils.py`, `logger.py`, `metrics.py` | Safe PE binary I/O in `/dev/shm`, metrics calculation (ASR, $Q_{\text{used}}$, Perturbation Rate $P$) |
| **Root Files** | `README.md`, `how-to-run.md`, `requirements.txt` | `README.md`, `how-to-run.md`, `requirements.txt` | Reproducibility documentation, execution guide, environment dependencies |

---

## Detailed Algorithmic & Mathematical Specifications

### 0. Threat Model & Adversary Optimization Goal (Section 3, Eq. 1)
Given a malicious PE file $x$, the adversary's goal is to craft a perturbation $\delta$ to generate an adversarial malware sample $x_{\text{adv}}$ that misleads the black-box detector $f$, strictly preserves original malicious functionality $\mathcal{F}(x)$, and minimizes file-size inflation within a query budget $Q$:
$$\min_{\delta} \frac{\text{size}(x_{\text{adv}}) - \text{size}(x)}{\text{size}(x)}, \quad \text{s.t.} \begin{cases} f(x_{\text{adv}}) \neq f(x) \\ \mathcal{F}(x_{\text{adv}}) = \mathcal{F}(x) \\ q \le Q \end{cases} \quad (1)$$

```mermaid
flowchart TD
    subgraph StageA["(A) Gradient-based Warm-Up (0 Queries, 0 Overhead)"]
        RawPE["Input PE Binary x"] --> LIEFParse["LIEF / pefile Structural Parser"]
        LIEFParse --> ByteBranch["Bytes-level Branch (SA, DA)"]
        LIEFParse --> FeatBranch["Feature-level Branch (VM, TM)"]
        
        ByteBranch --> GS_Byte["Gumbel-Softmax Relaxation<br/>D_shared in R^(256x8) (MalConv Surrogate)"]
        FeatBranch --> GS_Feat["Uniform Discretization V bins<br/>D_i in R^(Vx1) (EMBER-DNN)"]
        
        GS_Byte --> BackpropA["Backpropagate Adversarial Loss<br/>L_adv = log(1 + exp(z_mal))"]
        GS_Feat --> BackpropA
        BackpropA --> UpdateProxy["Update proxy distribution theta_i with Adam"]
        UpdateProxy --> SampleDiscrete["Sample discrete values from converged theta_i<br/>Reconstruct warm-started PE x_warm"]
    end

    subgraph StageB["(B) RL-based Refinement (Hard-Label Black-Box, Budget Q <= 250)"]
        SampleDiscrete --> TargetCheckA{"Query External Oracle<br/>oracle_fn(x_warm) == 0?"}
        TargetCheckA -- "Yes (Already evades)" --> SkipB["Skip Stage B"]
        TargetCheckA -- "No (Still detected)" --> MABLoop["Stateless Multi-Armed Bandit Loop"]
        
        PertLib[("Perturbation Library L<br/>Capacity M=150<br/>50 Benign Seeds<br/>Score s_c = alpha_c / beta_c")] <--> MABLoop
        
        MABLoop --> ArmSelect["Thompson Sampling:<br/>Sample theta_k ~ Beta(alpha_k, beta_k)<br/>k* = argmax theta_k"]
        ArmSelect --> ArmType{"Arm Type?"}
        ArmType -- "Generic (Exploration)" --> FreshContent["Sample fresh content c on-the-fly"]
        ArmType -- "Specific (Exploitation)" --> CachedContent["Retrieve high-utility c from L"]
        
        FreshContent --> ApplyAction["Apply Action a in {OA, AS, SR, RC, RD, BC, SA}"]
        CachedContent --> ApplyAction
        
        ApplyAction --> QueryTarget["Query External Oracle oracle_fn(x_adv)<br/>q = q + 1"]
        QueryTarget --> EvalVerdict{"oracle_fn(x_adv) == 0?"}
        EvalVerdict -- "No (Fail)" --> UpdateBeta["beta_k* = beta_k* + 1<br/>Check if q >= 250"]
        UpdateBeta --> MABLoop
        EvalVerdict -- "Yes (Success!)" --> UpdateAlpha["alpha_k* = alpha_k* + 1<br/>Advance to Stage C"]
    end

    subgraph StageC["(C) Perturbation Minimization (Budget <= 30 Queries)"]
        UpdateAlpha --> OverlayCheck{"Overlay Appended?"}
        SkipB --> FinalOut["Adversarial PE x_adv"]
        OverlayCheck -- "No" --> FinalOut
        OverlayCheck -- "Yes" --> SlideWindow["Coarse-to-Fine Sliding Window<br/>l_1 > l_2 > ... > l_n"]
        
        SlideWindow --> TentativeDelete["Tentatively delete window bytes [o, o+l)"]
        TentativeDelete --> QueryMinTarget["Query External Oracle oracle_fn(x_candidate)<br/>q_C = q_C + 1"]
        QueryMinTarget --> StillEvades{"Still Evades?<br/>oracle_fn(x_candidate) == 0"}
        StillEvades -- "Yes" --> AcceptDelete["Accept deletion (keep smaller candidate)"]
        StillEvades -- "No" --> RestoreBytes["Reject deletion (restore bytes)"]
        
        AcceptDelete --> CheckMinBudget{"q_C >= 30 or window < 64?"}
        RestoreBytes --> CheckMinBudget
        CheckMinBudget -- "No" --> SlideWindow
        CheckMinBudget -- "Yes" --> InsertLib["Insert minimized compact overlay c_min into L"]
        InsertLib --> FinalOut
    end
```

### 1. Stage A: Gradient-based Warm-Up

- **Objective:** Move the sample $x$ towards the target decision boundary without making any target queries (0 target queries, 0 file size overhead).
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
  Reconstructed binary written back via LIEF/pefile preserving checksum and alignment.

### 2. Stage B: RL-based Refinement (Stateless MAB)

- **Search Space:** Arms represent action-content tuples $\langle a, c \rangle$ (Section 4.3).
  Candidate actions $\mathcal{A}_{\text{RL}} = \{\text{OA}, \text{AS}, \text{SR}, \text{RC}, \text{RD}, \text{BC}, \text{SA}\}$ (Table 1, Section 4.3 & 5.4).
- **Two Arm Modalities (Section 4.3):**
  1. **Generic Arms (Exploration):** Content $c$ dynamically generated on-the-fly (e.g., random benign slice, random section name).
  2. **Specific Arms (Exploitation):** Content $c$ is a fixed entry retrieved from the Perturbation Library $\mathcal{L}$.
- **Posterior Tracking & Thompson Sampling (Section 4.3):**
  Each arm maintains $(\alpha_k, \beta_k)$ counting successes and failures. `[DEFAULT CONFIGURATION: Initialized to uninformative prior (1, 1)]`.
  At each step:
  $$\theta_k \sim \text{Beta}(\alpha_k, \beta_k) \quad \forall k$$
  $$k^* = \arg\max_k \theta_k$$
- **Reward & Feedback (Section 4.3 & 5.4):**
  - Standard ML detector (Hard-Label, Section 4.3):
    - If $\text{oracle\_fn}(x_{\text{adv}}) = 0$: $\alpha_{k^*} \leftarrow \alpha_{k^*} + 1$ (Evasion successful $\rightarrow$ advance to Stage C).
    - If $\text{oracle\_fn}(x_{\text{adv}}) = 1$: $\beta_{k^*} \leftarrow \beta_{k^*} + 1$ (Continue if total queries $q < Q=250$).
  - VirusTotal mode (Multi-Engine Malicious Score, Section 5.4):
    - If $\text{VT\_Score}_{t} < \text{VT\_Score}_{t-1}$: positive reward ($\alpha_{k^*} \leftarrow \alpha_{k^*} + 1$).
    - Else: negative reward ($\beta_{k^*} \leftarrow \beta_{k^*} + 1$). Budget: 15 queries.

### 3. Dynamic Perturbation Library $\mathcal{L}$

- **Capacity Limit:** $M = 150$ entries (Section 4.3).
- **Initialization:** 50 content entries extracted from benign PE executables (Section 4.3 & 5.1). `[DEFAULT CONFIGURATION: Benign section fragments between 512 and 4096 bytes]`.
- **Utility Scoring (Section 4.3):**
  For any stored content entry $c \in \mathcal{L}$:
  $$\alpha_c = \sum_{a} \alpha_{a, c}, \quad \beta_c = \sum_{a} \beta_{a, c}, \quad s_c = \frac{\alpha_c}{\beta_c}$$
  *(Implementation detail: $s_c = \frac{\alpha_c}{\beta_c + \epsilon}$ with $\epsilon = 10^{-6}$ to prevent division by zero).*
- **Dynamic Eviction Policy (Section 4.3):**
  When a new compact content $c_{\text{new}}$ arrives from Stage C and $|\mathcal{L}| \ge M$:
  1. *Preferential Eviction:* Search for unverified benign seeds (entries in $\mathcal{L}$ that have never been selected in any MAB arm). Evict the first unverified seed found.
  2. *Utility Eviction:* If all entries have been registered and tested, evict the lowest-utility content:
     $$c_{\text{remove}} = \arg\min_{c \in \mathcal{L}} s_c$$

### 4. Stage C: Coarse-to-Fine Sliding-Window Overlay Pruning

- **Input:** Successful adversarial executable $x_{\text{adv}}$ having appended overlay bytes of length $K$ (Section 4.4). If no overlay was appended by Stage B, Stage C is skipped.
- **Local Query Budget:** $Q_C = 30$ queries for ML detectors (Section 5.2), $Q_C = 5$ queries for VirusTotal (Section 5.4).
- **Window Schedule:** Coarse-to-fine sliding window (Section 4.4 text: *"Starting from a coarse window size... progressively decrease the window size to refine the solution from coarse to fine"*).
  `[DEFAULT CONFIGURATION: Adaptive halving schedule]`:
  $$l_1 = \min(4096, \max(512, 2^{\lfloor \log_2(K/4) \rfloor})), \quad l_{k+1} = \lfloor l_k / 2 \rfloor$$
  down to $l_{\min} = 64$ bytes.
- **Sliding Deletion (Section 4.4):**
  For each window size $l$:
  Slide left-to-right across the remaining overlay at offset $o = 0, l, 2l, \dots$
  Tentatively carve out bytes in $[o, o+l)$:
  - Query target detector oracle $\text{oracle\_fn}(x_{\text{candidate}})$.
  - If $\text{oracle\_fn}(x_{\text{candidate}}) == 0$ (evasion intact): Commit deletion!
  - If $\text{oracle\_fn}(x_{\text{candidate}}) == 1$ (evasion lost): Roll back deletion.
  - Decrement remaining budget; terminate immediately if $q_C \ge Q_C$ or window is too small ($l < 64$).
- **Library Feedback (Section 4.4 & Figure 1):** Extract remaining minimized overlay $c_{\text{min}}$, register it into $\mathcal{L}$ as proven compact adversarial content.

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
│   ├── mab_agent.py          # Reference-adapted from evasion-models/MAB-malware-shorted/core/bandit.py
│   ├── perturbation_library.py
│   └── grasp_pipeline.py
├── env/
│   ├── __init__.py
│   ├── malware_env.py
│   └── surrogate_detector.py
├── features/
│   ├── __init__.py
│   ├── ember_extractor.py
│   ├── byte_extractor.py
│   └── pe_structure.py
├── models/
│   ├── __init__.py
│   ├── surrogates/
│   │   ├── malconv_surrogate.py
│   │   └── ember_dnn_surrogate.py
│   └── checkpoints/
├── configs/
│   ├── default.yaml
│   └── attack.yaml
├── scripts/
│   ├── extract_benign_seeds.py
│   ├── train_surrogates.py
│   ├── run_grasp.py
│   ├── eval_batch.py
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
│   └── test_functionality.py
├── .gitignore
├── how-to-run.md
├── README.md
└── requirements.txt
```

### 1. `actions/pe_mutator.py` & `actions/base_action.py`
Implements the 10 atomic actions from Table 1, strictly preserving PE structural invariants:

```python
# Exact 10 atomic actions mapped from Table 1 and ACTIONS.csv:
1. grasp_sa_slack_append(binary_bytes, slack_bytes) -> bytes
   # Injects into section slack space (SizeOfRawData - VirtualSize).
   # Does NOT increase disk file size. Preserves FileAlignment.
2. grasp_da_dos_append(binary_bytes, dos_bytes) -> bytes
   # Writes into unused DOS stub between 0x40 and e_lfanew.
   # Preserves 'MZ' magic and e_lfanew pointer at 0x3C.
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
    def __init__(self, oracle_fn, max_queries=30, min_window=64):
        self.oracle_fn = oracle_fn
        self.max_queries = max_queries  # Budget: <= 30 for ML targets, <= 5 for VT (Section 5.2 & 5.4)
        self.min_window = min_window    # [DEFAULT CONFIGURATION: 64 bytes]

    def prune(self, pe_bytes: bytes, original_len: int) -> Tuple[bytes, bytes, int]:
        # Identifies overlay: pe_bytes[original_len:]
        # Computes adaptive window schedule l_1 > l_2 > ... > l_n [DEFAULT CONFIGURATION]
        # Iteratively deletes windows tentatively; accepts if oracle_fn returns 0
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
        # Minimizes adversarial loss; samples argmax theta_i on convergence
        
    def optimize_features(self, ember_features: np.ndarray, target_indices: List[int]) -> np.ndarray:
        # Uniformly discretizes continuous features into V bins [DEFAULT CONFIGURATION: V=100]
        # Optimizes proxy distributions theta_i against EMBER-DNN surrogate
```

### 4. `agent/mab_agent.py` & `agent/perturbation_library.py`
Stateless Thompson Sampling Multi-Armed Bandit and Dynamic Library $\mathcal{L}$:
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

### 5. `env/malware_env.py` & `env/surrogate_detector.py`
Black-box environment and internal surrogate models:
- `MalwareEnv`: Implements the black-box interaction environment. Accepts an external black-box oracle callback (`oracle_fn: Callable[[bytes], int]`), tracks query count $q$, strictly enforces query budget ($Q \le 250$ total, $\le 30$ in Stage C), applies candidate actions, and computes perturbation metrics. Does NOT build or bundle target models internally.
- `SurrogateDetector`: Exposes the differentiable PyTorch computation graph used strictly *internally* by GRASP's Stage A warm-up agent:
  - `MalConvSurrogate`: Differentiable byte embedding graph ($D_{\text{shared}} \in \mathbb{R}^{256 \times 8}$).
  - `EmberDNNSurrogate`: 3-layer MLP on 2381 EMBER features. `[DEFAULT CONFIGURATION: 2381 -> 512 -> 256 -> 1 with ReLU, Dropout 0.2, Sigmoid]`.

---

## Verification & Testing Protocol

To satisfy the user's strict requirement (*"mọi thứ phải được kiểm định thật chặt chẽ, ko được bỏ qua hoặc hallucinated"*), the rebuild will include exhaustive test suites:

### 1. Structural Invariants & Action Unit Tests (`tests/test_actions.py`)
- Test that every one of the 10 atomic actions produces a valid PE binary verifiable by `lief.PE.parse` and `pefile.PE`.
- Verify `grasp_sa_slack_append` does NOT increase total file size (`os.path.getsize(mod) == os.path.getsize(orig)`).
- Verify `grasp_da_dos_append` preserves `MZ` header (`b"MZ" == bytes[:2]`) and valid `e_lfanew` pointer at `0x3C`.
- Verify CheckSum (zeroed out for BC), DataDirectory (zeroed for RC/RD), and section header invariants (SR/AS).

### 2. Gradient Flow & Warm-Up Differentiability (`tests/test_gumbel_warmup.py`)
- Verify that `theta.grad` is strictly non-zero and non-NaN during backward passes through `GumbelSoftmaxWarmUp` on both MalConv and EMBER-DNN.
- Confirm that 50 warm-up iterations shift the predicted malicious probability downward without corrupting byte syntax.

### 3. MAB & Library Maintenance (`tests/test_mab_library.py`)
- Test Thompson sampling arm selection under known $(\alpha, \beta)$ priors.
- Verify that when library capacity $M=150$ is exceeded, an unverified benign seed is evicted first.
- Verify that when all entries are verified, the lowest utility score $s_c = \alpha_c / \beta_c$ is evicted.

### 4. Sliding-Window Overlay Pruning (`tests/test_pruning.py`)
- Attach a dummy 50KB overlay to a benign binary.
- Run `SlidingWindowOverlayPruner` with a mock detector; verify that redundant segments are deleted, file size decreases, and query budget $\le 30$ is strictly respected.

### 5. Functionality Preservation Verification Protocol (`tests/test_functionality.py`, Section 5.5)
Strictly matches the paper's validation methodology:
- **Sandbox Platform:** Threatbook Cloud Sandbox (API / sandbox environment).
- **Test Sample Size:** 50 randomly sampled malware binaries.
- **Evaluation Variants:** 4 variants evaluated per binary:
  1. Post-Warm-up variant (Stage A).
  2. Post-RL Refinement variant (Stage B).
  3. Post-Perturbation Minimization variant (Stage C).
  4. Individual action variants for each action in Table 1.
- **Pass Criterion:** The behavioral signatures returned for the perturbed variant must include **100% of all original malicious signatures** reported for the unmodified sample.

### 6. End-to-End Benchmark Replication (`scripts/eval_batch.py`)
Strictly matches experimental setup in Section 5.1 & Table 2:
- **Corpus & Filtering:** VirusShare-499 (Aug 2025), filtered to binaries detected as malicious by BOTH MalConv and EMBER (3,921 candidate samples).
- **Benchmark Evaluation Set:** Fixed random subset of 1,024 samples (budget $Q=250$, Stage C budget $\le 30$).
- **VirusTotal Set:** 99 samples flagged by $>50$ VT engines (budget 15 RL + 5 Stage C).
- **Baselines:** GAMMA-section, GAMMA-overlay, MAB, MalwareTotal, MiniMal.
- **Hardware Environment:** Ubuntu 20.04.5 LTS, Intel Xeon Platinum 8470Q CPU, NVIDIA RTX 5090 GPU (32GB), 90 GB RAM.
- **Metrics to Verify (Table 2 & Table 3):**
  - **EMBER Target:** ASR = 93.65%, $Q_{\text{used}} = 59.43$, $P = 35.44\%$
  - **MalConv Target:** ASR = 95.02%, $Q_{\text{used}} = 47.41$, $P = 8.39\%$
  - **Ablation Studies (Table 3):** w/o Warm-up, w/o library, w/o Minimization.
- Generate detailed execution traces matching the VERITAS logging style.
