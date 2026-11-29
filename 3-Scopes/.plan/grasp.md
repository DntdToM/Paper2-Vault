# Implementation Plan: GRASP Robustness Evaluation Pipeline

## Goal Description

The objective is to implement the **GRASP** (*Gradient-seeded Reinforcement Learning And Stealthy Pruning*) model robustness evaluation framework for Windows PE classifiers in:
`Paper2-Vault/baselines/PE/GRASP`

GRASP evaluates hard-label black-box classifier decision boundaries under format-preserving binary modifications across three stages:
- **Stage A (Gradient-based Warm-Up):** Uses Gumbel-Softmax relaxation over discrete surrogate representations (byte-level surrogate and structural feature surrogate) to update candidate parameters with 0 target queries and 0 file-size growth.
- **Stage B (Reinforcement Learning Refinement):** Uses a Stateless Multi-Armed Bandit (MAB) with Bayesian Thompson Sampling and a bounded **Candidate Pattern Library $\mathcal{L}$** (capacity $M=150$, initialized with 50 reference seeds, utility score $s_c = \alpha_c / \beta_c$) to test decision boundary behavior.
- **Stage C (Overlay Pruning):** Uses a coarse-to-fine sliding-window deletion schedule over appended trailing bytes (query budget $\le 30$ for ML models) to trim redundant bytes while preserving evaluation outcomes, feeding compact patterns back into $\mathcal{L}$.

The architecture follows a modular layout aligned with **VERITAS**.

> [!IMPORTANT]
> ### End-to-End Robustness Evaluation Pipeline: Offline Phase + Online Phase
> 1. **Offline Phase (Stage A Gradient Warm-Up):** Optimizes header and byte parameters (`SA`, `DA`, `VM`, `TM`) against internal differentiable surrogates with 0 target queries and 0 size overhead, producing pre-conditioned candidates $x_{\text{warm}}$.
> 2. **Online Phase (Stage B MAB Refinement & Stage C Pruning):** Queries the target classifier (`models/targets/malconv_target.py`, loaded from `malconv.pth`) under hard-label binary feedback ($Q \le 250$), followed by Stage C pruning ($\le 30$ queries) to produce final evaluation candidates ($x_{\text{adv}}$) saved under `outputs/aes/{group}/{sample_name}`.

---

## Technical Specifications & Parameter Disclosure

> [!IMPORTANT]
> ### 1. Reference Implementation Notes
> Because the upstream repository only contains a placeholder `README.md`, this plan specifies a self-contained implementation grounded in the paper, reference MAB utilities (`evasion-models/MAB-malware-shorted`), and VERITAS conventions.

> [!WARNING]
> ### 2. Default Configurations
> Undisclosed implementation details use explicit `[DEFAULT CONFIGURATION]` values:
> 1. **Schedule Ordering:** Coarse-to-fine window sizes ($l_1 > l_2 > \dots > l_n$) from larger blocks down to smaller blocks.
> 2. **Sliding-Window Schedule:** For trailing block length $K$:
>    $$l_1 = \min(4096, \max(512, 2^{\lfloor \log_2(K/4) \rfloor})), \quad l_{k+1} = \lfloor l_k / 2 \rfloor$$
>    stepping non-overlapping windows until $l_k < 64$ or the 30-query budget is reached.
> 3. **Stage A Loss Function:** Binary cross-entropy with logits toward target class 0:
>    $$\mathcal{L}_{\text{loss}} = \log(1 + e^{z_{\text{pos}}})$$
>    where $z_{\text{pos}}$ is the surrogate logit output.
> 4. **Dual-Role of Slack-Append (SA):** Supported in both Stage A (gradient-based) and Stage B (library-assisted).
> 5. **Proxy Distribution Initialization:** $\theta_{i,k} = 10.0$ if $k = \text{original\_val}$ else $0.0$.
> 6. **Gumbel-Softmax Temperature Schedule:** $\tau_0 = 1.0$, annealed by $0.95$ per step down to $\tau_{\min} = 0.2$.
> 7. **Stage A Optimizer & Steps:** Adam optimizer with $\text{lr} = 0.05$ for $N_{\text{warmup}} = 50$ iterations.
> 8. **Discretization Bins $V$:** $V = 100$ uniform bins for continuous numerical features (`VM`, `TM`); $V = 256$ for raw byte values.
> 9. **Feature Surrogate Architecture:** 3-layer MLP on 2381 features ($2381 \rightarrow 512 \rightarrow 256 \rightarrow 1$) with ReLU, Dropout $0.2$, and Sigmoid output.
> 10. **MAB Prior $(\alpha_0, \beta_0)$:** Uniform prior $\text{Beta}(1, 1)$ ($\alpha_0 = 1, \beta_0 = 1$).
> 11. **Seed Size Range:** Reference segments between 512 and 4096 bytes.
> 12. **Surrogate Focus:** Byte surrogate for `SA`/`DA` and feature surrogate for `VM`/`TM`.
> 13. **MAB Reference (`evasion-models/MAB-malware-shorted`):** Adapts Thompson Sampling (`np.random.beta(alpha, beta)`) and posterior updates ($\alpha \leftarrow \alpha + 1$, $\beta \leftarrow \beta + 1$), extended with library $\mathcal{L}$ ($M=150$, utility $s_c = \alpha_c / \beta_c$).
> 14. **Online Target Model:** MalConv classifier (`models/targets/malconv_target.py`) loading `malconv.pth` (threshold $0.5$).
> 15. **Decoupled Execution:** Delivers runnable code, unit tests, and CLI pipelines supporting existing local checkpoints.
> 16. **Clean Repository:** Excludes non-runtime paper/note assets from the baseline folder.

---

## Reference Architecture (VERITAS Alignment)

| Component / Layer | VERITAS Reference | GRASP Implementation | Role |
| :--- | :--- | :--- | :--- |
| **`actions/`** | `pe_mutator.py`, `base_action.py` | `pe_mutator.py`, `base_action.py`, `overlay_pruner.py`, `benign_extractor.py` | 10 format-preserving PE actions + Stage C pruning + seed extraction |
| **`agent/`** | `veritas_agent.py`, `per_buffer.py` | `warmup_agent.py`, `mab_agent.py`, `perturbation_library.py`, `grasp_pipeline.py` | Stage A warm-up + Stage B MAB + Library $\mathcal{L}$ + 3-stage pipeline |
| **`env/`** | `malware_env.py`, `adv_RL_env/` | `malware_env.py`, `target_detector.py`, `surrogate_detector.py` | Query-budgeted environment ($Q=250$), target oracle, differentiable surrogates |
| **`features/`** | `state_builder.py` | `ember_extractor.py`, `byte_extractor.py`, `pe_structure.py` | 2381-dim feature extractor, byte sequence extractor, LIEF/pefile parser |
| **`models/`** | `checkpoints/` | `surrogates/`, `targets/malconv_target.py`, `checkpoints/malconv.pth` | Surrogate models, target classifier, pretrained checkpoint |
| **`outputs/`** | `outputs/evasive/`, `outputs/aes/` | `outputs/aes/{group}/`, `outputs/logs/`, `outputs/metrics/` | Output candidates by group, trajectory logs, summary JSON metrics |
| **`configs/`** | `train.yaml`, `test.yaml` | `default.yaml`, `attack_malconv.yaml` | Budgets ($Q=250$, Stage C $\le 30$), library capacity ($M=150$), paths |
| **`data/`** | `benign_content/`, `dataset/` | `benign_seeds/`, `samples/` | 50 initial reference seeds and test samples |
| **`scripts/`** | `train.py`, `test.py` | `run_grasp.py`, `eval_batch.py`, `extract_benign_seeds.py`, `verify_evaded_pe.py`, `train_surrogates.py` | Single-sample runner, batch evaluation, seed/verification/training scripts |
| **`utils/`** | `RetDec/`, `upx/` | `pe_utils.py`, `logger.py`, `metrics.py` | Safe PE I/O, logging, metrics (ASR, $Q_{\text{used}}$, size-change ratio $P$) |
| **Root Files** | `README.md`, `how-to-run.md` | `README.md`, `how-to-run.md`, `requirements.txt` | Usage docs and dependencies |

---

## Detailed Algorithmic & Mathematical Specifications

### 0. Robustness Objective (Eq. 1)
Given input binary $x$, find a format-preserving modification $\delta$ yielding candidate $x_{\text{adv}}$ under semantic preservation $\mathcal{F}(x)$ and query budget $Q$:
$$\min_{\delta} \frac{\text{size}(x_{\text{adv}}) - \text{size}(x)}{\text{size}(x)}, \quad \text{s.t.} \begin{cases} f(x_{\text{adv}}) \neq f(x) \\ \mathcal{F}(x_{\text{adv}}) = \mathcal{F}(x) \\ q \le Q \end{cases} \quad (1)$$

```mermaid
flowchart TD
    subgraph PhaseOffline["Phase 1 (Offline): Gradient-based Warm-Up (0 Target Queries, 0 Overhead)"]
        RawPE["Input PE Binary x"] --> LIEFParse["LIEF / pefile Parser"]
        LIEFParse --> ByteBranch["Bytes-level Branch (SA, DA)"]
        LIEFParse --> FeatBranch["Feature-level Branch (VM, TM)"]
        
        ByteBranch --> GS_Byte["Gumbel-Softmax Relaxation<br/>D_shared in R^(256x8) (MalConv Surrogate)"]
        FeatBranch --> GS_Feat["Uniform Discretization V bins<br/>D_i in R^(Vx1) (EMBER-DNN Surrogate)"]
        
        GS_Byte --> BackpropA["Backpropagate Surrogate Loss<br/>L_loss = log(1 + exp(z_pos))"]
        GS_Feat --> BackpropA
        BackpropA --> UpdateProxy["Update proxy distribution theta_i with Adam"]
        UpdateProxy --> SampleDiscrete["Sample discrete values from converged theta_i<br/>Reconstruct pre-conditioned PE x_warm"]
    end

    subgraph PhaseOnlineB["Phase 2 (Online): RL-based Refinement (Querying Target, Q <= 250)"]
        SampleDiscrete --> TargetCheckA{"Query Target Classifier<br/>f_target(x_warm) == 0?"}
        TargetCheckA -- "Yes (Already crossed)" --> SkipB["Skip Stage B"]
        TargetCheckA -- "No (Positive)" --> MABLoop["Stateless Multi-Armed Bandit Loop"]
        
        PertLib[("Pattern Library L<br/>Capacity M=150<br/>50 Reference Seeds<br/>Score s_c = alpha_c / beta_c")] <--> MABLoop
        
        MABLoop --> ArmSelect["Thompson Sampling:<br/>Sample theta_k ~ Beta(alpha_k, beta_k)<br/>k* = argmax theta_k"]
        ArmSelect --> ArmType{"Arm Type?"}
        ArmType -- "Generic (Exploration)" --> FreshContent["Sample fresh segment on-the-fly"]
        ArmType -- "Specific (Exploitation)" --> CachedContent["Retrieve high-utility pattern from L"]
        
        FreshContent --> ApplyAction["Apply Action a in {OA, AS, SR, RC, RD, BC, SA}"]
        CachedContent --> ApplyAction
        
        ApplyAction --> QueryTarget["Query Target Classifier<br/>f_target(x_candidate)<br/>q = q + 1"]
        QueryTarget --> EvalVerdict{"f_target == 0?"}
        EvalVerdict -- "No" --> UpdateBeta["beta_k* = beta_k* + 1<br/>Check if q >= 250"]
        UpdateBeta --> MABLoop
        EvalVerdict -- "Yes (Boundary crossed)" --> UpdateAlpha["alpha_k* = alpha_k* + 1<br/>Advance to Stage C"]
    end

    subgraph PhaseOnlineC["Phase 3 (Online): Overlay Pruning (Querying Target, Budget <= 30)"]
        UpdateAlpha --> OverlayCheck{"Overlay Appended?"}
        SkipB --> SaveFinal["Final Evaluation Candidate x_adv<br/>Export to outputs/aes/group/sample.exe"]
        OverlayCheck -- "No" --> SaveFinal
        OverlayCheck -- "Yes" --> SlideWindow["Coarse-to-Fine Sliding Window<br/>l_1 > l_2 > ... > l_n"]
        
        SlideWindow --> TentativeDelete["Tentatively remove window bytes [o, o+l)"]
        TentativeDelete --> QueryMinTarget["Query Target<br/>f_target(x_candidate)<br/>q_C = q_C + 1"]
        QueryMinTarget --> StillEvades{"Still Valid?<br/>f_target == 0"}
        StillEvades -- "Yes" --> AcceptDelete["Accept deletion (retain smaller candidate)"]
        StillEvades -- "No" --> RestoreBytes["Reject deletion (restore bytes)"]
        
        AcceptDelete --> CheckMinBudget{"q_C >= 30 or window < 64?"}
        RestoreBytes --> CheckMinBudget
        CheckMinBudget -- "No" --> SlideWindow
        CheckMinBudget -- "Yes" --> InsertLib["Insert compact pattern c_min into L"]
        InsertLib --> SaveFinal
    end
```

### 1. Stage A: Gradient-based Warm-Up
- **Gumbel-Softmax Relaxation (Eq. 2):**
  $$w_{i,k} = \frac{\exp((\theta_{i,k} + g_{i,k}) / \tau)}{\sum_{j=1}^V \exp((\theta_{i,j} + g_{i,j}) / \tau)} \quad (2)$$
  with $g_{i,k} = -\log(-\log(u_{i,k}))$, $u_{i,k} \sim \mathcal{U}(0, 1)$, initial $\theta_{i,k} = 10.0$ at original index else $0.0$, $\tau_0 = 1.0 \rightarrow 0.2$ (decay $0.95$), Adam $\text{lr}=0.05$, $N_{\text{warmup}}=50$.
- **Embeddings:** Shared byte matrix $D_{\text{shared}} \in \mathbb{R}^{256 \times 8}$ ($e_i = w_i^\top D_{\text{shared}}$) and uniform bin dictionaries $D_i \in \mathbb{R}^{V \times 1}$ ($V=100$).
- **Discrete Reconstruction:** $F_i^* = \arg\max_k \theta_{i,k}$ applied via LIEF/pefile preserving structure and alignment.

### 2. Stage B: Reinforcement Learning Refinement (Stateless MAB)
- **Arms:** Action-content pairs $\langle a, c \rangle$ with actions $\{\text{OA}, \text{AS}, \text{SR}, \text{RC}, \text{RD}, \text{BC}, \text{SA}\}$.
- **Arm Modalities:** Generic arms (on-the-fly segments) and Specific arms (cached entries from $\mathcal{L}$).
- **Thompson Sampling:** Sample $\theta_k \sim \text{Beta}(\alpha_k, \beta_k)$, pick $k^* = \arg\max_k \theta_k$. Update $\alpha_{k^*} \leftarrow \alpha_{k^*} + 1$ on class flip ($f(x_{\text{adv}}) = 0$) or $\beta_{k^*} \leftarrow \beta_{k^*} + 1$ otherwise, within budget $Q \le 250$.

### 3. Dynamic Pattern Library $\mathcal{L}$
- Capacity $M = 150$, initialized with 50 reference segments (512–4096 bytes).
- Utility score: $s_c = \alpha_c / \beta_c$ (with $\epsilon = 10^{-6}$ guard in code).
- Eviction when full: evict unverified seed first if present; otherwise evict $\arg\min_{c \in \mathcal{L}} s_c$.

### 4. Stage C: Coarse-to-Fine Sliding-Window Pruning
- Runs on trailing appended bytes of length $K$ if present, with local budget $Q_C \le 30$ and minimum window $64$ bytes.
- Slides window left-to-right; commits deletion if $f(x_{\text{candidate}}) == 0$, else reverts; inserts remaining compact segment into $\mathcal{L}$.

---

## Detailed Component Specifications & Code Blueprint

Target directory: `Paper2-Vault/baselines/PE/GRASP`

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
│   ├── mab_agent.py
│   ├── perturbation_library.py
│   └── grasp_pipeline.py
├── env/
│   ├── __init__.py
│   ├── malware_env.py
│   ├── target_detector.py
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
│   ├── targets/
│   │   └── malconv_target.py
│   └── checkpoints/
│       └── malconv.pth
├── configs/
│   ├── default.yaml
│   └── attack_malconv.yaml
├── outputs/
│   ├── aes/
│   ├── logs/
│   └── metrics/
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
│   ├── test_functionality.py
│   └── test_end_to_end_malconv.py
├── .gitignore
├── how-to-run.md
├── README.md
└── requirements.txt
```

### 1. `actions/pe_mutator.py` & `actions/base_action.py`
Implements the 10 format-preserving PE actions:
1. `grasp_sa_slack_append(binary_bytes, slack_bytes) -> bytes` (modifies section slack space; keeps file size unchanged)
2. `grasp_da_dos_append(binary_bytes, dos_bytes) -> bytes` (modifies DOS stub between `0x40` and `e_lfanew`; keeps `MZ` and `0x3C` intact)
3. `grasp_vm_ver_modify(binary_bytes, version_tuple) -> bytes` (updates image/linker/OS version fields)
4. `grasp_tm_time_modify(binary_bytes, timestamp_int) -> bytes` (updates `TimeDateStamp`)
5. `grasp_oa_overlay_app(binary_bytes, overlay_bytes) -> bytes` (appends trailing bytes)
6. `grasp_as_add_section(binary_bytes, section_name, section_bytes) -> bytes` (adds a section via LIEF)
7. `grasp_sr_sect_rename(binary_bytes, old_name, new_name) -> bytes` (renames section header $\le 8$ ASCII bytes)
8. `grasp_rc_rm_cert(binary_bytes) -> bytes` (zeroes security data directory entry)
9. `grasp_rd_rm_debug(binary_bytes) -> bytes` (zeroes debug data directory entry)
10. `grasp_bc_brk_chksum(binary_bytes) -> bytes` (sets optional header `CheckSum = 0`)

### 2. `actions/overlay_pruner.py`
`SlidingWindowOverlayPruner(target_detector, max_queries=30, min_window=64)` with `prune(pe_bytes, original_len) -> Tuple[bytes, bytes, int]`.

### 3. `agent/warmup_agent.py`
`GumbelSoftmaxWarmUp(surrogate_model, tau=1.0, lr=0.05, num_steps=50)` with `optimize_bytes(...)` and `optimize_features(...)`.

### 4. `agent/mab_agent.py` & `agent/perturbation_library.py`
`PerturbationLibrary(capacity=150)` and `ThompsonSamplingMAB(library, actions)`.

### 5. `env/target_detector.py` & `models/targets/malconv_target.py`
- `MalConvTarget` loading `models/checkpoints/malconv.pth` (up to 2,000,000 bytes, threshold `0.5`, binary output `0` or `1`).
- `TargetDetector` with SHA-256 query cache, $Q \le 250$ total budget, $Q_C \le 30$ pruning budget, and trajectory logging.
- `SurrogateDetector` wrapping byte and feature differentiable PyTorch surrogates.

### 6. `scripts/run_grasp.py` & `scripts/eval_batch.py`
- Supports `--input_dir` and `--group` (single group or all subdirectories under test root).
- Runs Stage A $\rightarrow$ Stage B $\rightarrow$ Stage C.
- Saves output candidates to `outputs/aes/{group}/{sample_name}`, logs to `outputs/logs/`, and summary metrics (ASR, $Q_{\text{used}}$, size-change ratio $P$) to `outputs/metrics/`.

---

## Verification & Testing Protocol

1. **`tests/test_actions.py`:** Validates PE parsing (`lief`, `pefile`), zero size increase for slack append, `MZ`/`e_lfanew` preservation, and field updates.
2. **`tests/test_gumbel_warmup.py`:** Checks non-zero, non-NaN gradients on `theta` and surrogate score reduction over 50 steps.
3. **`tests/test_mab_library.py`:** Tests Beta sampling, unverified seed eviction first at capacity $M=150$, and lowest utility $s_c$ eviction thereafter.
4. **`tests/test_pruning.py`:** Tests coarse-to-fine deletion on a 50KB trailing block within $\le 30$ queries.
5. **`tests/test_functionality.py`:** Checks behavioral consistency across pipeline stages and individual actions.
6. **`tests/test_end_to_end_malconv.py`:** Runs end-to-end smoke test and verifies output artifact in `outputs/aes/{group}/{sample_name}`.
7. **`scripts/eval_batch.py`:** Runs batch evaluation and writes overall and per-group metrics JSON reports.
