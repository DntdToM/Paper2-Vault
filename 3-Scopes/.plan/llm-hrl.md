# Implementation Plan: LLM-HRL Classifier Robustness Evaluation Pipeline

## Goal Description

The objective is to faithfully rebuild the **LLM-HRL** (*LLM-Guided Hierarchical Reinforcement Learning*, IEEE ICASSP 2026, pp. 14062–14066) framework for **black-box Windows PE classifier robustness benchmarking** in:
`Paper2-Vault/baselines/PE/LLM-HRL`

LLM-HRL addresses three bottlenecks in black-box decision-boundary evaluation—inefficient exploration in high-dimensional transformation spaces, reward sparsity, and the *semantic-binary gap* between high-level structural reasoning and byte-level PE format constraints—via a three-component hierarchical architecture:
1. **PE Feature Extractor (`PEFeatureExtractor`):** Parses input PE binaries into structured JSON summaries (`Global_features`, `Header_info`, `Sections`, `Import_summary`, `Export_summary`).
2. **LLM Strategy Generator (`Gemini Pro`):** Uses in-context few-shot prompting over the PE JSON summary to generate a ranked list of parameterized candidate strategies $\mathcal{A}_{\text{LLM}}$ in strict JSON schema (Listing 1), constraining the combinatorial search space via a domain-aware prior.
3. **Feudal HRL Core:**
   - **Manager (PPO Policy $\pi_M$):** Selects discrete macro-strategies $a_t \in \mathcal{A}_{\text{LLM}}$ via Proximal Policy Optimization (PPO, `[17]`).
   - **Worker (SAC Policy $\pi_W$):** Optimizes continuous transformation parameters $u_t$ via Soft Actor-Critic (SAC, `[18]`) with experience replay under multi-objective reward $R(s_t, a_t) = \alpha E(s_t, a_t) - \beta C(s_t, a_t) - \gamma V(s_t, a_t)$.
4. **Problem-Space PE Modifier & Two-Stage Verification:** Executes format-preserving edits via `lief` / `pefile` across the 19 structural operators listed in Fig. 1, enforces an automated `lief` static structural check *before* querying the black-box `MalConv` target classifier, and verifies behavioral invariance on a sample subset in a controlled sandbox.

The repository follows the modular **VERITAS / GRASP** conventions established under `Paper2-Vault/baselines/PE/`.

---

## Core Contribution & Paper Classification

- **Paper Reference:** X. Liu, A. Yu, H. Du, Q. Huang, J. Tang, Y. Xie, *"LLM-Guided Hierarchical Reinforcement Learning for Black-Box Adversarial Attacks Against Malware Detectors"*, IEEE ICASSP 2026, pp. 14062–14066 (`ADV-PE-01`).
- **Official Code Status:** None published (`[UNSPECIFIED]` — rebuilt strictly from the ICASSP PDF, cited foundations `[5, 6, 9, 10, 17, 18, 19, 20, 21]`, and verified workspace CSV audits).
- **Algorithm Box Status:** **No formal Algorithm box** exists in the 5-page paper. Execution flow is grounded in **Fig. 1** (p. 14063), **Listing 1** (p. 14064), **Sec. 2.1–2.2** (pp. 14063–14064), and **Sec. 3.1–3.3 / Table 1 / Fig. 2** (pp. 14064–14065).
- **Paper Type Classification:** Hybrid Decision-Making Paradigm (`Gemini Pro` High-Level Planner + Feudal `PPO` Manager + `SAC` Worker).

---

## Single-Model Selection & Citation Traceability Decisions

> [!IMPORTANT]
> ### 1. Classifier Oracle (`MalConv`) & Single LLM Strategist (`Gemini Pro`)
> 1. **Target Classifier (`MalConv` Direct Score Oracle):**
>    `LLM-HRL` does **not** train an auxiliary surrogate classifier; it queries **MalConv** directly as a black-box probability oracle returning $p \in [0, 1]$ (`Surrogate = Target? = TRUE` in `SURROGATE.csv`). Therefore, **MalConv** (`models/targets/malconv_target.py`) is the single classifier implemented, compatible with existing local `malconv.pth` checkpoints.
> 2. **Single LLM Strategist (`Gemini Pro` Only):**
>    Per Section 3.1 & Table 1 (pp. 14064–14065), **Gemini Pro** achieves the highest overall boundary-flip rate (**100.00% ASR** at `modify ratio=0.5`, avg **17.18** queries, $\alpha = 0.2100$, and **100% ASR** at $Q = 100$ in Fig. 2). Following the single highest-performing model requirement, this rebuild implements **`Gemini Pro`** exclusively via `GeminiProStrategist` (with a lightweight offline JSON fixture stub strictly inside `tests/` for deterministic CI testing without API keys — no alternative runtime LLM backends or extra configs).

> [!WARNING]
> ### 2. Notation Collision & Provenance Rules
> 1. **Symbol $\alpha$ Collision:** Sec. 2.2 uses $\alpha$ as the score-reduction weight in $R = \alpha E - \beta C - \gamma V$, while Sec. 3.2 & Table 1 reuse $\alpha$ for Perturbation Cost (average byte modification ratio). Code disambiguates these cleanly as `reward_alpha, reward_beta, reward_gamma` vs. `mod_ratio`.
> 2. **Three-Tier Provenance Tagging:**
>    - `[SPECIFIED]`: Explicitly stated in the `LLM-HRL` PDF.
>    - `[TRACED TO CITED PAPER]`: Not printed numerically in the 5-page `LLM-HRL` PDF, so traced directly from the foundational reference cited by `LLM-HRL` (`[17]` PPO, `[18]` SAC, `[5, 6, 9, 10, 19, 20, 21]` PE transformations / MalConv).
>    - `[DEFAULT CONFIGURATION]`: Unspecified in both `LLM-HRL` and its cited papers; explicit safe engineering default documented and isolated in `configs/default.yaml`.

---

## Ambiguity Audit & Citation-Traced Specifications

### A. Architecture & Representation

| Component | Status | Evidence in Paper / Cited Source | Choice Used in Rebuild |
| :--- | :--- | :--- | :--- |
| **Pipeline Control Flow** | `SPECIFIED` | Fig. 1 (p. 14063): `Static Check Fail` loops back directly to `HRL Manager` before `Target Model` | Failed `lief` check skips `MalConv` query (0 queries spent), returns $-\gamma_R V$ penalty to Manager/Worker |
| **PE JSON Summary Schema** | `SPECIFIED` | Fig. 1 (p. 14063): `Global_features`, `Header_info`, `Sections`, `Import_summary`, `Export_summary` | Exact 5-key JSON dict extracted via `pefile` / `lief` |
| **LLM Strategist & Schema** | `SPECIFIED` | Sec. 3.1 (`Gemini Pro`), Fig. 1 prompt headers, Listing 1 JSON (`is_recommended`, `description`, `suggested_params`, `action_type`) | `Gemini Pro` API client + Fig. 1 prompt headers + strict Listing 1 JSON validator |
| **HRL State Vector $s_t$** | `DEFAULT CONFIGURATION` | Paper describes structured JSON features + scalar feedback conceptually; exact $d_{\text{state}}$ not stated | Normalized `float32` vector of dim **`64`** (PE JSON stats + $p_t, p_0, \Delta p$ + `mod_ratio` + validity/step history) |
| **Manager PPO Architecture** | `TRACED TO CITED PAPER [17]` | Sec. 2.2(i) cites PPO `[17]` (Schulman et al., 2017): Sec. 6.1 / Table 3 MLP uses `2` hidden layers of `64` units (`tanh`) | Masked Categorical MLP **`64 -> 64 -> 64 -> 19`** (`tanh` per `[17]` Sec. 6.1) + Critic `64 -> 64 -> 64 -> 1`; logits masked to $a \in \mathcal{A}_{\text{LLM}}$ |
| **Worker SAC Architecture** | `TRACED TO CITED PAPER [18]` | Sec. 2.2(ii) cites SAC `[18]` (Haarnoja et al., 2018, Appendix D Table 1): `2` hidden layers of `256` units, `ReLU` nonlinearity | Action-conditioned (`concat(s_t, one_hot(a_t))` dim `83`): Actor **`83 -> 256 -> 256 -> (4, 4)`** (`ReLU`, `tanh`-squashed Gaussian); Twin Critics $Q_1, Q_2$: **`87 -> 256 -> 256 -> 1`** (`ReLU`) |
| **Worker Action Space $d_u$** | `DEFAULT CONFIGURATION` | Paper shows Listing 1 (`size: [16, 64]`, `pattern`) and `.text` slack insertion (§2.2(ii)) without fixing tensor dim | Unified **`4`-dim** continuous vector $u_t \in [-1, 1]^4$ rescaled linearly to per-action parameter bounds |
| **Target Detector (`MalConv`)** | `TRACED TO CITED PAPER [20]` | Sec. 3.1 selects `MalConv`; `[20]` (`secml-malware`) & `SURROGATE.csv` specify Raff et al. (2018) 2MB raw-byte CNN | `max_len = 2_000_000`, `vocab = 257` (`256` pad), `emb_dim = 8`, GLU `Conv1d(8, 128, k=500, s=500)`, Global Max-Pool, `FC 128 -> 128 -> 1` Sigmoid $p \in [0, 1]$ |

### B. Hyperparameter Specification Table (Paper + Traced Citations + Explicit Defaults)

| Parameter | Value | Provenance / Status | Exact Source |
| :--- | :--- | :--- | :--- |
| `llm.model` | `"gemini-pro"` | `SPECIFIED` | `LLM-HRL` §3.1, Table 1 (100.00% ASR) |
| `llm.max_strategies_k` | `8` | `[DEFAULT CONFIGURATION]` | Ranked top-$K$ subset from 19 Fig. 1 actions |
| `llm.temperature` | `0.2` | `[DEFAULT CONFIGURATION]` | Low-variance structured JSON output |
| `env.max_mod_ratio` | `0.5` | `SPECIFIED` | `LLM-HRL` Table 1 (`modify ratio=0.5`, p. 14065) |
| `env.query_budget` | `100` (eval sweep `30, 100`) | `SPECIFIED` | `LLM-HRL` §3.3 & Fig. 2 (p. 14065) |
| `env.malconv_max_len` | `2_000_000` | `TRACED TO CITED PAPER [20]` | Standard MalConv raw-byte input cap in `[20]` / `SURROGATE.csv` |
| `env.malconv_threshold` | `0.5` | `[DEFAULT CONFIGURATION]` | Standard binary probability cutoff |
| `reward.alpha_evasion` | `10.0` | `[DEFAULT CONFIGURATION]` | Weight $\alpha$ in $R = \alpha E - \beta C - \gamma V$ (§2.2(ii)) |
| `reward.beta_cost` | `2.0` | `[DEFAULT CONFIGURATION]` | Weight $\beta$ in $R = \alpha E - \beta C - \gamma V$ (§2.2(ii)) |
| `reward.gamma_invalid` | `5.0` | `[DEFAULT CONFIGURATION]` | Weight $\gamma$ in $R = \alpha E - \beta C - \gamma V$ (§2.2(ii)) |
| `ppo.lr` | `3e-4` | `TRACED TO CITED PAPER [17]` | Schulman et al. (2017) Table 3 (MLP Adam step size) |
| `ppo.clip_eps` | `0.2` | `TRACED TO CITED PAPER [17]` | Schulman et al. (2017) Sec. 6.2 robust clip $\epsilon$ |
| `ppo.gamma_rl` / `gae_lambda` | `0.99` / `0.95` | `TRACED TO CITED PAPER [17]` | Schulman et al. (2017) Table 3 |
| `ppo.num_epochs` / `minibatch_size` | `10` / `64` | `TRACED TO CITED PAPER [17]` | Schulman et al. (2017) Table 3 |
| `ppo.rollout_horizon` | `256` *(note: `[17]` uses `2048`)* | `[DEFAULT CONFIGURATION]` | Adapted for short PE-episode rollouts (configurable to `2048`) |
| `ppo.entropy_coef` / `vf_coef` | `0.01` / `0.5` | `[DEFAULT CONFIGURATION]` | Standard PPO discrete entropy & critic loss balance |
| `sac.lr` | `3e-4` | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 (Adam) |
| `sac.gamma_rl` | `0.99` | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.hidden_dims` | `[256, 256]` (`ReLU`) | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.tau_polyak` | `0.005` | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.target_update_interval` / `grad_steps` | `1` / `1` | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.target_entropy` | `-4.0` ($-\dim(\mathcal{A})$) | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.batch_size` | `256` | `TRACED TO CITED PAPER [18]` | Haarnoja et al. (2018) Appendix D Table 1 |
| `sac.replay_capacity` | `100_000` *(note: `[18]` uses `1_000_000`)* | `[DEFAULT CONFIGURATION]` | Bounded from `[18]`'s $10^6$ for workstation RAM; configurable to `1_000_000` |

---

## 19 PE Actions: Citation Tracing & Parameter Bounds Verification

Cross-checked 1:1 against **Fig. 1** (p. 14063) and [ACTIONS.csv](file:///c:/Users/Hacker.Nasa/Documents/T%C3%A0i%20li%E1%BB%87u%20Khoa%20h%E1%BB%8Dc/Paper2/3-Scopes/PE/ACTIONS.csv) (Rows 2–20). Because the `LLM-HRL` PDF explicitly prints parameters only for `modify_dos_header_padding` (`Listing 1`) and `.text` slack insertion (`§2.2(ii)`), each operator traces its mechanism to citations in `LLM-HRL` (`[5, 6, 9, 10, 19, 20, 21]`) where applicable and enforces verified PE/COFF structural invariants:

| # | Action Name (`Fig. 1`) | Cited Provenance / Status | Exact Parameter Bounds (Worker $u_t \in [-1, 1]^4$ Mapping) | LIEF / PE Format Invariants |
| :- | :--- | :--- | :--- | :--- |
| 1 | `modify_dos_header_padding` | `SPECIFIED` (Listing 1, p. 14064) + `[5, 20, 21]` | `size` $\in [16, 64]$ bytes (`u[0]`), `pattern="random_data"` (`u[2]` PRNG seed); overhead `< 0.05%` | Preserve `MZ` (`0x4D 0x5A`) at `0x00`, `e_lfanew` at `0x3C`, `e_lfanew % 8 == 0` |
| 2 | `insert_slack_data` | `SPECIFIED` (§2.2 `.text` slack) + `[10]` | `section_idx` (`u[1]`), `len` $\in [1, \text{SizeOfRawData} - \text{VirtualSize}]$ (`u[0]`), byte seed (`u[2]`) | Must not exceed section slack (`0%` size growth); skip if zero slack |
| 3 | `modify_timestamp` | `TRACED TO [10]` + `[DEFAULT]` | `TimeDateStamp` `uint32` $\in [631152000, 1767225599]$ (1990–2025 window inside `[0, 2^32-1]`, `u[2]`) | Valid COFF Header `TimeDateStamp`; `0%` file inflation |
| 4 | `add_dummy_import` | `TRACED TO [9]` (`imports_append`) + `[DEFAULT]` | `k` $\in [1, 10]$ entries (`u[0]`) from `{kernel32.dll, user32.dll, advapi32.dll, gdi32.dll}` (`u[1]`); overhead `< 0.5%` | Standard Windows DLLs only; valid IAT entries, no duplicate symbols |
| 5 | `modify_optional_header_field` | `TRACED TO [19]` (`HeaderFields`) + `[DEFAULT]` | Discrete field (`u[1]`): `{MajorLinkerVersion, MinorLinkerVersion}` (`uint8 [0,255]`), `{MajorOperatingSystemVersion, MinorOperatingSystemVersion, MajorSubsystemVersion, MinorSubsystemVersion}` (`uint16 [0,65535]`), `{Win32VersionValue}` (`uint32`); val (`u[2]`) | Strictly keep `AddressOfEntryPoint`, `ImageBase`, `SectionAlignment`, `FileAlignment`, `Subsystem` intact; `0%` overhead |
| 6 | `obfuscate_entry_point` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 7) | Register-preserving prefix stub `size` $\in [16, 128]$ bytes (`u[0]`), jump type (`u[1]`); overhead `< 0.1%` | Preserve all registers/flags; architecture-aware (`x86`/`x64`) jump to original `AddressOfEntryPoint` |
| 7 | `modify_resource_section` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 8) | Resource data block `size` $\in [1024, 65536]$ bytes (`u[0]`), benign pattern (`u[2]`); overhead `<= 5%` | Preserve 3-level resource directory hierarchy (`Type -> ID -> Language`) |
| 8 | `modify_section_virtual_size` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 9) | Target section (`u[1]`), $\Delta_{\text{vsize}} \in [0, \text{SectionAlignment}]$ (`u[0]`); `0%` file overhead | Clamp `VA + VirtualSize` strictly before `next_section.VirtualAddress` |
| 9 | `modify_section_characteristics` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 10) | Target section (`u[1]`), safe `uint32` flag preset (`u[2]`) combining `MEM_READ` / `CNT_INITIALIZED_DATA` | Never remove `IMAGE_SCN_MEM_EXECUTE` from the EntryPoint section; `0%` overhead |
| 10 | `add_section` | `TRACED TO [6, 9, 10, 20]` (`GammaSections`, `AS`) | `size` $\in [512, 65536]$ bytes (`u[0]`), compiler-conventional name (`u[1]`), content seed (`u[2]`) | Name $\le 8$ ASCII bytes; aligned to `SectionAlignment` & `FileAlignment`; respects `mod_ratio <= 0.5` |
| 11 | `rename_section` | `TRACED TO [9, 10]` (`SR`) | Target section (`u[1]`), name from `{.text, .rdata, .data, .pdata, .rsrc, .reloc, .idata}` (`u[2]`) | Name $\le 8$ ASCII bytes (null-padded); `0%` byte overhead |
| 12 | `modify_checksum` | `TRACED TO [10]` (`BC`) | Mode (`u[2]`): recomputed valid 16-bit fold checksum (`CheckSumMappedFile`) vs. custom/`0` `uint32` | Valid `uint32` Optional Header `CheckSum`; `0%` overhead |
| 13 | `overlapping_sections` | `TRACED TO [20]` (`FormatExploit`) | Adjacent section pair (`u[1]`), overlap offset shift $\in [1, 512]$ bytes (`u[0]`) | Validated by `StaticVerifier` (`lief`); malformed outputs rejected prior to oracle query |
| 14 | `reorder_sections` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 15) | Section permutation swap indices (`u[1]`, `u[3]`) over non-critical headers | Preserve exact `VirtualAddress` and `PointerToRawData` of every section; `0%` overhead |
| 15 | `manipulate_header_gap` | `TRACED TO [5, 20]` (`CShift` / header gap) | Fill size $\in [1, \text{Section}[0].\text{PointerToRawData} - \text{HeaderEnd}]$ (`u[0]`), byte seed (`u[2]`) | Never overwrite `Section[0].PointerToRawData`; keep `SizeOfHeaders % FileAlignment == 0` |
| 16 | `modify_import_table` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 17) | Strategy (`u[1]`): append/reorganize descriptors, `k` $\in [1, 20]$ standard API entries (`u[0]`); overhead `< 1.0%` | Preserve 100% of original DLLs/APIs; null-terminate descriptors |
| 17 | `add_tls_callback` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 18) | Register `1` dummy return-only `stdcall` callback stub in `DataDirectory[9]` (`u[0]`); overhead `< 0.1%` | Null-terminate `AddressOfCallBacks` (`0x0`); clean return instruction |
| 18 | `modify_section_raw_size` | `[DEFAULT CONFIGURATION]` (`ACTIONS.csv` row 19) | Target section (`u[1]`), `delta = k * FileAlignment` with $k \in [1, 8]$ (`u[0]`); overhead `<= 2%` | Exact `FileAlignment` multiple; recalculate subsequent `PointerToRawData` |
| 19 | `append_overlay` | `TRACED TO [5, 6, 9, 10, 20]` (`Padding`, `OA`) | `length` $\in [1024, 512000]$ bytes (`1KB–500KB`, `u[0]`) clamped by remaining `mod_ratio <= 0.5`, seed (`u[2]`) | Appended at EOF via `lief`; preserve Authenticode certificate bounds if present |

---

## System Architecture & Tensor Shapes

```mermaid
flowchart TD
    InputPE["Input PE Binary x_0<br/>raw bytes (len L_0)"] --> Extractor["PEFeatureExtractor (lief / pefile)<br/>JSON: Global_features, Header_info, Sections, Import_summary, Export_summary"]
    Extractor --> Prompt["PromptBuilder (Fig. 1 Headers + Few-Shot Listing 1)"]
    Prompt --> LLM["GeminiProStrategist (gemini-pro + SHA-256 Cache)<br/>Ranked A_LLM JSON strategies (top-K <= 8)"]

    LLM --> StateEnc["StateEncoder<br/>s_t: FloatTensor (B, 64)<br/>action_mask: BoolTensor (B, 19)<br/>param_bounds: Dict[int, Bounds]"]

    StateEnc --> Manager["PPO Manager [17]<br/>Actor: 64->64->64->19 (tanh, Masked Categorical)<br/>Critic: 64->64->64->1"]
    Manager -- "a_t: LongTensor (B,)" --> Concat["Conditioning: concat(s_t, one_hot(a_t)) -> (B, 83)"]
    StateEnc --> Concat

    Concat --> Worker["SAC Worker [18]<br/>Actor: 83->256->256->(4, 4) (ReLU, Tanh Gaussian)<br/>Q1,Q2: 87->256->256->1 + ReplayBuffer"]
    Worker -- "u_t: FloatTensor (B, 4) in [-1, 1]" --> ParamMap["Scale u_t to suggested_params / action bounds for a_t"]

    ParamMap --> Modifier["PEModifier (LIEF / pefile)<br/>Applies 1 of 19 format-preserving edits -> x_cand"]
    Modifier --> StaticCheck{"LIEF Static Integrity Check<br/>Valid PE & mod_ratio <= 0.5?"}

    StaticCheck -- "Fail (0 target queries spent)" --> Penalty["Reward R = -gamma_R * 1.0<br/>Return feedback directly to Manager/Worker"]
    Penalty --> StateEnc

    StaticCheck -- "Pass" --> Target["MalConvTarget Black-Box Oracle [20]<br/>tokens: LongTensor (B, 2_000_000) -> score p_t in [0, 1]"]
    Target --> Reward["Reward R = alpha_R*E - beta_R*C - gamma_R*V<br/>Update PPO & SAC"]
    Reward --> DoneCheck{"p_t < 0.5 OR q >= Q_max?"}
    DoneCheck -- "No" --> StateEnc
    DoneCheck -- "Yes (p_t < 0.5)" --> Export["Export Evaluated Candidate x_adv<br/>outputs/aes/{group}/{sample_name}<br/>Optional Sandbox Behavioral Check"]
```

### Tensor Shape Contract

| Module / Tensor | Shape / Dtype | Notes |
| :--- | :--- | :--- |
| `StateEncoder` `s_t` | `(B, 64)` `float32` | Normalized PE JSON stats + detector score $p_t$ + overhead + step history |
| `action_mask` | `(B, 19)` `bool` | `True` for actions present in `Gemini Pro`'s $\mathcal{A}_{\text{LLM}}$ |
| `PPOManager` actor logits / `V(s_t)` | `(B, 19)` / `(B, 1)` `float32` | `masked_fill(~action_mask, -1e9)` before `Categorical` |
| Macro-action `a_t` / `log_prob` | `(B,)` `int64` / `(B,)` `float32` | Index in `0..18` (`19` Fig. 1 operators) |
| `SACWorker` input `concat(s_t, one_hot(a_t))` | `(B, 83)` `float32` | `64 + 19 = 83` |
| `SACWorker` output `u_t` | `(B, 4)` `float32` in `[-1, 1]` | Linearly rescaled per `a_t` parameter bounds |
| `SACWorker` Twin Critics `Q1, Q2` input | `(B, 87)` `float32` | `83 + 4 = 87` $\rightarrow$ `(B, 1)` |
| `MalConvTarget` input `x_tokens` | `(B, 2_000_000)` `int64` | Byte tokens `0..255`, padding index `256` $\rightarrow$ `(B, 1)` score $p_t \in [0, 1]$ |

---

## Proposed Directory Structure & Ordered Build Plan

Target directory: `Paper2-Vault/baselines/PE/LLM-HRL` *(no code files created until user approval)*.

```text
Paper2-Vault/baselines/PE/LLM-HRL/
├── actions/
│   ├── __init__.py
│   ├── action_registry.py         # Canonical 19 Fig. 1 actions & bounds schema
│   └── pe_modifier.py             # LIEF/pefile implementations of all 19 actions
├── agent/
│   ├── __init__.py
│   ├── prompt_builder.py          # Fig. 1 prompt template + Listing 1 few-shot JSON
│   ├── llm_strategist.py          # Gemini Pro client + Listing 1 schema parser + cache
│   ├── ppo_manager.py             # Masked PPO Manager (traced to [17])
│   ├── sac_worker.py              # Conditioned SAC Worker + ReplayBuffer (traced to [18])
│   └── llm_hrl_pipeline.py        # Joint Feudal training & evaluation loop
├── env/
│   ├── __init__.py
│   ├── static_verifier.py         # Automated LIEF static structural integrity gate
│   ├── sandbox_verifier.py        # Optional controlled sandbox API-LCS verifier hook
│   ├── target_detector.py         # Query-budgeted MalConv black-box oracle + SHA-256 cache
│   └── pe_hrl_env.py              # Environment step/reset + R = alpha*E - beta*C - gamma*V
├── features/
│   ├── __init__.py
│   ├── pe_feature_extractor.py    # 5-group PE JSON extractor (Fig. 1)
│   └── state_encoder.py           # JSON + scalar feedback -> FloatTensor (64,)
├── models/
│   ├── __init__.py
│   ├── targets/
│   │   └── malconv_target.py      # 2MB Raw-Byte CNN target classifier [20]
│   └── checkpoints/               # malconv.pth, manager_ppo.pt, worker_sac.pt
├── configs/
│   └── default.yaml               # Single Gemini Pro pipeline configuration
├── outputs/
│   ├── aes/                       # Exported outputs/aes/{group}/{sample_name}
│   ├── logs/
│   └── metrics/
├── scripts/
│   ├── train_hrl.py               # 8:2 train loop updating PPO + SAC
│   ├── eval_llm_hrl.py            # Query-budgeted evaluation (ASR, Avg Q, Ratio alpha, F)
│   └── verify_functionality.py    # Static + sandbox behavioral verification runner
├── utils/
│   ├── __init__.py
│   ├── pe_utils.py
│   ├── logger.py
│   └── metrics.py
├── tests/
│   ├── test_features_and_state.py
│   ├── test_actions_and_static_check.py
│   ├── test_llm_strategist.py
│   ├── test_ppo_manager.py
│   ├── test_sac_worker.py
│   ├── test_env_and_malconv.py
│   └── test_end_to_end_pipeline.py
├── README.md
└── requirements.txt
```

### Ordered Module Build Sequence (One Module at a Time — Rule 6 & Rule 7)

1. **`configs/default.yaml` & `utils/` (`pe_utils.py`, `metrics.py`, `logger.py`):** Single `gemini-pro` config, safe PE I/O, metrics (`ASR`, `Avg Q`, `mod_ratio`, `F`).
2. **`features/` (`pe_feature_extractor.py`, `state_encoder.py`):** Parse PE into exact 5 Fig. 1 JSON sections; encode deterministically to `s_t` `(64,)`.
3. **`actions/` (`action_registry.py`, `pe_modifier.py`) & `env/static_verifier.py`:** Build all 19 Fig. 1 operators with provenance-backed parameter clamping (`mod_ratio <= 0.5`) and `lief` static check.
4. **`models/targets/malconv_target.py` & `env/target_detector.py`:** Build 2MB `MalConvTarget` score oracle ($p \in [0, 1]$) + SHA-256 query cache & budget cap.
5. **`agent/prompt_builder.py` & `agent/llm_strategist.py`:** Implement `Gemini Pro` strategy generator, Fig. 1 prompt headers, `Listing 1` JSON validation, and SHA-256 disk cache.
6. **`agent/ppo_manager.py`:** Build masked discrete PPO Manager (`64 -> 64 -> 64 -> 19`, `[17]`), GAE, and clipped surrogate update.
7. **`agent/sac_worker.py`:** Build action-conditioned continuous SAC Worker (`83 -> 256 -> 256 -> 4`, `[18]`), Twin Q (`87 -> 256 -> 256 -> 1`), automatic entropy tuning, and replay buffer.
8. **`env/pe_hrl_env.py`, `env/sandbox_verifier.py`, `agent/llm_hrl_pipeline.py` & `scripts/`:** Wire the complete Fig. 1 loop, 8:2 training script, batch evaluator, and test fixtures.

---

## Verification Plan (Unit Tests & Tensor Shape Checks per Module)

Each module is verified via `pytest` immediately upon completion before moving to the next module:

| Step | Test File | Unit Tests & Tensor Shape Assertions |
| :--- | :--- | :--- |
| 1–2 | `tests/test_features_and_state.py` | Verify 5 JSON keys on synthetic PE fixture; assert `StateEncoder` outputs finite `float32` tensor `(64,)` and `(B, 64)`. |
| 3 | `tests/test_actions_and_static_check.py` | Unit-test all 19 operators individually; verify `lief` validity, `MZ`/`e_lfanew` preservation, and `mod_ratio <= 0.5` enforcement. |
| 4 | `tests/test_env_and_malconv.py` | Assert `MalConvTarget`: `(2, 2_000_000)` `int64` $\rightarrow$ `(2, 1)` `float32` in `[0, 1]`; verify `StaticVerifier` failure increments `0` queries on `TargetDetector`. |
| 5 | `tests/test_llm_strategist.py` | Validate Fig. 1 prompt sections; test `Gemini Pro` JSON parsing using an offline mock response fixture (Listing 1 + malformed edge cases); assert `action_mask` shape `(19,)` bool. |
| 6 | `tests/test_ppo_manager.py` | Assert `act(s_t, mask)` chooses only `mask == True` actions (`a_t: (B,)`, `log_prob: (B,)`, `value: (B, 1)`); verify finite PPO-Clip loss & non-zero grads. |
| 7 | `tests/test_sac_worker.py` | Assert `select_action(s_t, a_t)` outputs `(B, 4)` in `[-1, 1]`; Twin Q accepts `(B, 87) -> (B, 1)`; verify ReplayBuffer sampling + finite SAC losses & Polyak update. |
| 8 | `tests/test_end_to_end_pipeline.py` | Run full multi-step episode on synthetic PE fixture using mocked `Gemini Pro` fixture & mock `MalConvTarget` under `Q=30, max_mod_ratio=0.5`; verify `outputs/aes/` export and metrics report. |
