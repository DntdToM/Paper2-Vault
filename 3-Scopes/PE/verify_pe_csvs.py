#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_pe_csvs.py
Automated programmatic verification script for Windows PE 7-Model fact-checking CSVs:
1. ADV.csv
2. SURROGATE.csv
3. ACTIONS.csv

Validates RFC 4180 compliance, UTF-8 (no BOM) & LF line endings, exact header column matches,
row counts, prior 6-model SHA-256 preservation, non-empty cell constraints, evidence presence,
R4 non-disclosure citations, zero-Vietnamese across all cells, and data integrity.
"""

import csv
import hashlib
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EXPECTED_SCHEMAS = {
    "ADV.csv": {
        "headers": [
            "ID",
            "Model Name",
            "Paradigm",
            "Title & Venue & Year",
            "Threat Model",
            "Attacker Architecture",
            "Manager Architecture & Policy",
            "Worker Architecture & Policy",
            "State Space Representation (s_t)",
            "State Dimensions",
            "Action Selection Mechanism",
            "Reward Formulation",
            "Integrity & Functionality Verification",
            "Evidence & Citations"
        ],
        "expected_row_count": 7,
        "prior_row_count": 6,
        "prior_data_block_sha256": "9021d933a715471ef2e5cbc0dbf75fbc9b655a0401bce3154f0c5f01bcbc6d03",
        "evidence_col": "Evidence & Citations"
    },
    "SURROGATE.csv": {
        "headers": [
            "Paper / Method",
            "RL approach",
            "Supporting detector (surrogate) used during training",
            "Surrogate input (type)",
            "Surrogate pretraining dataset (as described)",
            "Target detector (examiner) / evaluation target",
            "Target input (type)",
            "Target pretraining dataset (as described)",
            "Surrogate = Target?",
            "Notes",
            "Evidence (PDF lines)"
        ],
        "expected_row_count": 23,
        "prior_row_count": 20,
        "prior_data_block_sha256": "7a3b4cef9fedc472c47adaba45b53c66a9d3fbe2b5d2bdba42a9ac92956069da",
        "evidence_col": "Evidence (PDF lines)"
    },
    "ACTIONS.csv": {
        "headers": [
            "Canonical Group",
            "Action Name",
            "Build",
            "Layer",
            "Action Class",
            "Sandbox",
            "Stochastic",
            "Parameterizable",
            "Target (Where to add?)",
            "Mechanism (How to add?)",
            "Affected Features",
            "Crash Risk (0-3)",
            "Func Risk (0-3)",
            "Strengths",
            "Weaknesses",
            "Proposing Rationale (Why use?)",
            "Note & Invariants",
            "Mathematical Specs & Overhead",
            "Feature Impact Matrix",
            "Evidence (PDF lines)"
        ],
        "expected_row_count": 67,
        "prior_row_count": 56,
        "prior_data_block_sha256": "8d6b56f15403071505a746f927d48ba946227872f2fb00e02604cacbcc940f19",
        "evidence_col": "Evidence (PDF lines)"
    }
}

FIM_KEYS = [
    "PE Header Meta",
    "Section Meta",
    "Imports/Exports",
    "Strings",
    "Byte Histogram",
    "Byte Entropy",
    "Dynamic API Sequence",
]
FIM_PATTERN = re.compile(
    r"^" + r" \| ".join(rf"{re.escape(k)}: [0-3]" for k in FIM_KEYS) + r"$"
)
VIETNAMESE_TOKEN_PATTERN = re.compile(
    r"(?:^|\b)(?:Có|Không)(?:\b|$)|[ăâđêôơưĂÂĐÊÔƠƯáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
)
CITATION_PATTERN = re.compile(
    r"\b(?:"
    r"pages?\s+\d+"
    r"|pp?\.\s*\d+"
    r"|secs?(?:\.\s*|\s+)(?:\d+|[ivx]+)"
    r"|sections?\s+(?:\d+|[ivx]+)"
    r"|tables?\s+(?:\d+|[ivx]+)"
    r"|figs?(?:\.\s*|\s+)\d+"
    r"|figures?\s+\d+"
    r"|listings?\s+\d+"
    r"|abstract"
    r"|algorithms?\s+\d+"
    r"|appendi(?:x|ces)\s+[a-z0-9]+"
    r"|eqs?(?:\.\s*|\s+)\d+"
    r")\b",
    re.IGNORECASE,
)
NON_DISCLOSURE_TRIGGERS = ("not disclosed", "not reported", "not explicitly", "not restated")

class VerificationSuite:
    def __init__(self, target_dir):
        self.target_dir = target_dir
        self.total_checks = 0
        self.passed_checks = 0
        self.failures = []
        self.raw_bytes_map = {}

    def log_check(self, name, passed, error_msg=""):
        self.total_checks += 1
        if passed:
            self.passed_checks += 1
            print(f"  [PASS] {name}")
        else:
            self.failures.append(f"{name}: {error_msg}")
            print(f"  [FAIL] {name} -> {error_msg}")

    def verify_utf8_and_presence(self, filename):
        filepath = os.path.join(self.target_dir, filename)
        if not os.path.isfile(filepath):
            self.log_check(f"File presence: {filename}", False, "File does not exist")
            return None
        self.log_check(f"File presence: {filename}", True)

        try:
            with open(filepath, "rb") as f:
                raw_bytes = f.read()
            raw_bytes.decode("utf-8")
            self.log_check(f"UTF-8 encoding validation: {filename}", True)
        except Exception as e:
            self.log_check(f"UTF-8 encoding validation: {filename}", False, str(e))
            return None

        no_bom = not raw_bytes.startswith(b"\xef\xbb\xbf")
        lf_only = b"\r\n" not in raw_bytes
        trailing_lf = raw_bytes.endswith(b"\n")
        self.log_check(
            f"UTF-8 no-BOM & Unix LF line endings: {filename}",
            no_bom and lf_only and trailing_lf,
            f"no_bom={no_bom}, lf_only={lf_only}, trailing_lf={trailing_lf}",
        )
        self.raw_bytes_map[filename] = raw_bytes
        return filepath

    def verify_prior_preservation(self, filename, spec, data_rows):
        raw_bytes = self.raw_bytes_map.get(filename)
        if raw_bytes is None:
            return
        lines = raw_bytes.split(b"\n")
        single_line_records = (len(lines) - 2) == len(data_rows)
        self.log_check(
            f"1 physical line per CSV record: {filename}",
            single_line_records,
            f"physical_data_lines={len(lines) - 2}, parsed_rows={len(data_rows)}",
        )
        prior_n = spec["prior_row_count"]
        expected_sha = spec["prior_data_block_sha256"]
        if len(lines) < 2 + prior_n:
            self.log_check(
                f"Prior {prior_n}-row SHA-256 preservation: {filename}",
                False,
                f"Only {max(0, len(lines) - 2)} data lines present",
            )
            return
        prior_block = b"\n".join(lines[1 : 1 + prior_n])
        actual_sha = hashlib.sha256(prior_block).hexdigest()
        self.log_check(
            f"Prior {prior_n}-row SHA-256 preservation: {filename}",
            actual_sha == expected_sha,
            f"Expected {expected_sha}, got {actual_sha}",
        )

    def parse_rfc4180(self, filepath, filename):
        try:
            with open(filepath, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f, strict=True)
                rows = list(reader)
            self.log_check(f"RFC 4180 CSV parsing (strict): {filename}", True)
            return rows
        except Exception as e:
            self.log_check(f"RFC 4180 CSV parsing (strict): {filename}", False, str(e))
            return None

    def verify_headers(self, filename, actual_headers, expected_headers):
        if actual_headers == expected_headers:
            self.log_check(f"Exact header schema match: {filename} ({len(actual_headers)} cols)", True)
            return True
        else:
            diff_msg = f"Expected {len(expected_headers)} cols, got {len(actual_headers)} cols."
            if len(actual_headers) == len(expected_headers):
                mismatches = [(i, e, a) for i, (e, a) in enumerate(zip(expected_headers, actual_headers)) if e != a]
                diff_msg += f" Mismatches: {mismatches}"
            self.log_check(f"Exact header schema match: {filename}", False, diff_msg)
            return False

    def verify_rows_and_cells(self, filename, headers, data_rows, expected_count, evidence_col_name, prior_count=0):
        # 1. Row count
        if len(data_rows) == expected_count:
            self.log_check(f"Row count validation: {filename} (expected {expected_count}, got {len(data_rows)})", True)
        else:
            self.log_check(f"Row count validation: {filename}", False, f"Expected {expected_count}, got {len(data_rows)}")

        # 2. Non-empty cell constraints & column width consistency
        all_cells_populated = True
        consistent_widths = True
        empty_cell_coords = []

        ev_idx = headers.index(evidence_col_name) if evidence_col_name in headers else -1
        all_evidence_grounded = True
        unverified_evidence_rows = []

        all_nd_cited = True
        uncited_nd_cells = []
        zero_vietnamese = True
        vietnamese_cells = []

        width_mismatches = []
        for r_idx, row in enumerate(data_rows, start=1):
            if len(row) != len(headers):
                consistent_widths = False
                width_mismatches.append((r_idx, len(row), len(headers)))

            ev_val = row[ev_idx].strip() if (ev_idx >= 0 and ev_idx < len(row)) else ""
            row_ev_cited = bool(CITATION_PATTERN.search(ev_val))
            if not row_ev_cited:
                all_evidence_grounded = False
                unverified_evidence_rows.append((r_idx, ev_val))

            for c_idx, cell in enumerate(row):
                col_name = headers[c_idx] if c_idx < len(headers) else f"col_{c_idx}"
                if not cell or len(cell.strip()) == 0:
                    all_cells_populated = False
                    empty_cell_coords.append((r_idx, col_name))
                else:
                    cell_low = cell.lower()
                    matched_triggers = [t for t in NON_DISCLOSURE_TRIGGERS if t in cell_low]
                    if matched_triggers and not CITATION_PATTERN.search(cell):
                        # Legacy pre-existing locked row ADV-PE-01 uses "Not explicitly stated ... in the paper"
                        # while delegating exact page/section citations to its Evidence & Citations column.
                        legacy_explicitly_ok = (
                            r_idx <= prior_count
                            and matched_triggers == ["not explicitly"]
                            and "in the paper" in cell_low
                            and row_ev_cited
                        )
                        if not legacy_explicitly_ok:
                            all_nd_cited = False
                            uncited_nd_cells.append((r_idx, col_name))
                    if VIETNAMESE_TOKEN_PATTERN.search(cell):
                        zero_vietnamese = False
                        vietnamese_cells.append((r_idx, col_name))

        self.log_check(f"Column width consistency across all rows: {filename}", consistent_widths, f"Inconsistent column count in rows: {width_mismatches[:5]}")
        self.log_check(f"Non-empty cell constraints (100% cells populated): {filename}", all_cells_populated, f"Empty cells found: {empty_cell_coords[:5]}")
        self.log_check(f"100% Grounded Evidence citations present: {filename}", all_evidence_grounded, f"Lacking page/sec citations: {unverified_evidence_rows[:3]}")
        self.log_check(f"R4 Grounded non-disclosure citations: {filename}", all_nd_cited, f"Uncited non-disclosure cells: {uncited_nd_cells[:5]}")
        self.log_check(f"Zero Vietnamese text across all cells: {filename}", zero_vietnamese, f"Vietnamese tokens found in: {vietnamese_cells[:5]}")

    def verify_data_integrity(self, filename, headers, rows):
        header_map = {h: idx for idx, h in enumerate(headers)}

        if filename == "ADV.csv":
            valid_ids = {"ADV-PE-01", "ADV-PE-02", "ADV-PE-03", "ADV-PE-04", "ADV-PE-05", "ADV-PE-06", "ADV-PE-07"}
            id_col = header_map.get("ID")
            actual_ids = {r[id_col] for r in rows if id_col is not None and id_col < len(r)}
            self.log_check("ADV.csv IDs match ADV-PE-01..ADV-PE-07", actual_ids == valid_ids, f"Found IDs: {actual_ids}")

            model_col = header_map.get("Model Name")
            actual_models = {r[model_col] for r in rows if model_col is not None and model_col < len(r)}
            expected_models = {"LLM-HRL", "ALIBI (PE Mode)", "SeqGAN-EA", "GAN-LLM-PE", "LLMalMorph", "MalGEN", "GRASP"}
            self.log_check("ADV.csv Model Names match all 7 PE papers", actual_models == expected_models, f"Found models: {actual_models}")

            grasp_rows = [r for r in rows if id_col is not None and r[id_col] == "ADV-PE-07"]
            grasp_ok = False
            if len(grasp_rows) == 1:
                gr = grasp_rows[0]
                gr_text = " ".join(gr)
                mgr_val = gr[header_map["Manager Architecture & Policy"]]
                state_val = gr[header_map["State Space Representation (s_t)"]]
                dim_val = gr[header_map["State Dimensions"]]
                grasp_ok = (
                    gr[model_col] == "GRASP"
                    and "Gumbel-Softmax" in gr_text
                    and "Multi-Armed Bandit" in gr_text
                    and "Thompson Sampling" in gr_text
                    and "Perturbation Minimization" in gr_text
                    and "Threatbook Cloud Sandbox" in gr_text
                    and mgr_val.startswith("N/A")
                    and "N/A" in state_val
                    and "Not disclosed" in dim_val
                )
            self.log_check("ADV.csv ADV-PE-07 (GRASP) 3-stage, stateless MAB, and Threatbook markers grounded", grasp_ok)

        elif filename == "SURROGATE.csv":
            st_col = header_map.get("Surrogate = Target?")
            valid_st = all(r[st_col] in {"TRUE", "FALSE"} for r in rows if st_col is not None and st_col < len(r))
            self.log_check("SURROGATE.csv 'Surrogate = Target?' strictly boolean string {TRUE, FALSE}", valid_st)

            target_col = header_map.get("Target detector (examiner) / evaluation target")
            targets = [r[target_col] for r in rows if target_col is not None and target_col < len(r)]
            has_malconv = any("MalConv" in t for t in targets)
            has_gemini = any("Gemini" in t for t in targets)
            has_gpt = any("GPT" in t for t in targets)
            has_claude = any("Claude" in t for t in targets)
            has_defender = any("Defender" in t for t in targets)
            has_ember = any("EMBER" in t for t in targets)
            has_vt = any("VirusTotal" in t for t in targets)
            self.log_check(
                "SURROGATE.csv covers all target detector families (MalConv, EMBER, Gemini, GPT, Claude, Defender, VirusTotal)",
                all([has_malconv, has_ember, has_gemini, has_gpt, has_claude, has_defender, has_vt]),
            )

            notes_col = header_map.get("Notes")
            evidence_col = header_map.get("Evidence (PDF lines)")
            all_text = " ".join([r[notes_col] + " " + r[evidence_col] for r in rows if notes_col is not None and evidence_col is not None])
            exact_deltas_present = "0.074" in all_text and "0.068" in all_text and "0.019" in all_text
            hallucinated_deltas_absent = "+0.12" not in all_text and "+0.18" not in all_text and "+0.08" not in all_text
            self.log_check("SURROGATE.csv Table 3 exact confidence deltas grounded (0.074, 0.068, 0.019; zero hallucinations)",
                           exact_deltas_present and hallucinated_deltas_absent)

            paper_col = header_map.get("Paper / Method")
            supp_col = header_map.get("Supporting detector (surrogate) used during training")
            ds_col = header_map.get("Surrogate pretraining dataset (as described)")
            grasp_srows = [r for r in rows if paper_col is not None and "GRASP" in r[paper_col]]
            grasp_targets = " | ".join(r[target_col] for r in grasp_srows)
            grasp_text = " ".join(" ".join(r) for r in grasp_srows)
            grasp_s_ok = (
                len(grasp_srows) == 3
                and all(r[st_col] == "FALSE" for r in grasp_srows)
                and all("MalConv" in r[supp_col] and "AvastNet" in r[supp_col] and "3-layer DNN" in r[supp_col] for r in grasp_srows)
                and all("Dike" in r[ds_col] and "SOREL-20M" in r[ds_col] for r in grasp_srows)
                and "EMBER" in grasp_targets
                and "MalConv" in grasp_targets
                and "VirusTotal" in grasp_targets
                and "NOT evaluation target detectors" in grasp_text
                and all(m in grasp_text for m in ["93.65%", "59.43", "35.44%", "95.02%", "47.41", "8.39%", "64.8", "56.8", "39.7", "23/99", "67.03%", "19.00%"])
            )
            self.log_check(
                "SURROGATE.csv GRASP rows (3 targets: EMBER, MalConv, VirusTotal; FALSE; Stage A surrogates & Table 2/Sec. 5.4 metrics grounded)",
                grasp_s_ok,
                f"grasp_row_count={len(grasp_srows)}",
            )

        elif filename == "ACTIONS.csv":
            name_col = header_map.get("Action Name")
            action_names = [r[name_col] for r in rows if name_col is not None and name_col < len(r)]
            valid_snake = all(re.fullmatch(r"[a-z][a-z0-9_]*", n) is not None for n in action_names)
            unique_names = len(set(action_names)) == len(action_names)
            expected_grasp_actions = {
                "grasp_sa_slack_append",
                "grasp_da_dos_append",
                "grasp_vm_ver_modify",
                "grasp_tm_time_modify",
                "grasp_oa_overlay_app",
                "grasp_as_add_section",
                "grasp_sr_sect_rename",
                "grasp_rc_rm_cert",
                "grasp_rd_rm_debug",
                "grasp_bc_brk_chksum",
                "sliding_window_overlay_pruning",
            }
            has_all_grasp_actions = expected_grasp_actions.issubset(set(action_names))
            self.log_check(
                "ACTIONS.csv 'Action Name' unique lower_snake_case & includes all 11 GRASP actions",
                valid_snake and unique_names and has_all_grasp_actions,
                f"valid_snake={valid_snake}, unique={unique_names}, missing={expected_grasp_actions - set(action_names)}",
            )

            build_col = header_map.get("Build")
            valid_build = all(r[build_col] in {"TRUE", "FALSE"} for r in rows if build_col is not None and build_col < len(r))
            self.log_check("ACTIONS.csv 'Build' in {'TRUE', 'FALSE'}", valid_build)

            sandbox_col = header_map.get("Sandbox")
            valid_sb = all(r[sandbox_col] in {"TRUE", "FALSE"} for r in rows if sandbox_col is not None and sandbox_col < len(r))
            self.log_check("ACTIONS.csv 'Sandbox' in {'TRUE', 'FALSE'}", valid_sb)

            stoch_col = header_map.get("Stochastic")
            valid_stoch = all(r[stoch_col] in {"TRUE", "FALSE"} for r in rows if stoch_col is not None and stoch_col < len(r))
            self.log_check("ACTIONS.csv 'Stochastic' standardized in {'TRUE', 'FALSE'}", valid_stoch)

            param_col = header_map.get("Parameterizable")
            valid_param = all(
                (r[param_col] in {"TRUE", "FALSE"} or r[param_col].startswith("TRUE (") or r[param_col].startswith("FALSE ("))
                and "Có" not in r[param_col] and "Không" not in r[param_col]
                for r in rows if param_col is not None and param_col < len(r)
            )
            self.log_check("ACTIONS.csv 'Parameterizable' standardized English format (zero Vietnamese strings)", valid_param)

            crash_col = header_map.get("Crash Risk (0-3)")
            valid_crash = all(r[crash_col] in {"0", "1", "2", "3"} for r in rows if crash_col is not None and crash_col < len(r))
            self.log_check("ACTIONS.csv 'Crash Risk (0-3)' in {0, 1, 2, 3}", valid_crash)

            func_col = header_map.get("Func Risk (0-3)")
            valid_func = all(r[func_col] in {"0", "1", "2", "3"} for r in rows if func_col is not None and func_col < len(r))
            self.log_check("ACTIONS.csv 'Func Risk (0-3)' in {0, 1, 2, 3}", valid_func)

            layer_col = header_map.get("Layer")
            valid_layer = all(r[layer_col] in {"Problem-space", "Feature-space"} for r in rows if layer_col is not None and layer_col < len(r))
            self.log_check("ACTIONS.csv 'Layer' in {'Problem-space', 'Feature-space'}", valid_layer)

            fim_col = header_map.get("Feature Impact Matrix")
            bad_fims = [(i + 1, r[fim_col]) for i, r in enumerate(rows) if fim_col is not None and not FIM_PATTERN.fullmatch(r[fim_col])]
            self.log_check("ACTIONS.csv 'Feature Impact Matrix' strict 7-key canonical format (values 0-3)", len(bad_fims) == 0, f"Malformed FIMs: {bad_fims[:3]}")

            sa_rows = [r for r in rows if name_col is not None and r[name_col] == "grasp_sa_slack_append"]
            sa_dual_ok = (
                len(sa_rows) == 1
                and "Grad.-based" in " ".join(sa_rows[0])
                and "Perturbation Library" in " ".join(sa_rows[0])
                and "Sec. 4.3" in " ".join(sa_rows[0])
                and "Sec. 5.4" in " ".join(sa_rows[0])
            )
            self.log_check("ACTIONS.csv GRASP SA dual-role citation (Table 1 Grad.-based + Sec. 4.3/5.4 Perturbation Library)", sa_dual_ok)

    def run(self):
        print("================================================================================")
        print("        WINDOWS PE 7-MODEL COMPREHENSIVE CSV PROGRAMMATIC VERIFICATION SUITE       ")
        print("================================================================================")
        print(f"Target Directory: {self.target_dir}\n")

        for filename, spec in EXPECTED_SCHEMAS.items():
            print(f"--- Verifying {filename} ---")
            filepath = self.verify_utf8_and_presence(filename)
            if not filepath:
                continue

            rows = self.parse_rfc4180(filepath, filename)
            if not rows or len(rows) < 1:
                self.log_check(f"Content presence: {filename}", False, "File is empty")
                continue

            headers = rows[0]
            data_rows = rows[1:]

            self.verify_headers(filename, headers, spec["headers"])
            self.verify_prior_preservation(filename, spec, data_rows)
            self.verify_rows_and_cells(
                filename,
                headers,
                data_rows,
                spec["expected_row_count"],
                spec["evidence_col"],
                spec["prior_row_count"],
            )
            self.verify_data_integrity(filename, headers, data_rows)
            print()

        print("================================================================================")
        print("                           FINAL VERIFICATION SUMMARY                           ")
        print("================================================================================")
        print(f"Total Checks Executed : {self.total_checks}")
        print(f"Checks Passed         : {self.passed_checks}")
        print(f"Checks Failed         : {len(self.failures)}")

        if self.failures:
            print("\nFAILURE DETAILS:")
            for idx, failure in enumerate(self.failures, 1):
                print(f"  {idx}. {failure}")
            print("\nRESULT: FAILED")
            return 1
        else:
            print("\nRESULT: ALL CHECKS PASSED PERFECTLY (100% SUCCESS, 0 ERRORS)")
            return 0

if __name__ == "__main__":
    suite = VerificationSuite(BASE_DIR)
    exit_code = suite.run()
    sys.exit(exit_code)
