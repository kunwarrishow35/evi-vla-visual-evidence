"""Automated tests for Stage 2A.2 — SynWTS Research Splits v2."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.grouped_splits_v2 import (  # noqa: E402
    UnionFind,
    enumerate_normal_prefix_placements,
    parse_grouping_keys,
    solve_staged_components,
    validate_panel_against_v2,
)


class TestGroupedSplitsV2(unittest.TestCase):
    def test_01_normal_prefix_and_staged_family_parsing(self) -> None:
        n1 = parse_grouping_keys("20231013_101845_normal_192.168.0.14_4_event_0", "normal_trimmed")
        n2 = parse_grouping_keys("20231013_101845_normal_192.168.0.28_2_event_2", "normal_trimmed")
        self.assertEqual(n1["session_prefix"], n2["session_prefix"])
        self.assertNotEqual(n1["session_camera"], n2["session_camera"])

        # Same staged date+code, different index and take -> SAME staged_family
        s1 = parse_grouping_keys("20230929_46_SN38_T1", "staged")
        s2 = parse_grouping_keys("20230929_46_SN38_T2", "staged")
        s3 = parse_grouping_keys("20230929_54_SN38_T1", "staged")
        self.assertEqual(s1["staged_family"], s2["staged_family"])
        self.assertEqual(s1["staged_family"], s3["staged_family"])

        # Never confuse SN3 with SN38 or different dates
        s_sn3 = parse_grouping_keys("20230929_10_SN3_T1", "staged")
        s_diff_date = parse_grouping_keys("20231006_46_SN38_T1", "staged")
        self.assertNotEqual(s1["staged_family"], s_sn3["staged_family"])
        self.assertNotEqual(s1["staged_family"], s_diff_date["staged_family"])

        # Invalid/missing ID rejected (never collapsed into null group)
        bad = parse_grouping_keys("malformed_name", "normal_trimmed")
        self.assertEqual(bad["ok"], "false")

    def test_02_union_find_transitive_closure(self) -> None:
        uf = UnionFind()
        uf.union("a", "b")
        uf.union("b", "c")
        self.assertEqual(uf.find("a"), uf.find("c"))
        self.assertNotEqual(uf.find("a"), uf.find("d"))

    def test_03_normal_prefix_enumeration_real_counts(self) -> None:
        counts = {
            "20231013_101813_normal": 3,
            "20231013_101824_normal": 2,
            "20231013_101845_normal": 12,
            "20231013_104036_normal": 7,
            "20231013_105827_normal": 16,
            "20231013_112853_normal": 13,
            "20231013_114328_normal": 17,
        }
        res = enumerate_normal_prefix_placements(counts)
        self.assertEqual(res["total_placements_enumerated"], 2187)
        self.assertFalse(res["exact_53_10_7_feasible"])
        self.assertGreaterEqual(res["feasible_exact_10_14_46"], 1)
        self.assertEqual(res["max_fit_with_2dev_2cal_3fit_prefixes"], 46)

    def test_04_staged_dp_solver_input_order_invariance(self) -> None:
        comps = [
            ("c1", ["train/20230929_46_SN38_T1", "train/20230929_46_SN38_T2"]),
            ("c2", ["train/a1", "train/a2"]),
            ("c3", ["train/b1"]),
            ("c4", ["train/d1"]),
            ("c5", ["train/e1"]),
            ("c6", ["train/f1"]),
        ]
        targets = {"FIT": 4, "DEVELOPMENT": 2, "CALIBRATION": 2}
        elig = {m: True for _, mems in comps for m in mems}
        views = {m: {"overhead_view", "vehicle_view"} for _, mems in comps for m in mems}
        phases = {m: {"0", "1", "2", "3", "4"} for _, mems in comps for m in mems}
        wcnt = {m: 5 for _, mems in comps for m in mems}
        r1, d1 = solve_staged_components(components=comps, targets=targets, dev_eligible_map=elig, views_by_sc=views, phases_by_sc=phases, ext_win_count_by_sc=wcnt, seed=42)
        r2, d2 = solve_staged_components(components=list(reversed(comps)), targets=targets, dev_eligible_map=elig, views_by_sc=views, phases_by_sc=phases, ext_win_count_by_sc=wcnt, seed=42)
        self.assertEqual(r1, r2)
        self.assertEqual(d1, d2)

    def test_05_stale_v1_panel_rejected_by_v2_validator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            assign = d / "assign.csv"
            assign.write_text("scenario_key,research_split\ntrain/s1,DEVELOPMENT\ntrain/s2,FIT\n", encoding="utf-8")
            sha = hashlib.sha256(assign.read_bytes()).hexdigest()
            panel = d / "panel.csv"
            panel.write_text("opaque_case_id,scenario_key\nc_1,train/s2\n", encoding="utf-8")
            res = validate_panel_against_v2(panel_csv=panel, v2_assignments_csv=assign, expected_v2_sha256=sha)
            self.assertFalse(res["compatible"])
            self.assertEqual(res["outside_v2_development_scenarios"], ["train/s2"])
            with self.assertRaises(ValueError):
                validate_panel_against_v2(panel_csv=panel, v2_assignments_csv=assign, expected_v2_sha256="0" * 64)

    def test_06_aggregate_shared_id_union_not_first_entry(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_v2", REPO_ROOT / "scripts/build_grouped_splits_v2.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sample = [
            {"groups": ["g1", "g2"]},
            {"groups": ["g2", "g3"]},
            {"groups": ["g4"]},
        ]
        self.assertEqual(mod._union_shared_ids(sample), 4)

    def test_07_impossible_quota_keeps_groups_intact(self) -> None:
        comps = [("c1", ["train/a1", "train/a2", "train/a3"]), ("c2", ["train/b1", "train/b2", "train/b3"])]
        targets = {"FIT": 2, "DEVELOPMENT": 2, "CALIBRATION": 2}
        elig = {m: True for _, mems in comps for m in mems}
        views = {m: {"overhead_view"} for _, mems in comps for m in mems}
        phases = {m: {"0"} for _, mems in comps for m in mems}
        wcnt = {m: 2 for _, mems in comps for m in mems}
        assigned, diag = solve_staged_components(
            components=comps, targets=targets, dev_eligible_map=elig,
            views_by_sc=views, phases_by_sc=phases, ext_win_count_by_sc=wcnt, seed=42,
        )
        # Neither size-3 component fits target 2, so solver preserves both intact in FIT
        self.assertEqual(set(assigned.values()), {"FIT"})
        self.assertEqual(diag["counts_achieved"], {"FIT": 6, "DEVELOPMENT": 0, "CALIBRATION": 0})
        self.assertEqual(diag["deviation"], {"FIT": 4, "DEVELOPMENT": -2, "CALIBRATION": -2})

    def test_08_blank_frame_guard_prevents_false_strong_edge(self) -> None:
        import numpy as np
        from PIL import Image
        from evi_vla.data.grouped_splits_v2 import scan_within_train_sequence_matches
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Identical flat gray frames (variance=0) across 4 slots in two scenarios
            blank = Image.fromarray(np.full((252, 448, 3), 128, dtype=np.uint8), mode="RGB")
            fr_rows = []
            c2s = {}
            c2m = {}
            for cid, sc in [("cA", "train/sA"), ("cB", "train/sB")]:
                c2s[cid] = sc
                c2m[cid] = {"view_type": "overhead_view"}
                for sl in range(1, 5):
                    rel = f"{cid}_{sl}.png"
                    blank.save(d / rel)
                    fr_rows.append({
                        "opaque_case_id": cid, "rel_frame_path": rel,
                        "slot_1based": str(sl), "source_frame_index": str(sl * 5),
                        "pts_time_sec": str(float(sl)),
                    })
            rows, edges, summ = scan_within_train_sequence_matches(
                train_frame_rows=fr_rows, case_to_sc=c2s, case_to_meta=c2m, stage1b_dir=d,
            )
            self.assertEqual(len(edges), 0)
            self.assertEqual(summ["strong_cross_scenario_edges"], 0)
            if rows:
                self.assertEqual(rows[0]["classification"], "LOW_VARIANCE_BLANK_OR_FLAT_IGNORED")

    def test_09_textured_near_duplicate_sequence_triggers_union(self) -> None:
        import numpy as np
        from PIL import Image
        from evi_vla.data.grouped_splits_v2 import scan_within_train_sequence_matches
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            yy, xx = np.mgrid[0:252, 0:448]
            fr_rows = []
            c2s = {"cA": "train/sA", "cB": "train/sB"}
            c2m = {"cA": {"view_type": "overhead_view"}, "cB": {"view_type": "overhead_view"}}
            for sl in range(1, 5):
                base = ((xx / 448.0 * 90) + (yy / 252.0 * 60) + rng.integers(0, 10, (252, 448)))
                # Distinct moving bright rectangle per slot so only corresponding slots match (offset 0)
                bx = 40 + (sl - 1) * 95
                by = 40 + ((sl - 1) % 2) * 100
                base[by:by + 80, bx:bx + 80] += 110
                base_u8 = np.clip(base[:, :, None].repeat(3, axis=2), 0, 255).astype(np.uint8)
                Image.fromarray(base_u8, mode="RGB").save(d / f"cA_{sl}.png")
                Image.fromarray(np.clip(base_u8.astype(np.int16) + 2, 0, 255).astype(np.uint8), mode="RGB").save(d / f"cB_{sl}.png")
                for cid in ("cA", "cB"):
                    fr_rows.append({
                        "opaque_case_id": cid, "rel_frame_path": f"{cid}_{sl}.png",
                        "slot_1based": str(sl), "source_frame_index": str(sl * 5),
                        "pts_time_sec": str(float(sl)),
                    })
            rows, edges, summ = scan_within_train_sequence_matches(
                train_frame_rows=fr_rows, case_to_sc=c2s, case_to_meta=c2m, stage1b_dir=d,
            )
            self.assertEqual(len(edges), 1)
            self.assertEqual(summ["strong_cross_scenario_edges"], 1)
            self.assertEqual(rows[0]["classification"], "STRONGLY_SUPPORTED_SEQUENCE_MATCH")

    def test_10_missing_or_empty_ids_never_merge_into_null_group(self) -> None:
        self.assertEqual(parse_grouping_keys("", "normal_trimmed")["ok"], "false")
        self.assertEqual(parse_grouping_keys("", "staged")["ok"], "false")
        self.assertEqual(parse_grouping_keys("20231013_101845", "unknown")["ok"], "false")


if __name__ == "__main__":
    unittest.main()
