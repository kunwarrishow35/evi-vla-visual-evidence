"""Comprehensive automated tests for Stage 2A.3 (v2.1 splits, active loader, safe cleanup)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import (  # noqa: E402
    ActiveDatasetError,
    load_active_dataset,
    validate_active_panel,
)
from evi_vla.data.grouped_splits_v2_1 import (  # noqa: E402
    UnionFind,
    enumerate_normal_prefix_placements,
    parse_grouping_keys,
    solve_staged_components_v2_1,
)
from evi_vla.data.safe_cleanup import (  # noqa: E402
    UnsafeCleanupError,
    diff_inventories,
    reconcile_historical_checksums,
    validate_deletion_candidate,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_active_repo(root: Path, version: str = "v2.1") -> Path:
    """Create a minimal valid synthetic active dataset repo inside a temp dir."""
    (root / "data/synwts/data").mkdir(parents=True, exist_ok=True)
    (root / "outputs/stage1a/run_002").mkdir(parents=True, exist_ok=True)
    (root / "outputs/stage1b/run_001/manifests").mkdir(parents=True, exist_ok=True)
    (root / "outputs/stage2a3_final_splits/run_001/splits").mkdir(parents=True, exist_ok=True)
    (root / "outputs/stage2a3_final_splits/run_001/evidence").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(parents=True, exist_ok=True)

    sc_rows = [
        ("train/s_fit", "s_fit", "train", "FIT", "staged"),
        ("train/s_dev", "s_dev", "train", "DEVELOPMENT", "staged"),
        ("train/s_cal", "s_cal", "train", "CALIBRATION", "normal_trimmed"),
        ("val/s_val", "s_val", "val", "LOCKED_VALIDATION", "staged"),
    ]
    sc_header = "scenario_key,original_scenario_id,official_split,research_split,scene_kind,assignment_version\n"
    master = root / "outputs/stage2a3_final_splits/run_001/splits/scenario_assignments_v2_1.csv"
    master.write_text(
        sc_header + "\n".join(f"{a},{b},{c},{d},{e},{version}" for a, b, c, d, e in sc_rows) + "\n",
        encoding="utf-8",
    )
    for role, fname in [
        ("FIT", "fit.csv"),
        ("DEVELOPMENT", "development.csv"),
        ("CALIBRATION", "calibration.csv"),
        ("LOCKED_VALIDATION", "locked_validation.csv"),
    ]:
        (root / "outputs/stage2a3_final_splits/run_001/splits" / fname).write_text(
            sc_header + "\n".join(f"{a},{b},{c},{d},{e},{version}" for a, b, c, d, e in sc_rows if d == role) + "\n",
            encoding="utf-8",
        )
    win_csv = root / "outputs/stage2a3_final_splits/run_001/splits/window_assignments_v2_1.csv"
    win_csv.write_text(
        "opaque_case_id,window_key,scenario_key,official_split,research_split,assignment_version\n"
        f"c_fit,w1,train/s_fit,train,FIT,{version}\n"
        f"c_dev,w2,train/s_dev,train,DEVELOPMENT,{version}\n"
        f"c_cal,w3,train/s_cal,train,CALIBRATION,{version}\n"
        f"c_val,w4,val/s_val,val,LOCKED_VALIDATION,{version}\n",
        encoding="utf-8",
    )
    for rel in [
        "outputs/stage1b/run_001/manifests/frame_manifest.csv",
        "outputs/stage1b/run_001/manifests/window_manifest.csv",
        "outputs/stage1b/run_001/manifests/quarantine.csv",
        "outputs/stage2a3_final_splits/run_001/splits/asset_assignment_links.csv",
        "outputs/stage2a3_final_splits/run_001/evidence/validation_reporting_masks.csv",
        "configs/annotation_overrides_v1.json",
        "configs/split_policy_v2_1.json",
    ]:
        (root / rel).write_text("ok\n", encoding="utf-8")

    paths = {
        "raw_dataset_root": "data/synwts/data",
        "source_index_dir": "outputs/stage1a/run_002",
        "frame_pack_dir": "outputs/stage1b/run_001",
        "frame_manifest": "outputs/stage1b/run_001/manifests/frame_manifest.csv",
        "window_manifest": "outputs/stage1b/run_001/manifests/window_manifest.csv",
        "quarantine_manifest": "outputs/stage1b/run_001/manifests/quarantine.csv",
        "annotation_overrides": "configs/annotation_overrides_v1.json",
        "grouping_policy": "configs/split_policy_v2_1.json",
        "scenario_assignments": "outputs/stage2a3_final_splits/run_001/splits/scenario_assignments_v2_1.csv",
        "window_assignments": "outputs/stage2a3_final_splits/run_001/splits/window_assignments_v2_1.csv",
        "fit_manifest": "outputs/stage2a3_final_splits/run_001/splits/fit.csv",
        "development_manifest": "outputs/stage2a3_final_splits/run_001/splits/development.csv",
        "calibration_manifest": "outputs/stage2a3_final_splits/run_001/splits/calibration.csv",
        "locked_validation_manifest": "outputs/stage2a3_final_splits/run_001/splits/locked_validation.csv",
        "asset_assignment_links": "outputs/stage2a3_final_splits/run_001/splits/asset_assignment_links.csv",
        "validation_reporting_masks": "outputs/stage2a3_final_splits/run_001/evidence/validation_reporting_masks.csv",
    }
    sha_map = {k: _sha(root / v) for k, v in paths.items() if (root / v).is_file()}
    cfg_path = root / "configs/active_dataset.json"
    cfg_path.write_text(json.dumps({"active_split_version": version, "paths": paths, "sha256": sha_map}, indent=2), encoding="utf-8")
    return cfg_path


class TestStage2A3V21AndSafety(unittest.TestCase):
    def test_01_grouping_transitivity_and_no_null_merge(self) -> None:
        uf = UnionFind()
        uf.union("a", "b")
        uf.union("b", "c")
        self.assertEqual(uf.find("a"), uf.find("c"))
        self.assertEqual(parse_grouping_keys("", "normal_trimmed")["ok"], "false")
        self.assertEqual(parse_grouping_keys("", "staged")["ok"], "false")

    def test_02_normal_session_and_staged_family_parsing(self) -> None:
        n1 = parse_grouping_keys("20231013_105827_normal_192.168.0.11_1_event_0", "normal_trimmed")
        n2 = parse_grouping_keys("20231013_105827_normal_192.168.0.28_4_event_1", "normal_trimmed")
        self.assertEqual(n1["session_prefix"], n2["session_prefix"])
        s1 = parse_grouping_keys("20230929_46_SN38_T1", "staged")
        s2 = parse_grouping_keys("20230929_46_SN38_T2", "staged")
        s3 = parse_grouping_keys("20230929_54_SN38_T1", "staged")
        s_sn3 = parse_grouping_keys("20230929_10_SN3_T1", "staged")
        self.assertEqual(s1["staged_family"], s2["staged_family"])
        self.assertEqual(s1["staged_family"], s3["staged_family"])
        self.assertNotEqual(s1["staged_family"], s_sn3["staged_family"])

    def test_03_normal_prefix_enumeration_preserves_46_10_14(self) -> None:
        counts = {
            "20231013_101813_normal": 3, "20231013_101824_normal": 2, "20231013_101845_normal": 12,
            "20231013_104036_normal": 7, "20231013_105827_normal": 16, "20231013_112853_normal": 13,
            "20231013_114328_normal": 17,
        }
        res = enumerate_normal_prefix_placements(counts)
        self.assertEqual(res["total_placements_enumerated"], 2187)
        self.assertFalse(res["exact_53_10_7_feasible"])
        self.assertEqual(res["max_fit_with_2dev_2cal_3fit_prefixes"], 46)

    def test_04_repeated_family_8_1_1_optimization_and_determinism(self) -> None:
        # Synthetic mirror of 10 repeated (size-2) + 14 singletons => targets FIT=18(8rep+2s), DEV=4(1rep+2s), CAL=4(1rep+2s)
        comps = [(f"r{i}", [f"train/r{i}_a", f"train/r{i}_b"]) for i in range(10)] + [(f"s{i}", [f"train/s{i}"]) for i in range(6)]
        elig = {m: True for _, mems in comps for m in mems}
        views = {m: {"overhead_view", "vehicle_view"} for _, mems in comps for m in mems}
        phases = {m: {"0", "1", "2", "3", "4"} for _, mems in comps for m in mems}
        wcnt = {m: 20 for _, mems in comps for m in mems}
        kwargs = dict(
            targets={"FIT": 18, "DEVELOPMENT": 4, "CALIBRATION": 4},
            repeated_family_targets={"FIT": 8, "DEVELOPMENT": 1, "CALIBRATION": 1},
            dev_eligible_map=elig, views_by_sc=views, phases_by_sc=phases, ext_win_count_by_sc=wcnt, seed=42,
        )
        a1, d1 = solve_staged_components_v2_1(components=comps, **kwargs)
        a2, d2 = solve_staged_components_v2_1(components=list(reversed(comps)), **kwargs)
        self.assertEqual(a1, a2)
        self.assertEqual(d1["repeated_staged_families_achieved"], {"FIT": 8, "DEVELOPMENT": 1, "CALIBRATION": 1})
        self.assertEqual(d1["counts_achieved"], {"FIT": 18, "DEVELOPMENT": 4, "CALIBRATION": 4})

    def test_05_impossible_quota_never_splits_component(self) -> None:
        comps = [("c1", ["train/a1", "train/a2", "train/a3"]), ("c2", ["train/b1", "train/b2", "train/b3"])]
        a, d = solve_staged_components_v2_1(
            components=comps,
            targets={"FIT": 2, "DEVELOPMENT": 2, "CALIBRATION": 2},
            repeated_family_targets={"FIT": 1, "DEVELOPMENT": 1, "CALIBRATION": 0},
            dev_eligible_map={m: True for _, ms in comps for m in ms},
            views_by_sc={m: {"overhead_view"} for _, ms in comps for m in ms},
            phases_by_sc={m: {"0"} for _, ms in comps for m in ms},
            ext_win_count_by_sc={m: 1 for _, ms in comps for m in ms},
        )
        self.assertEqual(d["solver_mode"], "general_dp_fallback_preserves_groups")
        self.assertEqual(set(a.values()), {"FIT"})

    def test_06_active_loader_accepts_v2_1_and_rejects_obsolete_or_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_synthetic_active_repo(root, version="v2.1")
            loaded = load_active_dataset(cfg, repo_root=root)
            self.assertEqual(len(loaded["scenarios"]), 4)

            # Missing manifest rejected
            (root / "outputs/stage2a3_final_splits/run_001/splits/fit.csv").unlink()
            with self.assertRaises(ActiveDatasetError):
                load_active_dataset(cfg, repo_root=root)

            # Restore, then tamper checksum -> rejected
            cfg = _make_synthetic_active_repo(root, version="v2.1")
            with (root / "outputs/stage2a3_final_splits/run_001/splits/fit.csv").open("a", encoding="utf-8") as fh:
                fh.write("\n")
            with self.assertRaises(ActiveDatasetError):
                load_active_dataset(cfg, repo_root=root)

        # Obsolete v2 version rejected (no fallback)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_v2 = _make_synthetic_active_repo(root, version="v2")
            with self.assertRaises(ActiveDatasetError):
                load_active_dataset(cfg_v2, repo_root=root)

    def test_07_stale_and_retired_panel_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_synthetic_active_repo(root, version="v2.1")
            active = load_active_dataset(cfg, repo_root=root)

            # Panel with case outside DEVELOPMENT rejected
            bad_p = root / "custom_panel.csv"
            bad_p.write_text("opaque_case_id,scenario_key\nc_fit,train/s_fit\n", encoding="utf-8")
            with self.assertRaises(ActiveDatasetError):
                validate_active_panel(bad_p, active=active)

            # Panel with obsolete version metadata rejected
            old_v_p = root / "old_v.csv"
            old_v_p.write_text("opaque_case_id,scenario_key,assignment_version\nc_dev,train/s_dev,v2\n", encoding="utf-8")
            with self.assertRaises(ActiveDatasetError):
                validate_active_panel(old_v_p, active=active)

            # Valid v2.1 panel accepted
            good_p = root / "good_p.csv"
            good_p.write_text(
                "opaque_case_id,scenario_key,assignment_version,assignments_sha256\n"
                f"c_dev,train/s_dev,v2.1,{active['config']['sha256']['scenario_assignments']}\n",
                encoding="utf-8",
            )
            res = validate_active_panel(good_p, active=active)
            self.assertTrue(res["compatible"])

    def test_08_safe_cleanup_guards_and_retirement_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data").mkdir()
            prot = root / "data/raw.mp4"
            prot.write_text("raw", encoding="utf-8")
            (root / "outputs/stage2a/run_001/splits").mkdir(parents=True)
            cand = root / "outputs/stage2a/run_001/splits/scenario_assignments.csv"
            cand.write_text("old_split", encoding="utf-8")
            cand_sha = _sha(cand)

            # Protected file blocked even if someone wrongly puts it in allowlist
            with self.assertRaises(UnsafeCleanupError):
                validate_deletion_candidate(repo_root=root, rel_path="data/raw.mp4", expected_sha256=_sha(prot), allowlist={"data/raw.mp4"})

            # Path traversal blocked
            with self.assertRaises(UnsafeCleanupError):
                validate_deletion_candidate(repo_root=root, rel_path="../escape.csv", expected_sha256=cand_sha, allowlist={"../escape.csv"})

            # Valid candidate passes, then unauthorized deletion detected cleanly in diff
            ok_path = validate_deletion_candidate(
                repo_root=root, rel_path="outputs/stage2a/run_001/splits/scenario_assignments.csv",
                expected_sha256=cand_sha, allowlist={"outputs/stage2a/run_001/splits/scenario_assignments.csv"},
            )
            self.assertEqual(ok_path, cand.resolve())

            d = diff_inventories(
                before_hashes={"a": "1", "b": "2", "c": "3"},
                after_hashes={"a": "1", "b": "9"},
                approved_deletions=set(),
                approved_modifications=set(),
            )
            self.assertEqual(d["unauthorized_deletions"], ["c"])
            self.assertEqual(d["unexpected_modifications"], ["b"])

            # Historical checksum reconciliation distinguishes authorized retirement from unexpected missing
            chk = root / "outputs/stage2a/run_001/checksums.sha256"
            chk.write_text(f"{cand_sha}  splits/scenario_assignments.csv\n{'0'*64}  splits/missing_unauth.csv\n", encoding="utf-8")
            cand.unlink()
            rec = reconcile_historical_checksums(
                checksum_manifest=chk, base_dir=root / "outputs/stage2a/run_001",
                repo_root=root, retired_hashes={"outputs/stage2a/run_001/splits/scenario_assignments.csv": cand_sha},
            )
            self.assertEqual(rec["authorized_retired_accounted"], 1)
            self.assertEqual(rec["unexpected_missing"], ["outputs/stage2a/run_001/splits/missing_unauth.csv"])
            self.assertFalse(rec["clean"])


if __name__ == "__main__":
    unittest.main()
