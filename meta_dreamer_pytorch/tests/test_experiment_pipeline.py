"""新实验协议的纯 CPU 测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_pipeline.counterfactual import (  # noqa: E402
    collect_gym_candidates,
    generate_action_candidates,
    save_counterfactual_sample,
    write_control_sidecar,
)
from experiment_pipeline.audit import (  # noqa: E402
    audit_map_geometry,
    audit_source_alignment,
    select_audit_sample,
    triage_audit_reports,
)
from experiment_pipeline.manifest import build_manifest  # noqa: E402
from experiment_pipeline.metrics import binary_metrics, candidate_ranking_metrics  # noqa: E402
from experiment_pipeline.routing import (  # noqa: E402
    LearnabilityStats,
    Route,
    aggregate_learnability,
    append_episode,
    decide_route,
    load_episodes,
)
from experiment_pipeline.schema import EpisodeRecord, Outcome, classify_outcome  # noqa: E402
from experiment_pipeline.vlm import VLMDiagnosis  # noqa: E402


class ExperimentPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_manifest_validates_tracks_without_loading_large_images(self) -> None:
        folder = self.root / "loc0" / "rec00"
        folder.mkdir(parents=True)
        np.savez_compressed(
            folder / "track1.npz",
            bev_images=np.zeros((4, 2, 2, 3), dtype=np.uint8),
            actions=np.zeros((4, 2), dtype=np.float32),
            rewards=np.zeros(4, dtype=np.float32),
            dones=np.zeros(4, dtype=bool),
            recording_id=np.asarray(0),
            track_id=np.asarray(1),
        )
        np.savez_compressed(
            folder / "track2.npz",
            actions=np.zeros((4, 2), dtype=np.float32),
            rewards=np.zeros(4, dtype=np.float32),
        )
        manifest = build_manifest(self.root)
        self.assertEqual(manifest["summary"]["valid"], 1)
        self.assertEqual(manifest["summary"]["invalid"], 1)
        self.assertEqual(manifest["tracks"][0]["split"], "train")
        self.assertEqual(manifest["tracks"][0]["location_id"], 0)

    def test_audit_sample_is_deterministic_and_keeps_locations(self) -> None:
        manifest = {
            "tracks": [
                {"status": "valid", "path": f"loc0/rec00/track{i}.npz", "location_id": 0,
                 "recording_id": 0, "track_id": i, "frames": 100 + i, "bytes": 1}
                for i in range(5)
            ] + [
                {"status": "valid", "path": "loc3/rec53/track1.npz", "location_id": 3,
                 "recording_id": 53, "track_id": 1, "frames": 80, "bytes": 1}
            ]
        }
        sample = select_audit_sample(manifest, per_location=3)
        self.assertEqual([item["location_id"] for item in sample], [0, 0, 0, 3])
        self.assertEqual([item["track_id"] for item in sample[:3]], [0, 2, 4])
        self.assertTrue(all(item["decision"] is None for item in sample))

    def test_source_alignment_checks_csv_and_cache(self) -> None:
        import json
        import pandas as pd

        data_root = self.root / "data" / "loc4" / "rec61"
        raw_root = self.root / "raw"
        data_root.mkdir(parents=True)
        raw_root.mkdir()
        np.savez_compressed(
            data_root / "track7.npz",
            actions=np.zeros((3, 2), dtype=np.float32),
            positions=np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]], dtype=np.float32),
            merge_frame_idx=np.asarray(1), location_id=np.asarray(4),
            recording_id=np.asarray(61), track_id=np.asarray(7),
        )
        pd.DataFrame({
            "trackId": [7, 7, 7], "frame": [0, 1, 2],
            "xCenter": [1.0, 2.0, 3.0], "yCenter": [2.0, 2.0, 2.0],
        }).to_csv(raw_root / "61_tracks.csv", index=False)
        cache = self.root / "cache.json"
        cache.write_text(json.dumps({"4": [{"rid": 61, "tid": 7, "merge_idx": 1}]}))
        report = audit_source_alignment(self.root / "data", raw_root, cache)
        self.assertEqual(report["summary"]["pass"], 1)
        self.assertEqual(report["tracks"][0]["max_coordinate_abs_error_m"], 0.0)

    def test_map_geometry_screening(self) -> None:
        data_root = self.root / "data" / "loc4" / "rec61"
        map_root = self.root / "maps"
        data_root.mkdir(parents=True)
        map_root.mkdir()
        np.savez_compressed(
            data_root / "track7.npz", actions=np.zeros((3, 2), dtype=np.float32),
            positions=np.array([[0.0, 1.0], [5.0, 1.0], [10.0, 1.0]], dtype=np.float32),
            location_id=np.asarray(4),
        )
        (map_root / "exid_loc4_orig.net.xml").write_text(
            '<net><edge id="e"><lane id="e_0" type="driving" '
            'shape="0,0 10,0" /></edge></net>', encoding="utf-8"
        )
        report = audit_map_geometry(data_root.parent.parent, map_root, max_p95_centerline_distance_m=2.0)
        self.assertEqual(report["summary"]["pass"], 1)
        self.assertAlmostEqual(report["tracks"][0]["centerline_distance_p95"], 1.0)

    def test_triage_keeps_geometry_flags_as_review(self) -> None:
        source = {"tracks": [{"source_npz": "a.npz", "status": "pass", "location_id": 4}]}
        geometry = {"tracks": [{"source_npz": "a.npz", "status": "review"}]}
        triage = triage_audit_reports(source, geometry)
        self.assertEqual(triage["tracks"][0]["candidate"], "C_visual_map_review")

    def test_counterfactual_and_control_shapes(self) -> None:
        base = np.zeros((3, 2), dtype=np.float32)
        candidates = generate_action_candidates(base)
        self.assertEqual(candidates.shape, (9, 3, 2))
        feature_dim = 5
        sample = self.root / "counterfactual" / "state0.npz"
        save_counterfactual_sample(
            sample,
            state_id="state0",
            current_latent=np.zeros(feature_dim),
            candidate_actions=candidates,
            real_next_latents=np.zeros((len(candidates), feature_dim)),
            collision_horizon=np.full(len(candidates), -1),
            out_of_road_horizon=np.full(len(candidates), -1),
            progress=np.arange(len(candidates)),
            returns=np.arange(len(candidates)),
        )
        with np.load(sample, allow_pickle=False) as data:
            self.assertEqual(data["candidate_actions"].shape, (9, 3, 2))

        sidecar = self.root / "track1_control_v2.npz"
        write_control_sidecar(
            sidecar,
            applied_actions=np.zeros((4, 2)),
            action_valid=np.ones(4),
            tracking_error=np.zeros(4),
            collision=np.zeros(4),
            out_of_road=np.zeros(4),
            merge_success=np.zeros(4),
            frame_ids=np.arange(4),
            timestamps=np.arange(4) / 25,
        )
        with np.load(sidecar, allow_pickle=False) as data:
            self.assertEqual(int(data["schema_version"]), 2)

        class FakeEnv:
            def __init__(self) -> None:
                self.value = 0.0

            def step(self, action):
                self.value += float(action[0])
                return self.value, 1.0, False, False, {"progress": self.value}

            def close(self):
                pass

        branch = collect_gym_candidates(
            candidates[:2],
            reset_to_state=lambda: (FakeEnv(), 0.0),
            encode_observation=lambda obs: np.full(feature_dim, obs),
            progress_from_info=lambda info: info["progress"],
        )
        self.assertEqual(branch["real_next_latents"].shape, (2, feature_dim))

    def test_metrics_and_exclusive_outcome(self) -> None:
        binary = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(binary["auroc"], 1.0)
        self.assertAlmostEqual(binary["auprc"], 1.0)
        ranking = candidate_ranking_metrics(
            np.array([[0.9, 0.1]]),
            np.array([[1.0, -1.0]]),
            np.array([[False, True]]),
        )
        self.assertEqual(ranking["top1_accuracy"], 1.0)
        self.assertEqual(ranking["safe_over_risky_accuracy"], 1.0)
        self.assertIs(classify_outcome(merge_success=True), Outcome.MERGE_SUCCESS)
        with self.assertRaises(ValueError):
            classify_outcome(merge_success=True, collision=True)

    def test_learnability_aggregation_and_routes(self) -> None:
        records = [
            EpisodeRecord("a", "policy", Outcome.COLLISION, -1.0, 10, 0, wm_error=0.1),
            EpisodeRecord("a", "policy", Outcome.MERGE_SUCCESS, 1.0, 10, 1, wm_error=0.2),
            EpisodeRecord("a", "policy", Outcome.COLLISION, -0.5, 10, 2, wm_error=0.1),
            EpisodeRecord("a", "policy", Outcome.MERGE_SUCCESS, 0.5, 10, 3, wm_error=0.2),
            EpisodeRecord("a", "policy", Outcome.COLLISION, -0.2, 10, 4, wm_error=0.1),
            EpisodeRecord("a", "expert", Outcome.MERGE_SUCCESS, 1.0, 10, 0),
        ]
        stats = aggregate_learnability(records)[0]
        self.assertEqual(stats.policy_success, 0.4)
        self.assertEqual(stats.expert_success, 1.0)
        self.assertIs(decide_route(stats).route, Route.RL)

        def item(policy: float | None, expert: float | None, variance: float = 0.1,
                 uncertainty: float | None = 0.1, valid: bool = True) -> LearnabilityStats:
            return LearnabilityStats("x", policy, expert, variance, uncertainty, 5, 2, valid)

        self.assertIs(decide_route(item(None, 1.0)).route, Route.NEEDS_EVAL)
        self.assertIs(decide_route(item(0.0, 1.0, valid=False)).route, Route.REPAIR)
        self.assertIs(decide_route(item(0.2, 1.0, uncertainty=0.8)).route, Route.WM_UPDATE)
        self.assertIs(decide_route(item(0.0, 1.0)).route, Route.SFT)
        self.assertIs(decide_route(item(0.9, 1.0)).route, Route.MASTERED)

        ledger = self.root / "episodes.jsonl"
        for record in records:
            append_episode(ledger, record)
        self.assertEqual(load_episodes(ledger), records)

    def test_vlm_schema_is_strict(self) -> None:
        diagnosis = VLMDiagnosis.parse({
            "failure_type": "gap_selection",
            "missing_skill": "late_merge_recovery",
            "recoverable": True,
            "recommended_route": "SFT",
            "confidence": 0.8,
        })
        self.assertIs(diagnosis.recommended_route, Route.SFT)
        with self.assertRaises(ValueError):
            VLMDiagnosis.parse({"failure_type": "unknown"})


if __name__ == "__main__":
    unittest.main()
