"""Integration tests for the C++ region-growing to cross-section pipeline."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BUILD = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[:1]

class PipelineLabelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.mesh = cls.root / "part.ply"
        cls.vertices, triangles = [], []
        size = 24
        for face in range(2):
            base = len(cls.vertices)
            for y in range(size):
                for u in range(size):
                    cls.vertices.append(
                        (-.0005 - u * .001, y * .001, 0., 0., 0., 1.) if face == 0 else
                        (0., y * .001, .0005 + u * .001, -1., 0., 0.))
            for y in range(size - 1):
                for u in range(size - 1):
                    a = base + y * size + u
                    triangles.extend([(a, a + 1, a + size),
                                      (a + 1, a + size + 1, a + size)])
        # Real transition triangles connect the two flanks, rather than proximity of duplicate rims.
        for y in range(size - 1):
            a, b = y * size, size * size + y * size
            triangles.extend([(a, b, a + size), (b, b + size, a + size)])
        # A tiny third cluster is dropped by MIN_CLUSTER and must be recovered by propagation.
        cls.vertices.extend([(.001 + i * .0001, .012, .001, 0., -1., 0.) for i in range(3)])
        cls.header = (
            f"ply\nformat ascii 1.0\nelement vertex {len(cls.vertices)}\n"
            "property double x\nproperty double y\nproperty double z\n"
            "property float nx\nproperty float ny\nproperty float nz\nproperty float curvature\n"
            f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
        cls.faces = "".join("3 " + " ".join(map(str, t)) + "\n" for t in triangles)
        cls.write_mesh(cls.mesh, cls.vertices)
        result = cls.run_stage("region_growing_segmentation", cls.mesh, cls.root / "segmented.ply")
        assert result.returncode == 0, result.stdout
        assert "recovered=3" in result.stdout, result.stdout
        cls.labels = cls.root / "segmented.labels"
        cls.tokens = cls.labels.read_text().split()


    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


    @classmethod
    def write_mesh(cls, path, vertices):
        path.write_text(cls.header + "".join(" ".join(map(str, v)) + " 0.001\n"
                                            for v in vertices) + cls.faces)


    @classmethod
    def run_stage(cls, name, *args, overrides=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ("REASSIGN", "SWEEP_", "PROFILE_", "BAND_", "SECTION_", "SR_FIT_"))}
        env.pop("EARLY_EXIT", None)
        env.update(NEIGHBOR_K="16", SMOOTH_DEG="5", CURV_THRESH="0.05", MIN_CLUSTER="30",
                   MAX_CLUSTER="1000000",
                   REASSIGN="1", REASSIGN_CONF="0")
        if name != "region_growing_segmentation":
            # These would destroy the result if any downstream stage still segmented again.
            env.update(MIN_CLUSTER="1000000", SMOOTH_DEG="180", REASSIGN="0")
        env.update(overrides or {})
        return subprocess.run([str(BUILD / name), *map(str, args)], env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)


    def test_sr_pipeline_ends_at_sections(self):
        # Fit the complete SR models, then cut the full mesh using their saved stations.
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root = Path(folder)
            prefix, output = root / "bands", root / "sections"
            saved_labels = self.labels.read_bytes()
            for name, args in (
                ("band_regions", (self.mesh, prefix, self.labels)),
                ("joint_band_fit", (prefix, output, self.mesh, self.labels)),
                ("fold_sections", (output, self.mesh, self.labels)),
            ):
                result = self.run_stage(name, *args, overrides={})
                self.assertEqual(result.returncode, 0, result.stdout)

            summary = json.loads((output / "summary.json").read_text())
            self.assertGreater(summary["tracks"], 0)
            self.assertTrue((output / "models.json").exists())
            self.assertGreaterEqual(summary["workers"], 1)
            self.assertGreaterEqual(summary["eigen_threads"], 1)
            if summary["workers"] > 2:
                self.assertEqual(summary["eigen_threads"], 1)
            with (output / "model_scores.csv").open() as stream:
                self.assertEqual({row["family"] for row in csv.DictReader(stream)},
                                 {"smooth", "sharp", "round"})
            with (output / "sections_status.csv").open() as stream:
                sections = list(csv.DictReader(stream))
            self.assertEqual(len(sections), summary["stations"])
            self.assertGreater(len(sections), 0)
            valid = {(row["band"], row["curve"], row["station"]): row
                     for row in sections if row["valid"] == "1"}
            self.assertGreater(len(valid), 0)
            with (output / "sections_segments.csv").open() as stream:
                segments = list(csv.DictReader(stream))
            self.assertGreater(len(segments), 0)
            for segment in segments:
                plane = valid[(segment["band"], segment["curve"], segment["station"])]
                self.assertGreaterEqual(int(segment["source_triangle"]), 0)
                for suffix in ("0", "1"):
                    distance = sum((float(segment[axis + suffix]) - float(plane[axis])) *
                                   float(plane["t" + axis]) for axis in "xyz")
                    self.assertLess(abs(distance), 1e-8)
            self.assertTrue((output / "sections_lines.ply").is_file())
            self.assertEqual(self.labels.read_bytes(), saved_labels)
            self.assertFalse(any(output.glob("weld*")))
            result = self.run_stage("weld_continuity", output, self.mesh, self.labels)
            self.assertEqual(result.returncode, 0, result.stdout)
            continuity = json.loads((output / "continuity_summary.json").read_text())
            self.assertEqual(continuity["sections"], len(sections))
            self.assertGreater(continuity["welding_points"], 0)
            self.assertGreater(continuity["normal_retained_sections"], 0)
            self.assertEqual(continuity["filter"], "forward_outward_normal_rays")
            self.assertEqual(continuity["normal_intersection_max_distance_m"], 0.10)
            with (output / "section_candidates.csv").open() as stream:
                candidates = list(csv.DictReader(stream))
            retained = {row["feature"] for row in candidates if row["normal_kept"] == "1"}
            self.assertEqual(len(retained), continuity["welding_points"])
            for row in candidates:
                if row["normal_kept"] == "1":
                    self.assertEqual(row["normal_intersection_valid"], "1")
                    self.assertGreater(float(row["left_normal_distance"]), 0)
                    self.assertGreater(float(row["right_normal_distance"]), 0)
                    self.assertLessEqual(float(row["left_normal_distance"]), 0.10)
                    self.assertLessEqual(float(row["right_normal_distance"]), 0.10)
                    self.assertEqual(row["normal_reason"], "forward_normal_intersection")
                    self.assertGreaterEqual(2 * int(row["vote_support"]), int(row["vote_total"]))
                    for axis in "xyz":
                        for side in ("left", "right"):
                            actual = float(row[side + "_origin_" + axis]) + float(row[side + "_normal_distance"]) * float(row[side + "_normal_" + axis])
                            self.assertAlmostEqual(actual, float(row["intersection_" + axis]), places=9)
                else:
                    self.assertTrue(int(row["vote_support"]) == 0 or
                                    2 * int(row["vote_support"]) < int(row["vote_total"]))
            self.assertTrue((output / "section_normal_intersections.csv").is_file())
            self.assertTrue((output / "sections_normal_filtered_lines.ply").is_file())
            observed = {}
            for segment in segments:
                key = (segment["band"], segment["curve"], segment["station"])
                observed.setdefault(key, []).append(tuple(
                    tuple(float(segment[axis + suffix]) for axis in "xyz")
                    for suffix in ("0", "1")))
            with (output / "welds_points.csv").open() as stream:
                weld_points = list(csv.DictReader(stream))
            self.assertTrue(weld_points)
            # Repeated traces of one seam from overlapping bands are written once.
            self.assertLessEqual({point["feature"] for point in weld_points}, retained)
            self.assertEqual(len(weld_points), continuity["path_points"])
            self.assertEqual(len({point["feature"] for point in weld_points}), len(weld_points))
            weld_ids = {int(point["weld"]) for point in weld_points}
            self.assertEqual(weld_ids, set(range(continuity["welds"])))
            for weld in weld_ids:
                sequence = [int(p["sequence"]) for p in weld_points if int(p["weld"]) == weld]
                self.assertEqual(sequence, list(range(len(sequence))))
            dot = lambda a, b: sum(x * y for x, y in zip(a, b))
            for point in weld_points:
                vectors = {prefix: [float(point[prefix + "_" + axis]) for axis in "xyz"]
                           for prefix in ("tangent", "normal", "binormal", "surface_normal")}
                for vector in vectors.values():
                    self.assertAlmostEqual(math.sqrt(dot(vector, vector)), 1.0, places=6)
                self.assertAlmostEqual(dot(vectors["tangent"], vectors["normal"]), 0.0, places=6)
                t, n, b = vectors["tangent"], vectors["normal"], vectors["binormal"]
                cross = [t[1]*n[2]-t[2]*n[1], t[2]*n[0]-t[0]*n[2], t[0]*n[1]-t[1]*n[0]]
                for a, c in zip(cross, b):
                    self.assertAlmostEqual(a, c, places=6)
                self.assertGreater(dot(vectors["normal"], vectors["surface_normal"]), 0)
                key = (point["band"], point["curve"], point["station"])
                xyz = tuple(float(point[axis]) for axis in "xyz")
                # The SR corner is snapped onto the observed section contour of its station.
                def to_segment(p, a, b):
                    d = [y - x for x, y in zip(a, b)]
                    l2 = dot(d, d)
                    u = 0.0 if l2 < 1e-30 else max(0.0, min(1.0, dot([q - x for q, x in zip(p, a)], d) / l2))
                    return sum((q - x - u * e) ** 2 for q, x, e in zip(p, a, d))
                self.assertLess(min(to_segment(xyz, a, b) for a, b in observed[key]), 1e-18)
                self.assertTrue(math.isfinite(float(point["snap_distance"])))
            self.assertTrue((output / "welds_lines.ply").is_file())
            self.assertTrue((output / "welds_arrows.ply").is_file())


    def test_sections_include_other_patch_labels(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root = Path(folder)
            labels = root / "third.labels"
            tokens = self.tokens.copy()
            tokens[3] = "3"
            for i, vertex in enumerate(self.vertices):
                if vertex[2] > .005:
                    tokens[5+i] = "2"
            labels.write_text("\n".join(tokens))
            prefix, output = root / "bands", root / "reference"
            for name, args in (
                ("band_regions", (self.mesh, prefix, labels)),
                ("joint_band_fit", (prefix, output, self.mesh, labels)),
                ("fold_sections", (output, self.mesh, labels)),
            ):
                result = self.run_stage(name, *args)
                self.assertEqual(result.returncode, 0, result.stdout)
            with (output / "bands_status.csv").open() as stream:
                pairs = {row["band"]: {int(row["pair_a"]), int(row["pair_b"])}
                         for row in csv.DictReader(stream)}
            with (output / "sections_segments.csv").open() as stream:
                segments = list(csv.DictReader(stream))
            outside = [row for row in segments if any(int(row[key]) not in pairs[row["band"]]
                       for key in ("label0", "label1", "label2"))]
            self.assertTrue(outside, "The cut must continue onto nearby third-label patches")
            self.assertTrue(all(row["side"] == "o" for row in outside))
            self.assertEqual(json.loads((output / "sections_summary.json").read_text())["restrict_labels"], False)


    def test_mesh_faces_are_required_and_indices_validated(self):
        contents = self.mesh.read_text()
        cases = {
            "no_faces": self.header.replace(
                self.header[self.header.index("element face"):self.header.index("end_header")],
                "element face 0\nproperty list uchar int vertex_indices\n") +
                contents.split("end_header\n", 1)[1].split(self.faces, 1)[0],
            "bad_index": contents[:-len(self.faces)] + f"3 0 1 {len(self.vertices)}\n" +
                         "\n".join(self.faces.splitlines()[1:]) + "\n",
        }
        for case, data in cases.items():
            mesh = self.root / f"{case}.ply"
            mesh.write_text(data)
            for name in ["band_regions", "joint_band_fit", "fold_sections", "weld_continuity"]:
                with self.subTest(stage=name, case=case):
                    result = self.downstream(name, self.labels, mesh=mesh)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("with faces is required" if case == "no_faces" else
                                  "vertex index out of range", result.stdout)


    def test_invalid_labels_fail_without_resegmenting(self):
        variants = {"truncated": self.tokens[:-1], "trailing": self.tokens + ["0"],
                    "header": ["WRONG", *self.tokens[1:]]}
        for key, index, value in [("unassigned", 5, "-1"), ("out_of_range", 5, "2"),
                                  ("count", 2, "1"), ("fingerprint", 4, "0")]:
            variants[key] = self.tokens.copy()
            variants[key][index] = value
        for case, tokens in variants.items():
            path = self.root / f"{case}.labels"
            path.write_text("\n".join(tokens))
        paths = [self.root / f"{case}.labels" for case in variants]
        paths.append(self.root / "missing.labels")
        for name in ["band_regions", "joint_band_fit", "fold_sections", "weld_continuity"]:
            for path in paths:
                with self.subTest(stage=name, case=path.stem):
                    result = self.downstream(name, path)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("Cannot use segmentation labels", result.stdout)
                    self.assertNotIn("Region growing done", result.stdout)


    def test_reordered_or_changed_model_is_rejected(self):
        reordered = self.vertices.copy()
        reordered[1], reordered[2] = reordered[2], reordered[1]
        changed_normal = self.vertices.copy()
        changed_normal[1] = (*changed_normal[1][:3], 0., 1., 0.)
        for case, vertices in [("reordered", reordered), ("normal", changed_normal)]:
            mesh = self.root / f"{case}.ply"
            self.write_mesh(mesh, vertices)
            for name in ["band_regions", "joint_band_fit", "fold_sections", "weld_continuity"]:
                with self.subTest(stage=name, case=case):
                    result = self.downstream(name, self.labels, mesh=mesh)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("do not match", result.stdout)


    def downstream(self, name, labels, mesh=None):
        mesh = mesh or self.mesh
        if name == "band_regions":
            return self.run_stage(name, mesh, self.root / "bands", labels)
        if name == "joint_band_fit":
            return self.run_stage(name, self.root / "bands", self.root / "reference", mesh, labels)
        return self.run_stage(name, self.root / "reference", mesh, labels)

if __name__ == "__main__":
    unittest.main()
