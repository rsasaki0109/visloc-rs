import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import report_smallcity_gpu as report
import score_smallcity_reference as score

TIME = ("\tElapsed (wall clock) time (h:mm:ss or m:ss): {}\n"
        "\tMaximum resident set size (kbytes): 2097152\n")


class ReportSmallcityGpu(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, name, exit_code, wall, log="", stages=(), model=None):
        run = os.path.join(self.tmp.name, name)
        files = {"exit": f"{exit_code}\n", "time.txt": TIME.format(wall), "log.txt": log,
                 "out.txt": "".join(json.dumps(s) + "\n" for s in stages)}
        if model:
            files[model] = "x"
        for path, text in files.items():
            path = os.path.join(run, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        return report.read_run(run)

    def test_wall_seconds(self):
        self.assertEqual(report.wall_seconds(TIME.format("1:30:02")), 5402)
        self.assertEqual(report.wall_seconds(TIME.format("19:59.43")), 1199.43)

    def test_colmap_time_is_the_mapper_call(self):
        run = self.make("global-caspar.1", 0, "50:00", stages=[
            {"stage": "global_mapping", "seconds": 600.0}], model="colmap/glomap_txt/images.txt")
        self.assertEqual((run["seconds"], run["fallback"]), (600.0, False))
        self.assertIn("| 10.0 min | 2.0 GiB | 7 | 0.10 m / 0.20 m |",
                      report.row(run, lambda _: (7, 0.1, 0.2)))

    def test_cpu_fallback_is_marked(self):
        for log in ("compiled without cuDSS support. Falling back to CPU-based sparse solvers.",
                    "GPU bundle adjustment failed (x), retrying with CPU."):
            run = self.make("global-ceres.1", 124, "1:00:00", log=log)
            self.assertIn("UNFAIR", report.row(run, None))
            self.assertIn("stopped after 60.0 min", report.row(run, None))

    def test_visloc_time_is_the_whole_process(self):
        run = self.make("visloc.1", 0, "20:00.00", model="model/model/0/images.txt")
        self.assertEqual(run["seconds"], 1200)

    def test_reference_names(self):
        ref = {"pass1_0001.jpg": 0, "pass1_0000.jpg": 0}
        self.assertEqual(report.reference_names(["pass1_0001.jpg"], ref),
                         {"pass1_0001.jpg": "pass1_0001.jpg"})
        self.assertEqual(report.reference_names(["frame_00001.png"], ref),
                         {"frame_00001.png": "pass1_0001.jpg"})

    def test_centres_skips_observation_lines(self):
        path = os.path.join(self.tmp.name, "images.txt")
        with open(path, "w") as f:
            f.write("# header\n1 1 0 0 0 1 2 3 1 a.jpg\n" + "1.5 2.5 -1 " * 4 + "\n")
        centre = score.centres(path)
        self.assertEqual(list(centre), ["a.jpg"])
        self.assertEqual(list(centre["a.jpg"]), [-1, -2, -3])


if __name__ == "__main__":
    unittest.main()
