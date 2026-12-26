import contextlib
import io
import math
from pathlib import Path
import struct
import tempfile
import unittest

from tools import compare_logits


class CompareLogitsTest(unittest.TestCase):
    def test_top_five_prefers_lower_ids_on_ties(self):
        self.assertEqual(compare_logits.top_five([3, 5, 5, 4, 4, 4, 4]), [1, 2, 3, 4, 5])

    def test_metrics_with_large_logit_offsets(self):
        reference = [1000, 1000, -1000, -1000, -1000, -1000]
        candidate = [0, 2000, -1000, -1000, -1000, -1000]
        row = compare_logits.summarize("case", reference, candidate, False)
        fields = dict(field.split("=") for field in row.split()[1:])
        self.assertEqual(fields["top1"], "0/1")
        self.assertEqual(fields["top5_overlap"], "5/5")
        self.assertEqual(float(fields["max_abs"]), 1000)
        self.assertAlmostEqual(float(fields["rms"]), math.sqrt(2_000_000 / 6), places=5)
        self.assertAlmostEqual(float(fields["kl"]), 1000 - math.log(2), places=5)

    def test_rejects_missing_and_invalid_logits(self):
        raw = bytes(compare_logits.LOGITS.size)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "q4-150.f32"
            with self.assertRaisesRegex(ValueError, "missing q4-150.f32"):
                compare_logits.read_logits(directory, "q4-150")

            for invalid in (b"", b"bad", raw[:-4], raw + b"x"):
                with self.subTest(size=len(invalid)):
                    path.write_bytes(invalid)
                    with self.assertRaisesRegex(ValueError, "expected exactly 800232 bytes"):
                        compare_logits.read_logits(directory, "q4-150")

            for invalid in (math.nan, math.inf, -math.inf):
                with self.subTest(logit=invalid):
                    path.write_bytes(raw[:-4] + struct.pack("<f", invalid))
                    with self.assertRaisesRegex(ValueError, "nonfinite logit at token 200057"):
                        compare_logits.read_logits(directory, "q4-150")

    def test_cli_fallback_and_exact_signed_zero(self):
        raw = bytes(compare_logits.LOGITS.size)
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference"
            candidate = Path(directory) / "candidate"
            reference.mkdir()
            candidate.mkdir()
            for mode in ("fp16", "q8", "q4"):
                for length in (150, 1100):
                    (reference / f"{mode}-{length}.f32").write_bytes(raw)
                    (candidate / f"{mode}-{length}-256.f32").write_bytes(raw)

            paths = [str(reference), str(candidate)]
            with contextlib.redirect_stdout(io.StringIO()) as report:
                self.assertEqual(compare_logits.main(["--exact", *paths]), 0)
            self.assertEqual(report.getvalue().count("bytes=equal"), 6)

            path = candidate / "q4-150-256.f32"
            path.write_bytes(struct.pack("<f", -0.0) + raw[4:])
            with contextlib.redirect_stdout(io.StringIO()) as report:
                self.assertEqual(compare_logits.main(["--exact", *paths]), 1)
            self.assertIn("q4-150 bytes=differ max_abs=0 rms=0 top1=0/0 top5_overlap=5/5 kl=0", report.getvalue())

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare_logits.main(paths), 0)
            path.unlink()
            with contextlib.redirect_stderr(io.StringIO()) as diagnostic:
                self.assertEqual(compare_logits.main(paths), 2)
            self.assertIn("missing q4-150.f32", diagnostic.getvalue())
