import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest

from tools import compare_quality


HEADER = "index\ttarget\tnll\ttop1\ttop2\ttop3\ttop4\ttop5"
IDS_FILE = Path(__file__).with_name("ids_readme.txt")


def line(index, target, nll, top=(1, 2, 3, 4, 5)):
    return "\t".join(map(str, (index, target, nll, *top)))


def fields(report, case):
    row = next(row for row in report.splitlines() if row.startswith(case + " "))
    return dict(field.split("=", 1) for field in row.split()[1:])


class CompareQualityTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.reference = Path(directory.name) / "reference.tsv"
        self.candidate = Path(directory.name) / "candidate.tsv"
        self.ids = Path(directory.name) / "ids.txt"

    def write(self, path, lines, end="\n"):
        path.write_bytes("".join(text + end for text in (HEADER, *lines)).encode())

    def run_main(self, *options):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            status = compare_quality.main([*options, str(self.reference), str(self.candidate)])
        return status, out.getvalue(), err.getvalue()

    def assert_rejected(self, message, *options):
        status, out, err = self.run_main(*options)
        self.assertEqual((status, out), (2, ""))
        self.assertIn(message, err)

    def test_metrics_split_and_largest_changes(self):
        self.write(self.reference, [
            line(1022, 1, 1.0), line(1023, 9, 2.0), line(1024, 2, 0.5), line(1025, 7, 3.0)])
        self.write(self.candidate, [
            line(1022, 1, 0.5, (2, 1, 3, 4, 5)), line(1023, 9, 2.0),
            line(1024, 2, 2.5, (2, 6, 7, 8, 9)), line(1025, 7, 3.5, (1, 2, 3, 4, 7))])
        status, report, _ = self.run_main()
        self.assertEqual(status, 0)
        self.assertTrue(report.startswith("indices=1022..1025 ids=unchecked\n"))

        total = fields(report, "all")
        self.assertEqual(total["nll"], "1.625/2.125")
        self.assertEqual(float(total["nll_delta"]), 0.5)
        ref_ppl, cand_ppl = map(float, total["ppl"].split("/"))
        self.assertAlmostEqual(ref_ppl, math.exp(1.625), places=6)
        self.assertAlmostEqual(cand_ppl, math.exp(2.125), places=6)
        self.assertAlmostEqual(float(total["ppl_change"].rstrip("%")), 100 * (cand_ppl / ref_ppl - 1), places=3)
        self.assertEqual(total["top1_same"], "2/4")
        self.assertEqual(total["top5_overlap"], "15/20")
        self.assertEqual(total["target_top1"], "1/1")
        self.assertEqual(total["target_top5"], "2/3")
        self.assertEqual([total[key] for key in ("wins", "losses", "ties")], ["1", "2", "1"])
        self.assertEqual(total["exact_rows"], "1/4")

        before, after = fields(report, "index<1024"), fields(report, "index>=1024")
        self.assertEqual((before["rows"], before["nll"]), ("2", "1.5/1.25"))
        self.assertEqual((after["rows"], after["nll"]), ("2", "1.75/3"))
        changes = [row.split()[1] for row in report.splitlines() if row.startswith("change ")]
        self.assertEqual(changes, ["index=1024", "index=1022", "index=1025"])

    def test_rejects_invalid_rows(self):
        self.write(self.reference, [line(5, 1, 1.0)])
        cases = [
            (line(5, 1, 1.0) + "\t6", "expected 8 tab-separated fields"),
            (line(5, 1, 1.0).replace("\t", " "), "expected 8 tab-separated fields"),
            ("", "expected 8 tab-separated fields"),
            (line(-5, 1, 1.0), "invalid index"),
            (line(5, 200058, 1.0), "target 200058 is outside"),
            (line(5, "1_0", 1.0), "invalid target"),
            (line(5, 1, 1.0, (1, 2, 3, 4, 200058)), "top5 200058 is outside"),
            (line(5, 1, 1.0, (1, 2, 3, 4, "4.0")), "invalid top5"),
            (line(5, 1, 1.0, (1, 2, 3, 4, 1)), "duplicate token IDs"),
        ]
        cases += [(line(5, 1, nll), "nll must be finite and nonnegative")
                  for nll in ("nan", "inf", "1e999", "-0.1", "", " 1", "1_0")]
        for text, message in cases:
            with self.subTest(text=text):
                self.write(self.candidate, [text])
                self.assert_rejected(f"candidate.tsv:2: {message}")

    def test_rejects_malformed_files(self):
        good = line(5, 1, 1.0)
        self.write(self.reference, [good])
        for raw, message in (
            ("", "truncated"),
            (f"{HEADER}\n{good}", "truncated"),
            (f"{good}\n", "candidate.tsv:1: expected the tab-separated header"),
            (f"\ufeff{HEADER}\n{good}\n", "candidate.tsv:1: expected the tab-separated header"),
            (f"{HEADER}\n", "no rows"),
            (f"{HEADER}\n{good}\n\n", "candidate.tsv:3: expected 8"),
            (f"{HEADER}\n{good}\n{good}\n", "candidate.tsv:3: expected index 6, found 5"),
            (f"{HEADER}\n{good}\n{line(7, 1, 1.0)}\n", "candidate.tsv:3: expected index 6, found 7"),
        ):
            with self.subTest(raw=raw):
                self.candidate.write_bytes(raw.encode())
                self.assert_rejected(message)
        self.candidate.unlink()
        self.assert_rejected("candidate.tsv")

    def test_rejects_unpaired_files(self):
        self.write(self.reference, [line(5, 1, 1.0), line(6, 2, 1.0)])
        self.write(self.candidate, [line(5, 1, 1.0)])
        self.assert_rejected("incomplete comparison: reference covers indices 5..6, candidate 5..5")
        self.write(self.candidate, [line(5, 1, 1.0), line(6, 3, 1.0)])
        self.assert_rejected("targets differ at index 6: 2/3")

    def test_exact_ignores_line_endings_only(self):
        self.write(self.reference, [line(5, 1, "1.0")])
        self.write(self.candidate, [line(5, 1, "1.0")], end="\r\n")
        status, report, _ = self.run_main("--exact")
        self.assertEqual(status, 0)
        self.assertNotIn("change ", report)
        self.write(self.candidate, [line(5, 1, "1.0", (1, 2, 3, 5, 4))])
        status, report, _ = self.run_main("--exact")
        self.assertEqual(status, 1)
        self.assertEqual(fields(report, "all")["exact_rows"], "0/1")
        self.assertEqual(self.run_main()[0], 0)

    def test_public_ids_require_the_full_span(self):
        ids = IDS_FILE.read_text().strip().split(",")
        rows = [line(index, ids[index], 1.0) for index in range(184, len(ids))]
        options = ("--ids", str(IDS_FILE), "--start", "184")
        self.write(self.reference, rows)
        self.write(self.candidate, rows)
        status, report, _ = self.run_main(*options)
        self.assertEqual(status, 0)
        self.assertTrue(report.startswith("indices=184..1183 ids=checked\n"))
        self.assertEqual([fields(report, case)["rows"] for case in ("all", "index<1024", "index>=1024")],
                         ["1000", "840", "160"])

        for short in (rows[:-1], rows[1:]):  # Both files are cut the same way.
            self.write(self.reference, short)
            self.write(self.candidate, short)
            self.assertEqual(self.run_main()[0], 0)
            self.assert_rejected("expected 184..1183", *options)

        rows[3] = line(187, int(ids[187]) + 1, 1.0)
        self.write(self.reference, rows)
        self.write(self.candidate, rows)
        self.assert_rejected(f"index 187, the IDs file has {ids[187]}", *options)

        # A shorter run passes only when its length is stated.
        rows = [line(index, ids[index], 1.0) for index in range(184, 200)]
        self.write(self.reference, rows)
        self.write(self.candidate, rows)
        self.assertEqual(self.run_main(*options, "--limit", "200")[0], 0)
        self.assert_rejected("expected 184..200", *options, "--limit", "201")
        self.assert_rejected("expected 184..198", *options, "--limit", "199")
        self.assert_rejected("--start must be in 0..183", *options, "--limit", "184")
        for limit in ("0", "-1", "1185"):
            self.assert_rejected("--limit must be in 1..1184", *options, "--limit", limit)

    def test_reads_exponential_nll(self):
        value = 1.2345678901234567e-05
        self.write(self.reference, [line(5, 1, f"{value:.16e}"), line(6, 1, "0.0000000000000000e+00")])
        self.assertEqual([row.nll for row in compare_quality.read_rows(self.reference)], [value, 0.0])

    def test_ids_options(self):
        self.write(self.reference, [line(1, 2, 1.0)])
        self.write(self.candidate, [line(1, 2, 1.0)])
        for text in ("1,2\n", "1 2\n", " 1\t\r\n 2 ", "[1, 2]\n"):
            self.ids.write_text(text)
            self.assertEqual(self.run_main("--ids", str(self.ids), "--start", "1")[0], 0)
        for start in ("-1", "2"):
            self.assert_rejected("--start must be in 0..1", "--ids", str(self.ids), "--start", start)
        for text in ("", "1,,2", "1, ,2", "1,2,", "1,200058", "[1 2", "1 \x00 2"):
            self.ids.write_text(text)
            self.assert_rejected("token ID", "--ids", str(self.ids), "--start", "1")
        for options in (("--ids", str(self.ids)), ("--start", "1"), ("--limit", "1")):
            with self.assertRaises(SystemExit) as stop:
                self.run_main(*options)
            self.assertEqual(stop.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
