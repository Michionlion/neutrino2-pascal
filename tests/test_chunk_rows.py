"""Build src/test_chunk_rows.cpp for each target with empty kernels and run it. Needs no GPU, weights or SDK."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
CXX = os.environ.get("CXX", "g++")


@unittest.skipUnless(shutil.which(CXX), "needs a C++20 compiler")
class ChunkRowsTest(unittest.TestCase):
    def run_target(self, name, *flags):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            blobs = [f"g_{module}_{kind}" for module in ("n2", "n2_vision") for kind in ("native", "ptx")]
            (build / "embedded_kernels.h").write_text("#pragma once\n#include <cstddef>\n" + "".join(
                f"inline constexpr const unsigned char* {blob} = nullptr;\ninline constexpr size_t {blob}_len = 0;\n" for blob in blobs))
            exe = build / "test_chunk_rows"
            subprocess.run([CXX, "-std=c++20", "-O1", "-pthread", "-Wall", "-Wextra", *flags, f"-I{ROOT / 'src'}", f"-I{build}",
                            str(ROOT / "src/test_chunk_rows.cpp"), "-ldl", "-o", str(exe)], check=True)
            result = subprocess.run([exe], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"({name})", result.stdout)

    def test_pascal(self):
        self.run_target("Pascal")

    def test_blackwell(self):
        self.run_target("Blackwell", "-DN2_BLACKWELL=1")

    def test_polaris(self):
        self.run_target("Polaris", "-DN2_TEST_POLARIS=1")


if __name__ == "__main__":
    unittest.main()
