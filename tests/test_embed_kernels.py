import contextlib
import io
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools import build

CXX = os.environ.get("CXX", "g++")
# Every byte value, escapes followed by digits, text that could end the C++ raw
# string or an assembly string, and lengths around the 1024-byte line limit.
NATIVE = bytes(range(256)) * 4 + b"\x00\x017\xff8" + bytes(range(255, -1, -1))
PTX = b'.version 8.8 // %0 ??/ \\"\n)N2_EMBED");#;*/\t\r\n' + b"x" * 2000
VISION = b"\x7fELF" + b"\x00" * 1020
HOST = r"""
#include "embedded_kernels.h"
#include <cstdint>
#include <cstdio>
static_assert(g_n2_vision_ptx == nullptr && g_n2_vision_ptx_len == 0);
int main(int, char** argv) {
    const unsigned char* data[] = {g_n2_native, g_n2_ptx, g_n2_vision_native};
    const size_t sizes[] = {g_n2_native_len, g_n2_ptx_len, g_n2_vision_native_len};
    for (int i = 0; i < 3; i++) {
        if (reinterpret_cast<uintptr_t>(data[i]) % 32) return 2;
        FILE* f = fopen(argv[i + 1], "wb");
        if (!f || fwrite(data[i], 1, sizes[i], f) != sizes[i] || fclose(f)) return 3;
    }
}
"""


class EmbedKernelsTest(unittest.TestCase):
    def emit(self, directory, fast):
        with contextlib.redirect_stdout(io.StringIO()):
            build.emit_embedded_header(directory / "embedded_kernels.h", directory / "embedded_kernels.cpp",
                                       {"n2": (NATIVE, PTX), "n2_vision": (VISION, None)}, "// test\n", fast_embed=fast)

    @unittest.skipUnless(sys.platform == "linux" and platform.machine() == "x86_64" and shutil.which(CXX),
                         "needs a Linux x86-64 C++ compiler")
    def test_linked_payloads_match(self):
        for fast in (False, True):
            with self.subTest(fast=fast), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                self.emit(directory, fast)
                (directory / "host.cpp").write_text(HOST)
                subprocess.run([CXX, "-c", "-O1", "embedded_kernels.cpp", "-o", "kernels.o"], cwd=directory, check=True)
                subprocess.run([CXX, "-std=c++20", "host.cpp", "kernels.o", "-o", "host"], cwd=directory, check=True)
                subprocess.run([directory / "host", "native", "ptx", "vision"], cwd=directory, check=True)
                for name, expected in (("native", NATIVE), ("ptx", PTX), ("vision", VISION)):
                    self.assertEqual((directory / name).read_bytes(), expected, name)
                if fast:
                    # Copied to another platform, the source must fail clearly.
                    other = subprocess.run([CXX, "-U__ELF__", "-E", "embedded_kernels.cpp"], cwd=directory,
                                           capture_output=True, text=True)
                    self.assertNotEqual(other.returncode, 0)
                    self.assertIn("without --fast-embed", other.stderr)

    def test_rejects_other_platforms_before_building(self):
        for system, machine in (("win32", "AMD64"), ("linux", "aarch64")):
            with self.subTest(system=system), mock.patch.object(sys, "platform", system), \
                    mock.patch.object(platform, "machine", return_value=machine), \
                    mock.patch.object(sys, "argv", ["build.py", "--fast-embed"]), \
                    mock.patch.object(build, "compile_cuda_kernels", side_effect=AssertionError("started building")), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    build.main()
                self.assertIn("requires Linux x86-64", err.getvalue())


if __name__ == "__main__":
    unittest.main()
