import contextlib
import io
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from tools import build

REPO = Path(__file__).resolve().parent.parent
# Stands in for clang, g++ -c and the linker by copying its input. Compiling the
# kernels pauses after reading the source and halfway through writing the object.
COMPILER = f"""#!{sys.executable}
import pathlib, sys, time
args = sys.argv[1:]
out = pathlib.Path(args[args.index("-o") + 1])
source = next(a for a in args if a.endswith((".cu", ".o" if "-c" not in args else ".cpp")))
data = pathlib.Path(source).read_bytes()
if "-c" not in args:
    out.write_bytes(data)
    sys.exit()
root = pathlib.Path(__file__).parent
(root / "read").touch()
time.sleep(0.7)
with out.open("wb", buffering=0) as f:
    f.write(data[:len(data) // 2])
    (root / "half").touch()
    time.sleep(0.7)
    f.write(data[len(data) // 2:])
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "uses the Polaris target")
class ConcurrentBuildTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "tools").mkdir()
        (self.root / "src").mkdir()
        shutil.copy(REPO / "tools" / "build.py", self.root / "tools")
        for name in ("n2_kernels.cu", "n2_vision.cu", "n2_launch.h", "polaris_device.h", "main.cpp"):
            (self.root / "src" / name).write_text("version 1")
        compiler = self.root / "compiler"
        compiler.write_text(COMPILER)
        compiler.chmod(0o755)
        # Never use this machine's HIP installation.
        header = self.root / "rocm/include/hip/hip_runtime.h"
        header.parent.mkdir(parents=True)
        header.touch()
        self.env = dict(os.environ, CXX=str(compiler), HIP_CLANG=str(compiler), ROCM_PATH=str(self.root / "rocm"))
        self.dir = self.root / "build" / "polaris"
        self.finish(self.start("--kernels-only"))

    def start(self, *args, **options):
        process = subprocess.Popen([sys.executable, str(self.root / "tools/build.py"), "--target", "polaris", *args],
                                   env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **options)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def finish(self, process):
        output = process.communicate(timeout=20)[0]
        self.assertEqual(process.returncode, 0, output)
        return output

    def wait_for(self, name):
        deadline = time.monotonic() + 20
        while not (self.root / name).exists():
            self.assertLess(time.monotonic(), deadline, name)
            time.sleep(0.01)

    def test_host_builds_do_not_link_a_partial_object(self):
        first = self.start("--cpp-only", "--out", "first")
        self.wait_for("half")
        second = self.start("--cpp-only", "--out", "second")
        self.finish(first)
        output = self.finish(second)
        kernels = (self.dir / "embedded_kernels.cpp").read_bytes()
        self.assertEqual((self.root / "first").read_bytes(), kernels)
        self.assertEqual((self.root / "second").read_bytes(), kernels)
        self.assertIn("Waiting for another build", output)

    def refresh_during_host_build(self, kill):
        old = (self.dir / "embedded_kernels.cpp").read_bytes()
        host = self.start("--cpp-only")
        self.wait_for("read")
        if kill:
            host.kill()  # leaves its compiler running
            host.wait()
        (self.root / "src/n2_kernels.cu").write_text("version 2")
        self.finish(self.start("--kernels-only"))
        if not kill:
            self.finish(host)
        self.wait_for("half")
        time.sleep(1)  # let an unprotected leftover compiler finish its object
        self.finish(self.start("--cpp-only"))
        new = (self.dir / "embedded_kernels.cpp").read_bytes()
        self.assertNotEqual(new, old)
        self.assertEqual((self.dir / "neutrino2").read_bytes(), new)

    def test_refresh_does_not_accept_an_older_object(self):
        self.refresh_during_host_build(kill=False)

    def test_leftover_compiler_does_not_replace_a_newer_object(self):
        self.refresh_during_host_build(kill=True)

    def test_killed_compiler_does_not_leave_a_reusable_object(self):
        host = self.start("--cpp-only", start_new_session=True)
        self.wait_for("half")
        os.killpg(host.pid, signal.SIGKILL)
        host.wait()
        self.finish(self.start("--cpp-only"))
        self.assertEqual((self.dir / "neutrino2").read_bytes(), (self.dir / "embedded_kernels.cpp").read_bytes())

    def test_kernel_object_survives_a_host_error(self):
        failed = self.start("--cpp-only", "--out", "missing/neutrino2")
        failed.communicate(timeout=20)
        self.assertNotEqual(failed.returncode, 0)
        before = (self.dir / "embedded_kernels_linux.o").stat()
        self.finish(self.start("--cpp-only"))
        self.assertEqual((self.dir / "embedded_kernels_linux.o").stat().st_ino, before.st_ino)
        self.assertEqual(list(self.root.rglob(".build-*")), [])

    def test_other_targets_do_not_wait(self):
        with build.build_lock(self.root / "build"):  # Pascal's directory
            self.assertNotIn("Waiting", self.finish(self.start("--kernels-only")))


class BuildLockTest(unittest.TestCase):
    def test_overlapping_outputs_stay_whole(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "neutrino2"
            with build.staged(out) as first:
                first.write_text("first")
                with build.staged(out) as second:
                    second.write_text("second build")
                self.assertEqual(out.read_text(), "second build")
            self.assertEqual(out.read_text(), "first")
            with self.assertRaises(RuntimeError), build.staged(out) as failed:
                failed.write_text("partial")
                raise RuntimeError
            self.assertEqual(out.read_text(), "first")
            self.assertEqual(os.listdir(directory), ["neutrino2"])

    def test_lock_ends_with_a_killed_process(self):
        with tempfile.TemporaryDirectory() as directory:
            code = ("import pathlib, sys, time; from tools import build\n"
                    "with build.build_lock(pathlib.Path(sys.argv[1])): print('held', flush=True); time.sleep(60)")
            holder = subprocess.Popen([sys.executable, "-c", code, directory], cwd=REPO, stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(holder.stdout.readline(), "held\n")
                fd = os.open(Path(directory) / ".build.lock", os.O_RDWR)
                try:
                    self.assertFalse(build.try_lock(fd))
                finally:
                    os.close(fd)
            finally:
                holder.kill()
                holder.communicate()
            started = time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()), build.build_lock(Path(directory)):
                self.assertLess(time.monotonic() - started, 10)


if __name__ == "__main__":
    unittest.main()
