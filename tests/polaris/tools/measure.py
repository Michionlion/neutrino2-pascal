#!/usr/bin/env python3
"""Rebuild and run the RX 580 wall-clock or kernel profiling harness."""

import argparse
import fcntl
import hashlib
import os
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import trace_tables

HERE = Path(__file__).resolve().parent
FIXTURE_SHA = "ddd35912276e2eb2d41680b282de00197eb3bac98c8f7847a8702cf5523d927e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def device_image(data):
    """gfx803 ELF sections used for execution, including the kernel descriptors."""
    if not data.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("Expected a little-endian 64-bit AMDGPU module")
    (start,) = struct.unpack_from("<Q", data, 40)
    size, count, index = struct.unpack_from("<HHH", data, 58)

    def section(i):
        name, kind, flags, addr, offset, n = struct.unpack_from("<IIQQQQ", data, start + size * i)
        return name, kind, flags, addr, n, data[offset : offset + n] if kind != 8 else b""

    strings = section(index)[-1]
    image = {}
    for i in range(count):
        name, kind, flags, addr, n, payload = section(i)
        key = strings[name:].split(b"\0", 1)[0]
        if flags & 2 and key not in {b".hash", b".gnu.hash"}:
            image[key] = kind, flags, addr, n, payload
    if not {b".text", b".rodata", b".note", b".dynamic", b".dynstr", b".dynsym"}.issubset(image):
        raise ValueError("Missing kernel code, constants or AMDGPU metadata")
    # Clang's per-build __hip_cuid changes the symbol order and may have
    # fewer than 16 hex digits. The string table length is also in DT_STRSZ.
    # Compare every exported name and its full descriptor after substitution.
    names = image.pop(b".dynstr")[-1]
    symbols = []
    for idx, info in struct.iter_unpack("<I20s", image.pop(b".dynsym")[-1]):
        name = names[idx : names.index(b"\0", idx)]
        if re.fullmatch(rb"__hip_cuid_[0-9a-f]{1,16}", name):
            name = b"__hip_cuid"
        symbols.append((name, info))
    image[b".dynsym"] = sorted(symbols)
    *desc, payload = image[b".dynamic"]
    tags = list(struct.iter_unpack("<QQ", payload))
    if [value for key, value in tags if key == 10] != [len(names)]:
        raise ValueError("Incorrect length of the GPU dynamic string table")
    image[b".dynamic"] = (*desc, [(key, value) for key, value in tags if key != 10])
    return image


def check_build(src, gpu, rocm=None):
    # Entry point names can outlive their argument lists and grid dimensions.
    build = runpy.run_path(str(src / "tools/build.py"))
    signature = build["kernel_signature"]("polaris")
    if not (gpu / "embedded_kernels.h").read_text().startswith(signature):
        raise ValueError("Stale Polaris kernels. Rebuild with tools/build.py --target polaris")
    obj = (gpu / "embedded_kernels_linux.o").read_bytes()
    modules = {}
    for key, name in (("n2", "n2_kernels.hsaco"), ("n2_vision", "n2_vision.hsaco")):
        data = (gpu / name).read_bytes()
        if not data or data not in obj:
            raise ValueError(f"The embedded object does not contain the current {name}")
        modules[key] = (data, None)
    # A stale pair of matching modules and object files can otherwise pass
    # under the current header. Check the generated translation unit as well.
    with tempfile.TemporaryDirectory() as tmp:
        cpp = (gpu / "embedded_kernels.cpp").read_bytes()
        generated = Path(tmp) / "embedded_kernels.cpp"
        header = generated.with_suffix(".h")
        build["emit_embedded_header"](header, generated, modules, signature, fast_embed=b"asm(" in cpp[:256])
        if generated.read_bytes() != cpp or header.read_bytes() != (gpu / header.name).read_bytes():
            raise ValueError("Generated embedded code disagrees with the modules. Rebuild Polaris")
        # The generated header alone does not bind the modules to these sources.
        # Recompile out of tree using the checkout's exact device flags.
        rocm = rocm or (gpu / "runtime/opt/rocm-6.3.4").resolve()
        for key, name in (("n2", "n2_kernels"), ("n2_vision", "n2_vision")):
            expected, _ = build["compile_polaris"](
                src / "src" / (name + ".cu"), Path(tmp) / (name + ".hsaco"), rocm
            )
            if device_image(expected) != device_image(modules[key][0]):
                raise ValueError(f"Stale {name} code or a different HIP toolchain. Rebuild Polaris")
        if build["kernel_signature"]("polaris") != signature:
            raise ValueError("Polaris sources changed during verification")


def find_readobj(rocm):
    choices = (
        [os.getenv("LLVM_READOBJ")]
        if os.getenv("LLVM_READOBJ")
        else ["llvm-readobj-21", rocm / "llvm/bin/llvm-readobj", "llvm-readobj"]
    )
    for name in choices:
        if path := shutil.which(str(name)):
            return path
    raise ValueError("Set LLVM_READOBJ to an executable llvm-readobj")


def compile_tool(src, gpu, rocm, out, readobj):
    trace = readobj is not None
    name = "profile" if trace else "reader"
    opts = []
    if trace:
        subprocess.run([sys.executable, HERE / "overlay.py", src, out / "include"], check=True)
        opts = ["-iquote", out / "include", "-Wl,--wrap=hipModuleLaunchKernel,--wrap=hipModuleGetFunction"]
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++20",
        "-O2",
        "-pthread",
        "-Wall",
        "-Wno-unused-result",
        "-DN2_POLARIS",
        "-D__HIP_PLATFORM_AMD__",
        "-isystem",
        rocm / "include",
        *opts,
        "-iquote",
        src / "src",
        "-iquote",
        gpu,
        HERE / (name + ".cpp"),
        gpu / "embedded_kernels_linux.o",
        "-L",
        rocm / "lib",
        "-Wl,-rpath," + str(rocm / "lib"),
        "-lamdhip64",
        "-o",
        out / name,
    ]
    subprocess.run(cmd, check=True)
    if trace:
        with (out / "regs.csv").open("x") as fp:
            subprocess.run(
                [sys.executable, HERE / "wave_regs.py", gpu / "n2_kernels.hsaco"],
                stdout=fp,
                env=dict(os.environ, LLVM_READOBJ=readobj),
                check=True,
            )
    return out / name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Source tree with a completed build/polaris")
    p.add_argument("fixture", type=Path, help="Public UTF-8 benchmark text")
    p.add_argument("out", type=Path, help="New output directory")
    p.add_argument("--trace", action="store_true", help="Time individual GPU launches")
    p.add_argument("--events", action="store_true", help="Use events around each launch for a cross-check")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--kv", choices=("q8", "q8q4", "q4", "fp16"), default="q8", help="KV cache format")
    p.add_argument("--int8-passes", type=int, default=0, help="Use INT8 projections on the final N passes")
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2049, 16384])
    p.add_argument("--weights", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--rocm", type=Path)
    p.add_argument("--lock", type=Path)
    a = p.parse_args()
    src = a.root.resolve()
    gpu = src / "build/polaris"
    weights = (a.weights or gpu / "models/neutrino-2-mac.weights").resolve()
    tokenizer = (a.tokenizer or gpu / "models/tokenizer.json").resolve()
    rocm = (a.rocm or gpu / "runtime/opt/rocm-6.3.4").resolve()
    if a.ctx < 66 or a.ctx > 131072:
        p.error("Choose a context between 66 and 131072 tokens")
    if not 0 <= a.int8_passes <= 48:
        p.error("Choose 0 to 48 INT8 attention passes")
    if a.events and not a.trace:
        p.error("--events requires --trace")
    if not 2 <= a.chunk <= 1024 or min(a.lengths) < 1 or max(a.lengths) > a.ctx - 65:
        p.error("Choose a chunk of 2–1024 and positive lengths with at least 65 tokens left")
    if len(set(a.lengths)) != len(a.lengths):
        p.error("Each length must be unique within one run")
    for item in [
        weights,
        tokenizer,
        a.fixture,
        rocm / "include/hip/hip_runtime.h",
        gpu / "embedded_kernels_linux.o",
        gpu / "embedded_kernels.h",
        gpu / "embedded_kernels.cpp",
        gpu / "n2_kernels.hsaco",
        gpu / "n2_vision.hsaco",
        src / "tools/build.py",
        src / "src/n2_engine.h",
    ]:
        if not item.is_file():
            p.error(f"File missing: {item}")
    if digest(a.fixture) != FIXTURE_SHA:
        p.error("Fixture hash does not match the measured public text")
    out = a.out.resolve()
    with runpy.run_path(str(src / "tools/build.py"))["build_lock"](gpu):
        try:
            check_build(src, gpu, rocm)
            readobj = find_readobj(rocm) if a.trace else None
        except (ValueError, OSError) as error:
            p.error(str(error))
        out.mkdir(parents=True, mode=0o700)
        exe = compile_tool(src, gpu, rocm, out, readobj)
        files = [
            exe,
            gpu / "embedded_kernels_linux.o",
            gpu / "embedded_kernels.h",
            gpu / "n2_kernels.hsaco",
            gpu / "n2_vision.hsaco",
            src / "src/n2_kernels.cu",
            src / "src/n2_engine.h",
            src / "src/n2_launch.h",
            a.fixture,
        ]
        (out / "inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
    env = dict(
        os.environ,
        FIXTURE=str(a.fixture.resolve()),
        W=str(weights),
        T=str(tokenizer),
        CHUNK=str(a.chunk),
        CONTEXT=str(a.ctx),
        PROBE_KV=a.kv,
        PROBE_INT8=str(a.int8_passes),
    )
    for k in ("Q4", "LD_LIBRARY_PATH", "HIP_PATH", "HIP_CLANG", "ROCM_PATH"):
        env.pop(k, None)
    run = out / "sample"
    run.mkdir()
    args = (
        [run, "2" if a.events else "1", str(a.chunk)] if a.trace else [a.fixture.resolve(), str(a.ctx), run]
    )
    with (a.lock or src / "build/gpu.lock").open("a") as lock, (run / "log").open("x") as log:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            [exe, *args, *map(str, a.lengths)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
            check=True,
        )
    rows = [
        dict(pair.split("=", 1) for pair in line.split()[1:])
        for line in (run / "log").read_text().splitlines()
        if line.startswith("ROW ")
    ]
    if [int(r["n"]) for r in rows] != a.lengths:
        raise RuntimeError("incomplete timing output")
    for row in rows:
        trace_tables.check_rates(row)
    settings = trace_tables.configuration(run)
    expected = {
        "ctx": a.ctx,
        "chunk": a.chunk,
        "kv": a.kv,
        "int8": a.int8_passes,
        "slots": 1,
        "draft": 0,
        "spill": 0,
    }
    if any(settings[key] != str(value) for key, value in expected.items()):
        raise RuntimeError(f"unexpected engine configuration {settings}")
    for i, n in enumerate(a.lengths):
        base = run / (f"{i}-{n}" if a.trace else str(n))
        if len(base.with_suffix(".ids").read_text().splitlines()) != 65:
            raise RuntimeError("expected 65 tokens")
        for ext in (".first", ".f32"):
            if base.with_suffix(ext).stat().st_size != 800232:
                raise RuntimeError("incomplete logit vector")
    if a.trace:
        trace_tables.tables(out / "tables", out, ["sample"], a.int8_passes)
    (run / "state").write_text("finished 0\n")
    for line in (run / "log").read_text().splitlines():
        if line.startswith(("MEM ", "ROW ")):
            print(line)


if __name__ == "__main__":
    main()
