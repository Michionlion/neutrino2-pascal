#!/usr/bin/env python3
"""Build Neutrino-2 Pascal (sm_61) standalone Windows or Linux binary.

1. Compiles src/n2_kernels.cu and src/n2_vision.cu -> compute_61 PTX using NVRTC 12.9
2. Assembles PTX -> sm_61 SASS CUBIN using ptxas -arch=sm_61 -O3 -v
   and reports exact Pascal GP106 register usage, shared memory, and spills
3. Generates build/embedded_kernels.h + build/embedded_kernels.cpp containing BOTH sm_61 CUBIN and compute_61 PTX
4. Compiles src/main.cpp -> build/neutrino2.exe (Windows MSVC /MT) or build/neutrino2 (Linux g++ static-libstdc++)
"""
import argparse
import ctypes
import glob
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
IS_WIN = (sys.platform == "win32")
BUILD_DIR = ROOT / "build"


def find_cuda_tools():
    if IS_WIN:
        nv_root = ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
        nvrtc_bin = nv_root / "cuda_nvrtc" / "bin"
        nvrtc_lib = nvrtc_bin / "nvrtc64_120_0.dll"
        cuda_inc = nv_root / "cuda_runtime" / "include"
        ptxas_exe = nv_root / "cuda_nvcc" / "bin" / "ptxas.exe"
        return nvrtc_bin, nvrtc_lib, cuda_inc, ptxas_exe
    else:
        # Check Linux venv wheels first, then system CUDA toolkit
        sp_globs = glob.glob(str(ROOT / ".venv-linux" / "lib" / "python*" / "site-packages" / "nvidia")) + \
                   glob.glob(str(ROOT / ".venv" / "lib" / "python*" / "site-packages" / "nvidia"))
        for sp in sp_globs:
            nv_root = pathlib.Path(sp)
            nvrtc_dir = nv_root / "cuda_nvrtc" / "lib"
            libs = sorted(nvrtc_dir.glob("libnvrtc.so*"))
            ptx = nv_root / "cuda_nvcc" / "bin" / "ptxas"
            inc = nv_root / "cuda_runtime" / "include"
            if libs and ptx.exists():
                return nvrtc_dir, libs[0], inc, ptx
        ptx = shutil.which("ptxas")
        if ptx:
            cuda_home = pathlib.Path(ptx).parent.parent
            lib_dir = cuda_home / "lib64"
            libs = sorted(lib_dir.glob("libnvrtc.so*"))
            if libs:
                return lib_dir, libs[0], cuda_home / "include", pathlib.Path(ptx)
        raise RuntimeError("Could not locate CUDA 12.9 libnvrtc.so / ptxas. Pass --cpp-only if build/embedded_kernels.cpp already exists.")


def find_vcvars():
    candidates = [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise RuntimeError("Could not find vcvars64.bat")


def compile_cuda_kernels(cu_path: pathlib.Path, out_ptx: pathlib.Path, out_cubin: pathlib.Path, maxreg: int = 64):
    t0 = time.perf_counter()
    nvrtc_dir, nvrtc_lib, cuda_inc, ptxas_exe = find_cuda_tools()
    if IS_WIN:
        os.environ["PATH"] = str(nvrtc_dir) + ";" + os.environ.get("PATH", "")
    nvrtc = ctypes.CDLL(str(nvrtc_lib))

    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

    opts_list = [
        b"--gpu-architecture=compute_61",
        b"-std=c++17",
        b"--use_fast_math",
        b"--fmad=false",    # a * b + c stays two roundings unless written as __fmaf_rn: kernels for 1 and for many tokens must round alike
        b"-lineinfo",
        f"-I{cuda_inc}".encode(),
        f"-I{cu_path.parent}".encode(),
    ]
    opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts)

    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log_txt = buf.value.decode("utf-8", "replace")
        for line in log_txt.splitlines():
            if "deprecated" not in line and line.strip():
                print("[nvrtc]", line)
    if rc != 0:
        raise RuntimeError(f"NVRTC compilation failed (rc={rc})")

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    ptx_bytes = ptx_buf.raw[:ptx_sz.value - 1]
    out_ptx.write_bytes(ptx_bytes)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    print(f"[build] NVRTC -> {out_ptx.name} ({len(ptx_bytes):,} bytes) in {time.perf_counter()-t0:.2f}s")

    # Assemble to native Pascal sm_61 SASS cubin with verbose register/spill audit
    t1 = time.perf_counter()
    cmd = [str(ptxas_exe), "-arch=sm_61", "-O3", "-v", str(out_ptx), "-o", str(out_cubin)]
    if maxreg > 0:
        cmd.insert(3, f"--maxrregcount={maxreg}")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr)
        raise RuntimeError(f"ptxas failed (rc={p.returncode})")

    # Parse and display Pascal GP106 kernel audit
    spills = []
    cur_k = ""
    print("\n=== Pascal GP106 (sm_61) Register & Spill Audit ===")
    for line in (p.stderr + "\n" + p.stdout).splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur_k = m.group(1)
        elif "registers" in line or "smem" in line:
            print(f"  {cur_k:34s} | {line.strip()}")
        elif "spill" in line:
            if "0 bytes spill stores, 0 bytes spill loads" not in line:
                spills.append((cur_k, line.strip()))
                print(f"  [WARN SPILL] {cur_k}: {line.strip()}")
    cubin_bytes = out_cubin.read_bytes()
    print(f"[build] ptxas sm_61 -> {out_cubin.name} ({len(cubin_bytes):,} bytes, spills={len(spills)}) in {time.perf_counter()-t1:.2f}s\n")
    return cubin_bytes, ptx_bytes


def emit_embedded_header(out_h: pathlib.Path, out_cpp: pathlib.Path, modules: dict):
    """modules: name -> (cubin, ptx)"""
    blobs = {}
    for name, (cubin, ptx) in modules.items():
        blobs[f"g_{name}_native"] = cubin
        blobs[f"g_{name}_ptx"] = ptx
    h_txt = "#pragma once\n#include <cstddef>\n\n" + "".join(
        f"extern const unsigned char {n}[];\nextern const size_t {n}_len;\n" for n in blobs)
    out_h.write_text(h_txt, encoding="utf-8")

    # Emit fast binary-friendly string/array .cpp (compiled once into .obj!)
    def fmt_arr(name: str, data: bytes) -> str:
        chunks = [f"extern const unsigned char {name}[] = {{"]
        # 32 bytes per line -> 2x faster MSVC parsing
        hex_tbl = [f"0x{b:02x}" for b in range(256)]
        for i in range(0, len(data), 32):
            chunks.append(",".join(hex_tbl[b] for b in data[i:i + 32]) + ",")
        chunks.append("};")
        chunks.append(f"extern const size_t {name}_len = {len(data)}ULL;")
        return "\n".join(chunks)

    cpp_txt = '#include "embedded_kernels.h"\n\n'
    cpp_txt += "\n\n".join(fmt_arr(n, data) for n, data in blobs.items()) + "\n"
    out_cpp.write_text(cpp_txt, encoding="utf-8")
    print(f"[build] Generated {out_h.name} + {out_cpp.name} ({len(cpp_txt):,} chars)")


def compile_cpp_linux(out_bin: pathlib.Path, src_cpp: pathlib.Path, rebuild_kernels_obj: bool = True):
    t0 = time.perf_counter()
    cxx = os.environ.get("CXX", "g++")
    kobj = BUILD_DIR / "embedded_kernels_linux.o"
    kcpp = BUILD_DIR / "embedded_kernels.cpp"
    if rebuild_kernels_obj or not kobj.exists() or kcpp.stat().st_mtime > kobj.stat().st_mtime:
        subprocess.run([cxx, "-c", "-O1", f"-I{BUILD_DIR}", str(kcpp), "-o", str(kobj)], check=True)
    cmd = [
        cxx, "-std=c++20", "-O2", "-pthread",
        "-Wall", "-Wno-unused-result",
        f"-I{ROOT / 'src'}", f"-I{BUILD_DIR}",
        str(src_cpp), str(kobj), "-o", str(out_bin),
        "-static-libstdc++", "-static-libgcc", "-ldl",
    ]
    subprocess.run(cmd, check=True)
    print(f"[build] {cxx} -> {out_bin} ({out_bin.stat().st_size:,} bytes) in {time.perf_counter()-t0:.2f}s")


def compile_cpp(out_exe: pathlib.Path, src_cpp: pathlib.Path, rebuild_kernels_obj: bool = True):
    if not IS_WIN:
        compile_cpp_linux(out_exe, src_cpp, rebuild_kernels_obj=rebuild_kernels_obj)
        return
    vcvars = find_vcvars()
    t0 = time.perf_counter()
    kobj = BUILD_DIR / "embedded_kernels.obj"
    kcpp = BUILD_DIR / "embedded_kernels.cpp"
    bat = BUILD_DIR / "do_build.bat"

    lines = [
        "@echo off",
        f'call "{vcvars}" >nul',
    ]
    if rebuild_kernels_obj or not kobj.exists() or kcpp.stat().st_mtime > kobj.stat().st_mtime:
        lines.append(
            f'cl.exe /nologo /c /O1 /MT /I"{BUILD_DIR}" "{kcpp}" /Fo:"{kobj}" || exit /b 1'
        )
    obj_file = BUILD_DIR / (src_cpp.stem + ".obj")
    lines.append(
        f'cl.exe /nologo /std:c++20 /O2 /Oi /Ot /MT /EHsc /W3 /wd4996 /wd4244 /wd4267 '
        f'/I"{ROOT / "src"}" /I"{BUILD_DIR}" '
        f'"{src_cpp}" "{kobj}" /Fe:"{out_exe}" /Fo:"{obj_file}" '
        f'/link ws2_32.lib winhttp.lib advapi32.lib bcrypt.lib shell32.lib || exit /b 1'
    )
    bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    p = subprocess.run(["cmd.exe", "/c", str(bat)], capture_output=True, text=True)
    if p.stdout.strip():
        print(p.stdout.strip())
    if p.stderr.strip():
        print(p.stderr.strip())
    if p.returncode != 0:
        raise RuntimeError(f"cl.exe failed (rc={p.returncode})")
    print(f"[build] MSVC -> {out_exe} ({out_exe.stat().st_size:,} bytes) in {time.perf_counter()-t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--cpp-only", action="store_true")
    ap.add_argument("--maxreg", type=int, default=64)
    ap.add_argument("--src", default="src/main.cpp")
    ap.add_argument("--out", default="build/neutrino2.exe" if IS_WIN else "build/neutrino2")
    args = ap.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    rebuilt_k = False
    if not args.cpp_only:
        modules = {name: compile_cuda_kernels(ROOT / "src" / f"{src}.cu", BUILD_DIR / f"{src}.ptx", BUILD_DIR / f"{src}_sm61.cubin", maxreg=args.maxreg)
                   for name, src in {"n2": "n2_kernels", "n2_vision": "n2_vision"}.items()}
        emit_embedded_header(BUILD_DIR / "embedded_kernels.h", BUILD_DIR / "embedded_kernels.cpp", modules)
        rebuilt_k = True
    if not args.kernels_only:
        compile_cpp(ROOT / args.out, ROOT / args.src, rebuild_kernels_obj=rebuilt_k)


if __name__ == "__main__":
    main()
