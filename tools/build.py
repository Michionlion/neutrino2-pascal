#!/usr/bin/env python3
"""Build Neutrino-2 Pascal (sm_61), Blackwell (sm_120) or Polaris (gfx803, Linux).

--target ampere builds the same tensor-core kernels for the RTX 30 series (sm_86).
--target blackwell builds native RTX 50-series kernels with CUDA 12.9 or later.
--target polaris compiles the same device sources to native HIP code objects.
--fast-embed uses self-contained assembly strings to speed Linux x86-64 builds.
The default CUDA build:

1. Compiles src/n2_kernels.cu and src/n2_vision.cu -> compute_61 PTX using NVRTC 12.9
2. Assembles PTX -> sm_61 SASS CUBIN using ptxas -arch=sm_61 -O3 -v
   and reports exact Pascal GP106 register usage, shared memory, and spills
3. Generates build/embedded_kernels.h + build/embedded_kernels.cpp containing BOTH sm_61 CUBIN and compute_61 PTX
4. Compiles src/main.cpp -> build/neutrino2.exe (Windows MSVC /MT) or build/neutrino2 (Linux g++ static-libstdc++)
"""
import argparse
import contextlib
import ctypes
import glob
import hashlib
import os
import pathlib
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
IS_WIN = (sys.platform == "win32")
BUILD_DIR = ROOT / "build"

if IS_WIN:
    import msvcrt
else:
    import fcntl


def try_lock(fd):
    try:
        if IS_WIN:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (BlockingIOError, PermissionError):
        return False


@contextlib.contextmanager
def build_lock(directory: pathlib.Path):
    """Let one build at a time use a target's directory.

    The OS drops the lock when this script exits, so the file left behind never
    blocks a later build. A compiler that outlives a killed script does not hold
    the lock, but it can only write to its own staging directory.
    """
    fd = os.open(directory / ".build.lock", os.O_RDWR | os.O_CREAT, 0o666)
    try:
        if not try_lock(fd):
            print(f"[build] Waiting for another build in {directory}", flush=True)
            while not try_lock(fd):
                time.sleep(0.2)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def staged(path: pathlib.Path):
    """Give a tool a private output path, then move the finished file to path.

    A killed or failed tool never leaves a partial file at path, and a leftover
    compiler or a build of another target cannot write into the finished one.
    """
    # Not tempfile.mkdtemp: on Windows its private permissions follow the file.
    directory = path.parent / f".build-{secrets.token_hex(4)}"
    directory.mkdir()
    try:
        yield directory / path.name
        for attempt in range(20):
            try:
                os.replace(directory / path.name, path)
                break
            except PermissionError:
                # A Windows virus scanner may briefly hold a new file open.
                if not IS_WIN or attempt == 19:
                    raise
                time.sleep(0.1)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def find_cuda_tools(sm):
    if IS_WIN:
        if sm > 61 and os.environ.get("CUDA_PATH"):
            toolkit = pathlib.Path(os.environ["CUDA_PATH"])
            for dll_dir in (toolkit / "bin/x64", toolkit / "bin"):
                libs = sorted(dll_dir.glob("nvrtc64_*.dll"))
                if libs:
                    return dll_dir, libs[-1], toolkit / "include", toolkit / "bin/ptxas.exe"
            raise RuntimeError(f"Could not find NVRTC in {toolkit}")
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


def compile_cuda_kernels(cu_path: pathlib.Path, out_ptx: pathlib.Path, out_cubin: pathlib.Path, maxreg: int = 64, sm: int = 61):
    t0 = time.perf_counter()
    nvrtc_dir, nvrtc_lib, cuda_inc, ptxas_exe = find_cuda_tools(sm)
    if IS_WIN:
        os.environ["PATH"] = str(nvrtc_dir) + ";" + os.environ.get("PATH", "")
    nvrtc = ctypes.CDLL(str(nvrtc_lib))

    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

    opts_list = [
        f"--gpu-architecture=compute_{sm}".encode(),
        b"-std=c++17",
        b"--use_fast_math",
        b"--fmad=false",    # a * b + c stays two roundings unless written as __fmaf_rn: kernels for 1 and for many tokens must round alike
        b"-lineinfo",
        f"-I{cuda_inc}".encode(),
        f"-I{cu_path.parent}".encode(),
    ]
    if sm > 61:
        opts_list += [b"-DN2_BLACKWELL=1", f"-DN2_TARGET_SM={sm}".encode()]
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

    # Assemble to a native SASS cubin with verbose register/spill audit.
    t1 = time.perf_counter()
    with staged(out_cubin) as tmp:
        cmd = [str(ptxas_exe), f"-arch=sm_{sm}", "-O3", "-v", str(out_ptx), "-o", str(tmp)]
        if sm > 61:
            cmd.insert(3, "--split-compile=3")
        if maxreg > 0:
            cmd.insert(3, f"--maxrregcount={maxreg}")
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout)
            print(p.stderr)
            raise RuntimeError(f"ptxas failed (rc={p.returncode})")

    # Parse and display kernel audit.
    spills = []
    cur_k = ""
    print(f"\n=== sm_{sm} Register & Spill Audit ===")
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
    print(f"[build] ptxas sm_{sm} -> {out_cubin.name} ({len(cubin_bytes):,} bytes, spills={len(spills)}) in {time.perf_counter()-t1:.2f}s\n")
    return cubin_bytes, ptx_bytes


def compile_polaris(src: pathlib.Path, output: pathlib.Path, rocm: pathlib.Path):
    clang = os.environ.get("HIP_CLANG") or shutil.which("clang++-21") or str(rocm / "llvm/bin/clang++")
    if not shutil.which(clang):
        raise RuntimeError("install clang-21 and lld-21 or set HIP_CLANG to the clang++ executable")
    # Match NVRTC --fmad=false. Only explicit FMAs may contract, so different
    # chunk sizes and speculative verification round the same way.
    with staged(output) as tmp:
        # Keep the hot decode loops aligned as unrelated prompt kernels change size.
        alignment = ["-falign-functions=2048"] if src.name == "n2_kernels.cu" else []
        subprocess.run([clang, *alignment, "-x", "hip", f"--rocm-path={rocm}", "--offload-arch=gfx803",
                        "--offload-device-only", "--no-gpu-bundle-output", "-mcode-object-version=5",
                        # polaris_device.h implements 32-lane groups within a wave64.
                        "--gpu-max-threads-per-block=256", "-DHIP_DISABLE_WARP_SYNC_BUILTINS",
                        "-std=c++17", "-O3", "-ffp-contract=off", str(src), "-o", str(tmp)], check=True)
    print(f"[build] gfx803 -> {output.name} ({output.stat().st_size:,} bytes)")
    return output.read_bytes(), None


def kernel_signature(target):
    # Some launch changes keep the same entry point names but change argument
    # counts, block sizes or grid indexing. Never pair those with an older host.
    sources = ["n2_kernels.cu", "n2_vision.cu", "n2_launch.h"]
    if target == "polaris":
        sources.append("polaris_device.h")
    digest = hashlib.sha256(target.encode())
    for name in sources:
        digest.update((ROOT / "src" / name).read_bytes())
    return f"// {target} {digest.hexdigest()}\n"


def format_embedded_asm(blobs: dict[str, bytes]) -> str:
    # Assembly strings avoid a C++ initializer for every byte.
    # The assembler reads octal escapes directly. Limit literal bytes to
    # characters that are harmless in both assembly and a C++ raw string.
    safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 _.-"
    escapes = [chr(b) if chr(b) in safe else f"\\{b:03o}" for b in range(256)]
    lines = [
        "#if !defined(__linux__) || !defined(__x86_64__) || !defined(__ELF__)",
        '#error "Regenerate embedded kernels without --fast-embed for this platform"',
        "#endif",
        'asm(R"N2_EMBED(',
        ".pushsection .rodata",
    ]
    for name, data in blobs.items():
        lines.extend((".balign 32", f".globl {name}", f".type {name}, @object", f"{name}:"))
        for i in range(0, len(data), 1024):
            lines.append('.ascii "' + "".join(escapes[b] for b in data[i:i + 1024]) + '"')
        lines.append(f".size {name}, .-{name}")
    lines.extend((".popsection", ')N2_EMBED");', ""))
    lines.extend(f"extern const size_t {name}_len = {len(data)}ULL;" for name, data in blobs.items())
    return "\n".join(lines)


def emit_embedded_header(out_h: pathlib.Path, out_cpp: pathlib.Path, modules: dict, signature: str, fast_embed: bool = False):
    """modules: name -> (native code, optional PTX for newer CUDA devices)"""
    blobs = {}
    h_txt = signature + "#pragma once\n#include <cstddef>\n\n"
    for name, (native, ptx) in modules.items():
        for suffix, data in (("native", native), ("ptx", ptx)):
            n = f"g_{name}_{suffix}"
            if data is None:
                h_txt += f"inline constexpr const unsigned char* {n} = nullptr;\ninline constexpr size_t {n}_len = 0;\n"
            else:
                blobs[n] = data
                h_txt += f"extern const unsigned char {n}[];\nextern const size_t {n}_len;\n"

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
    if fast_embed:
        cpp_txt += format_embedded_asm(blobs) + "\n"
    else:
        cpp_txt += "\n\n".join(fmt_arr(n, data) for n, data in blobs.items()) + "\n"
    # Publish the signature last. An interrupted build must not leave either
    # a valid signature or a reusable object next to incomplete kernel data.
    out_h.unlink(missing_ok=True)
    for obj in ("embedded_kernels_linux.o", "embedded_kernels.obj"):
        (out_cpp.parent / obj).unlink(missing_ok=True)
    out_cpp.write_text(cpp_txt, encoding="utf-8")
    out_h.write_text(h_txt, encoding="utf-8")
    print(f"[build] Generated {out_h.name} + {out_cpp.name} ({len(cpp_txt):,} chars)")


def compile_cpp_linux(out_bin: pathlib.Path, src_cpp: pathlib.Path, rebuild_kernels_obj: bool = True, rocm=None):
    t0 = time.perf_counter()
    cxx = os.environ.get("CXX", "g++")
    kobj = BUILD_DIR / "embedded_kernels_linux.o"
    kcpp = BUILD_DIR / "embedded_kernels.cpp"
    if rebuild_kernels_obj or not kobj.exists() or kcpp.stat().st_mtime > kobj.stat().st_mtime:
        with staged(kobj) as tmp:
            subprocess.run([cxx, "-c", "-O1", f"-I{BUILD_DIR}", str(kcpp), "-o", str(tmp)], check=True)
    cmd = [
        cxx, "-std=c++20", "-O2", "-pthread",
        "-Wall", "-Wno-unused-result",
        f"-I{ROOT / 'src'}", f"-I{BUILD_DIR}",
        str(src_cpp), str(kobj),
    ]
    if rocm:
        cmd += ["-DN2_POLARIS", "-D__HIP_PLATFORM_AMD__", "-isystem", str(rocm / "include"),
                f"-L{rocm / 'lib'}", f"-Wl,-rpath,{rocm / 'lib'}", "-lamdhip64"]
    else:
        cmd += ["-static-libstdc++", "-static-libgcc", "-ldl"]
        cmd += host_defines("-D")
    with staged(out_bin) as tmp:
        subprocess.run([*cmd, "-o", str(tmp)], check=True)
    print(f"[build] {cxx} -> {out_bin} ({out_bin.stat().st_size:,} bytes) in {time.perf_counter()-t0:.2f}s")


def host_defines(flag):
    sm = SM.get(BUILD_DIR.name)
    return [f"{flag}N2_BLACKWELL=1", f"{flag}N2_TARGET_SM={sm}"] if sm else []


def run_msvc(vcvars: str, command: str, tmp: pathlib.Path):
    bat = tmp.with_name("do_build.bat")
    lines = ["@echo off", f'call "{vcvars}" >nul', f"{command} || exit /b 1"]
    bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    p = subprocess.run(["cmd.exe", "/c", str(bat)], capture_output=True, text=True)
    if p.stdout.strip():
        print(p.stdout.strip())
    if p.stderr.strip():
        print(p.stderr.strip())
    if p.returncode != 0:
        raise RuntimeError(f"cl.exe failed (rc={p.returncode})")


def compile_cpp(out_exe: pathlib.Path, src_cpp: pathlib.Path, rebuild_kernels_obj: bool = True, rocm=None):
    if not IS_WIN:
        compile_cpp_linux(out_exe, src_cpp, rebuild_kernels_obj=rebuild_kernels_obj, rocm=rocm)
        return
    vcvars = find_vcvars()
    t0 = time.perf_counter()
    kobj = BUILD_DIR / "embedded_kernels.obj"
    kcpp = BUILD_DIR / "embedded_kernels.cpp"
    if rebuild_kernels_obj or not kobj.exists() or kcpp.stat().st_mtime > kobj.stat().st_mtime:
        # Finished separately, so an error in the host code does not discard it.
        with staged(kobj) as tmp:
            run_msvc(vcvars, f'cl.exe /nologo /c /O1 /MT /I"{BUILD_DIR}" "{kcpp}" /Fo:"{tmp}"', tmp)
    arch_flag = "".join(d + " " for d in host_defines("/D"))
    with staged(out_exe) as tmp:
        run_msvc(vcvars,
                 f'cl.exe /nologo /std:c++20 /O2 /Oi /Ot /MT /EHsc /W3 /wd4996 /wd4244 /wd4267 '
                 f'{arch_flag}/I"{ROOT / "src"}" /I"{BUILD_DIR}" '
                 f'"{src_cpp}" "{kobj}" /Fe:"{tmp}" /Fo:"{tmp.with_name(src_cpp.stem + ".obj")}" '
                 f'/link ws2_32.lib winhttp.lib advapi32.lib bcrypt.lib shell32.lib', tmp)
    print(f"[build] MSVC -> {out_exe} ({out_exe.stat().st_size:,} bytes) in {time.perf_counter()-t0:.2f}s")


SM = {"ampere": 86, "blackwell": 120}      # targets that use tensor cores


def main():
    global BUILD_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("pascal", "polaris", "ampere", "blackwell"), default="pascal")
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--cpp-only", action="store_true")
    ap.add_argument("--fast-embed", action="store_true",
                    help="speed host compilation with self-contained Linux x86-64 assembly; no effect with --cpp-only")
    ap.add_argument("--maxreg", type=int, help="Register limit per thread (default 64 on Pascal, compiler choice on Ampere and Blackwell)")
    ap.add_argument("--src", default="src/main.cpp")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.fast_embed and not args.cpp_only and (sys.platform != "linux" or platform.machine() != "x86_64"):
        ap.error("--fast-embed requires Linux x86-64")
    rocm = None
    sm = SM.get(args.target, 61)
    if args.maxreg is None:
        args.maxreg = 0 if sm > 61 else 64
    if sm > 61:
        BUILD_DIR = BUILD_DIR / args.target
    if args.target == "polaris":
        if not sys.platform.startswith("linux"):
            ap.error("the Polaris target requires Linux")
        BUILD_DIR = BUILD_DIR / "polaris"
        local = BUILD_DIR / "runtime/opt/rocm-6.3.4"
        rocm = pathlib.Path(os.environ.get("ROCM_PATH", local if local.is_dir() else "/opt/rocm")).resolve()
        if not (rocm / "include/hip/hip_runtime.h").is_file():
            ap.error("run tools/fetch_polaris.sh or set ROCM_PATH to a gfx803-compatible HIP installation")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    with build_lock(BUILD_DIR):
        out = ROOT / args.out if args.out else BUILD_DIR / ("neutrino2.exe" if IS_WIN else "neutrino2")
        signature = kernel_signature(args.target)
        header, impl = BUILD_DIR / "embedded_kernels.h", BUILD_DIR / "embedded_kernels.cpp"
        if args.cpp_only:
            if not impl.is_file() or not header.is_file() or not header.read_text(encoding="utf-8").startswith(signature):
                ap.error(f"missing or stale {args.target} kernels, rebuild without --cpp-only")
        else:
            modules = {}
            for name, src in {"n2": "n2_kernels", "n2_vision": "n2_vision"}.items():
                cu = ROOT / "src" / f"{src}.cu"
                if rocm:
                    modules[name] = compile_polaris(cu, BUILD_DIR / f"{src}.hsaco", rocm)
                else:
                    modules[name] = compile_cuda_kernels(cu, BUILD_DIR / f"{src}.ptx", BUILD_DIR / f"{src}_sm{sm}.cubin",
                                                         maxreg=args.maxreg, sm=sm)
            emit_embedded_header(header, impl, modules, signature, fast_embed=args.fast_embed)
        if not args.kernels_only:
            compile_cpp(out, ROOT / args.src, rebuild_kernels_obj=not args.cpp_only, rocm=rocm)


if __name__ == "__main__":
    main()
