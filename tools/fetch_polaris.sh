#!/usr/bin/env bash
# Local gfx803 runtime and device libraries. No system installation or driver changes.
set -euo pipefail
cd "$(dirname "$0")/.."
root=build/polaris/runtime
mkdir -p "$root/debs"
url=https://repo.radeon.com/rocm/apt/6.3.4
while read -r digest path; do
    deb="$root/debs/${path##*/}"
    if ! printf '%s  %s\n' "$digest" "$deb" | sha256sum --check --status 2>/dev/null; then
        curl --fail --location --retry 3 "$url/$path" -o "$deb"
    fi
    printf '%s  %s\n' "$digest" "$deb" | sha256sum --check
    dpkg-deb -x "$deb" "$root"
done <<'PACKAGES'
b1899bc17cd2f234bf4e91b43deb918af325d73279b663b62ef68f263fe7af94 pool/main/c/comgr/comgr_2.8.0.60304-76~24.04_amd64.deb
2327a9b4edfa8c0b0b86aefeee2a6b587c8079b2764b35b0fce16d39612dff0c pool/main/h/hip-dev/hip-dev_6.3.42134.60304-76~24.04_amd64.deb
4a8b9cb327ac7a6232ad810d7d0dea203fda49a94e40d9ebe237a56560066037 pool/main/h/hip-runtime-amd/hip-runtime-amd_6.3.42134.60304-76~24.04_amd64.deb
22a53d1f3b5ca0e7e5090e671590b78ef7d01ba236a2e7ba7158b3ce6e33e3fa pool/main/h/hsa-rocr/hsa-rocr_1.14.0.60304-76~24.04_amd64.deb
582412f3194cadde7cc8fc957c57c1db21d7e617e9cf789c074eb27c46b252e8 pool/main/r/rocm-core/rocm-core_6.3.4.60304-76~24.04_amd64.deb
e9c6cd898293c5ea957ac8e7f02bff0a505942587dda24900b068e401eb06265 pool/main/r/rocm-device-libs/rocm-device-libs_1.0.0.60304-76~24.04_amd64.deb
b6d562378f1501038100c8f38a0ad37a04f4d484bd12fe0a0ddff9cc074c65ec pool/main/r/rocprofiler-register/rocprofiler-register_0.4.0.60304-76~24.04_amd64.deb
PACKAGES

# Missing indirect dependencies can otherwise surface only at link time or startup.
hip="$root/opt/rocm-6.3.4/lib/libamdhip64.so"
if ! deps=$(LC_ALL=C ldd "$hip" 2>&1) || [[ "$deps" == *"not found"* ]]; then
    printf '%s\n' "$deps" "Check the Polaris host libraries in README.md or set ROCM_PATH to a compatible installation." >&2
    exit 1
fi
