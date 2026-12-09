#!/bin/bash
set -euo pipefail

# Portable C++17 pybind11 builder for HexZero (works from repo root for both
# agents/HexZero and agents/GroupXYZ when copied for submission).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="${SCRIPT_DIR}/cpp"
PYTHON_BIN="${PYTHON:-python3}"

EXT_SUFFIX="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')"
PY_INC="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
PB_INC="$("${PYTHON_BIN}" -c '
from pathlib import Path
for mod in ("pybind11", "torch"):
    try:
        m = __import__(mod)
        inc = Path(m.get_include()) if mod == "pybind11" else Path(m.__file__).resolve().parent / "include"
        if (inc / "pybind11" / "pybind11.h").exists():
            print(inc)
            raise SystemExit(0)
    except Exception:
        pass
raise SystemExit("pybind11 headers not found")
')"

OUT_FILE="${SCRIPT_DIR}/hexzero_cpp${EXT_SUFFIX}"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [ "${OS_NAME}" = "Darwin" ]; then
    CXX_BIN="${CXX:-clang++}"
    LINK_FLAGS=(-bundle -undefined dynamic_lookup)
    ARCH_FLAGS=()
else
    CXX_BIN="${CXX:-g++}"
    LINK_FLAGS=(-shared)
    # Coursework marking machine is x86-64; never use -march=native.
    if [ "${ARCH_NAME}" = "x86_64" ] || [ "${ARCH_NAME}" = "amd64" ]; then
        ARCH_FLAGS=(-march=x86-64-v3)
    else
        ARCH_FLAGS=()
    fi
fi

"${CXX_BIN}" -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-unused-parameter \
    ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} "${LINK_FLAGS[@]}" \
    "-I${PY_INC}" "-I${PB_INC}" "-I${CPP_DIR}" \
    "${CPP_DIR}/bindings.cpp" \
    -o "${OUT_FILE}"

echo "Built ${OUT_FILE}"
