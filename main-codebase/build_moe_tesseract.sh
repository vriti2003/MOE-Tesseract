#!/usr/bin/env bash
# ============================================================
# Build the MoE-patched Tesseract 5.3.4 training tools.
#
# This script:
#   1. Installs the build deps (apt).
#   2. Clones tesseract pinned to tag 5.3.4 into $BUILD_DIR.
#   3. Drops src/lstm/moe.h and src/lstm/moe.cpp from this repo into the
#      checkout from the local tesseract/ directory.
#   4. Applies four idempotent text patches against the verified upstream
#      anchors:
#        - src/lstm/network.h                   (add NT_MIXTURE_OF_EXPERTS)
#        - src/lstm/network.cpp                 (#include + kTypeNames +
#                                                CreateFromFile factory case)
#        - src/training/common/networkbuilder.h (declare ParseMoE)
#        - src/training/common/networkbuilder.cpp
#                                               (#include + 'X' dispatch +
#                                                ParseMoE definition)
#      No CMakeLists.txt patch is needed — moe.cpp is picked up by the
#      existing src/lstm/*.cpp glob in the root CMakeLists.
#   5. Builds Tesseract and its training tools.
#   6. Installs into $INSTALL_PREFIX so the system tesseract is unaffected.
#
# Usage:
#   bash build_moe_tesseract.sh
#   # without root: install into your home directory, dependencies already present
#   SKIP_APT=1 INSTALL_PREFIX="$HOME/tesseract-moe" bash build_moe_tesseract.sh
#   export MOE_LSTMTRAINING=/usr/local/tesseract-moe/bin/lstmtraining
#   python 03_train_model_b.py --benchmark synth_printed
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOE_SOURCE_DIR="$SCRIPT_DIR/tesseract"

INSTALL_PREFIX="${INSTALL_PREFIX:-/usr/local/tesseract-moe}"
BUILD_DIR="${BUILD_DIR:-$HOME/tesseract_moe_build}"
TESS_TAG="${TESS_TAG:-5.3.4}"

SUDO=""
[ "$(id -u)" != "0" ] && SUDO="sudo"
SKIP_APT="${SKIP_APT:-0}"

echo "======================================================"
echo "  BUILD: MoE-patched Tesseract ${TESS_TAG} training tools"
echo "  OS:    $(lsb_release -ds 2>/dev/null || uname -sr)"
echo "  CPUs:  $(nproc)"
echo "  From:  ${MOE_SOURCE_DIR}"
echo "  Build: ${BUILD_DIR}"
echo "  To:    ${INSTALL_PREFIX}"
echo "======================================================"

# ── 1. Dependencies ──────────────────────────────────────
echo ""
echo "[1/6] Installing build dependencies..."
if [ "${SKIP_APT}" = "1" ]; then
    echo "  Skipped (SKIP_APT=1)."
else
${SUDO} apt-get update \
    -o Dir::Etc::sourcelist="sources.list" \
    -o Dir::Etc::sourcelistd="" \
    -o APT::Get::List-Cleanup="0" 2>&1 | tail -3 || true
${SUDO} apt-get install -y \
    automake g++ git libtool make pkg-config cmake \
    libleptonica-dev libpango1.0-dev libcairo2-dev libicu-dev \
    2>&1 | grep -E "Setting up|already installed|^E:" || true
for pkg in cmake g++ libleptonica-dev libpango1.0-dev libicu-dev; do
    dpkg -s "$pkg" 2>/dev/null | grep -q "Status: install ok" || \
        { echo "ERROR: $pkg missing. Run: apt-get install -y $pkg"; exit 1; }
done
echo "  All dependencies installed."
fi

# ── 2. Clone Tesseract (pinned to a known-good tag) ─────
echo ""
echo "[2/6] Cloning tesseract @ ${TESS_TAG}..."
mkdir -p "${BUILD_DIR}"
TESS_SRC="${BUILD_DIR}/tesseract"
if [ ! -d "${TESS_SRC}/.git" ]; then
    git clone --depth=1 --branch "${TESS_TAG}" \
        https://github.com/tesseract-ocr/tesseract.git \
        "${TESS_SRC}"
else
    echo "  Already cloned at ${TESS_SRC}."
    actual_tag="$(git -C "${TESS_SRC}" describe --tags --exact-match 2>/dev/null || echo unknown)"
    if [ "${actual_tag}" != "${TESS_TAG}" ]; then
        echo "  WARNING: existing checkout is at '${actual_tag}', not '${TESS_TAG}'."
        echo "           Delete ${TESS_SRC} and re-run if you want a clean checkout."
    fi
fi
cd "${TESS_SRC}"

# ── 3. Drop moe.h / moe.cpp into src/lstm ───────────────
echo ""
echo "[3/6] Installing MoE source files into src/lstm/..."
for f in moe.h moe.cpp; do
    if [ ! -f "${MOE_SOURCE_DIR}/${f}" ]; then
        echo "ERROR: ${MOE_SOURCE_DIR}/${f} not found. Cannot install."
        exit 1
    fi
    cp "${MOE_SOURCE_DIR}/${f}" "src/lstm/${f}"
    echo "  src/lstm/${f}  <-  ${MOE_SOURCE_DIR}/${f}"
done

# ── 4. Apply idempotent text patches ────────────────────
echo ""
echo "[4/6] Patching tesseract source..."
python3 - <<'PYEOF'
import os
import sys

def patch_file(path, sentinel, anchor, replacement, label):
    """Idempotent text patch.

    If `sentinel` is already in the file, no-op. Else require exactly one
    occurrence of `anchor` and replace it with `replacement`.
    """
    if not os.path.exists(path):
        sys.exit(f"PATCH ERROR: {path} does not exist")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if sentinel in src:
        print(f"  {label:<40} already patched")
        return
    count = src.count(anchor)
    if count == 0:
        sys.exit(
            f"PATCH ERROR: anchor not found in {path}\n"
            f"  Looking for:\n{anchor!r}\n"
            f"  This script is pinned to tesseract 5.3.4. If you changed "
            f"TESS_TAG, the anchors may need updating."
        )
    if count > 1:
        sys.exit(
            f"PATCH ERROR: anchor found {count} times in {path} "
            f"(expected exactly 1)"
        )
    src = src.replace(anchor, replacement, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"  {label:<40} patched")


# ─── A. src/lstm/network.h ─────────────────────────────────────────────────
# Add NT_MIXTURE_OF_EXPERTS to the NetworkType enum, between NT_TENSORFLOW
# and the trailing NT_COUNT sentinel.
patch_file(
    "src/lstm/network.h",
    sentinel="NT_MIXTURE_OF_EXPERTS",
    anchor=(
        "  NT_TENSORFLOW,\n"
        "\n"
        "  NT_COUNT // Array size."
    ),
    replacement=(
        "  NT_TENSORFLOW,\n"
        "  NT_MIXTURE_OF_EXPERTS,\n"
        "\n"
        "  NT_COUNT // Array size."
    ),
    label="src/lstm/network.h enum",
)

# ─── B1. src/lstm/network.cpp #include ─────────────────────────────────────
patch_file(
    "src/lstm/network.cpp",
    sentinel='#include "moe.h"',
    anchor=(
        '#include "series.h"\n'
        '#include "statistc.h"'
    ),
    replacement=(
        '#include "series.h"\n'
        '#include "moe.h"\n'
        '#include "statistc.h"'
    ),
    label="src/lstm/network.cpp include",
)

# ─── B2. src/lstm/network.cpp kTypeNames append ────────────────────────────
patch_file(
    "src/lstm/network.cpp",
    sentinel='"MixtureOfExperts"',
    anchor=(
        '    "TensorFlow",\n'
        "};"
    ),
    replacement=(
        '    "TensorFlow",\n'
        '    "MixtureOfExperts",\n'
        "};"
    ),
    label="src/lstm/network.cpp kTypeNames",
)

# ─── B3. src/lstm/network.cpp CreateFromFile case ──────────────────────────
patch_file(
    "src/lstm/network.cpp",
    sentinel="case NT_MIXTURE_OF_EXPERTS:",
    anchor=(
        "    case NT_SERIES:\n"
        "      network = new Series(name);\n"
        "      break;\n"
        "    case NT_TENSORFLOW:"
    ),
    replacement=(
        "    case NT_SERIES:\n"
        "      network = new Series(name);\n"
        "      break;\n"
        "    case NT_MIXTURE_OF_EXPERTS:\n"
        "      // Placeholder sizes; the real ones are read by\n"
        "      // MixtureOfExperts::DeSerialize.\n"
        "      network = new MixtureOfExperts(name, ni, 1, 1, 1);\n"
        "      break;\n"
        "    case NT_TENSORFLOW:"
    ),
    label="src/lstm/network.cpp factory",
)

# ─── C. src/training/common/networkbuilder.h declare ParseMoE ─────────────
patch_file(
    "src/training/common/networkbuilder.h",
    sentinel="ParseMoE",
    anchor="Network *ParseOutput(const StaticShape &input_shape, const char **str);",
    replacement=(
        "Network *ParseOutput(const StaticShape &input_shape, const char **str);\n"
        "  Network *ParseMoE(const StaticShape &input_shape, const char **str);"
    ),
    label="src/training/common/networkbuilder.h",
)

# ─── D1. src/training/common/networkbuilder.cpp #include ──────────────────
patch_file(
    "src/training/common/networkbuilder.cpp",
    sentinel='#include "moe.h"',
    anchor='#include "networkbuilder.h"',
    replacement=(
        '#include "networkbuilder.h"\n'
        '#include "moe.h"'
    ),
    label="src/training/common/networkbuilder.cpp include",
)

# ─── D2. src/training/common/networkbuilder.cpp BuildFromString dispatch ──
patch_file(
    "src/training/common/networkbuilder.cpp",
    sentinel="case 'X':",
    anchor=(
        "    case 'O':\n"
        "      return ParseOutput(input_shape, str);\n"
        "    default:"
    ),
    replacement=(
        "    case 'O':\n"
        "      return ParseOutput(input_shape, str);\n"
        "    case 'X':\n"
        "      return ParseMoE(input_shape, str);\n"
        "    default:"
    ),
    label="src/training/common/networkbuilder.cpp dispatch",
)

# ─── D3. src/training/common/networkbuilder.cpp ParseMoE definition ───────
# Append the function body just before the final `}  // namespace tesseract`.
NB_CPP = "src/training/common/networkbuilder.cpp"
with open(NB_CPP, "r", encoding="utf-8") as f:
    body = f.read()
if "NetworkBuilder::ParseMoE" in body and "top_k" not in body:
    sys.exit("PATCH ERROR: this checkout has the old MoE parser. "
             "Delete BUILD_DIR and run the script again.")
if "NetworkBuilder::ParseMoE" not in body:
    parse_moe = """
// MoE: parses Xe<K>,<d>,<dff>[,<k>] and returns a MixtureOfExperts.
Network *NetworkBuilder::ParseMoE(const StaticShape &input_shape,
                                  const char **str) {
  if ((*str)[0] != 'X' || (*str)[1] != 'e') {
    tprintf("MoE: expected 'Xe' at start of spec\\n");
    return nullptr;
  }
  *str += 2;
  char *end = nullptr;
  int values[4] = {0, 0, 0, 1};  // K, d, dff, top_k
  for (int i = 0; i < 4; ++i) {
    if (i > 0) {
      if (**str != ',') {
        if (i == 3) {
          break;  // top_k is optional
        }
        tprintf("MoE: expected Xe<K>,<d>,<dff>[,<k>]\\n");
        return nullptr;
      }
      ++(*str);
    }
    values[i] = static_cast<int>(strtol(*str, &end, 10));
    *str = end;
  }
  const int K = values[0], d = values[1], dff = values[2], top_k = values[3];
  if (K <= 0 || dff <= 0 || top_k <= 0 || top_k > K) {
    tprintf("MoE: invalid spec K=%d dff=%d top_k=%d\\n", K, dff, top_k);
    return nullptr;
  }
  if (d != input_shape.depth()) {
    tprintf("MoE: declared d=%d but the input depth is %d\\n", d,
            input_shape.depth());
    return nullptr;
  }
  return new MixtureOfExperts("MoE-" + std::to_string(K), d, K, dff, top_k);
}

"""
    closer_variants = [
        "}  // namespace tesseract\n",
        "} // namespace tesseract\n",
        "}  // namespace tesseract",
        "} // namespace tesseract",
    ]
    inserted = False
    for closer in closer_variants:
        idx = body.rfind(closer)
        if idx != -1:
            body = body[:idx] + parse_moe + body[idx:]
            inserted = True
            break
    if not inserted:
        sys.exit("PATCH ERROR: could not find namespace close in networkbuilder.cpp")
    with open(NB_CPP, "w", encoding="utf-8") as f:
        f.write(body)
    print("  src/training/common/networkbuilder.cpp ParseMoE   patched")
else:
    print("  src/training/common/networkbuilder.cpp ParseMoE   already patched")
PYEOF

# ── 5. Configure and build Tesseract and its training tools ─────────────
echo ""
echo "[5/6] Configuring + building (this takes ~5-10 min on $(nproc) cores)..."
mkdir -p build
cd build
cmake .. \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TRAINING_TOOLS=ON \
    -DDISABLED_LEGACY_ENGINE=OFF \
    -DFAST_FLOAT=OFF \
    2>&1 | tail -5

# Build all targets required by the CMake install rules.
cmake --build . --parallel "$(nproc)"

# ── 6. Install to isolated prefix ───────────────────────
echo ""
echo "[6/6] Installing to ${INSTALL_PREFIX}..."
# Use sudo only when the prefix is not writable.
if mkdir -p "${INSTALL_PREFIX}" 2>/dev/null && [ -w "${INSTALL_PREFIX}" ]; then
    cmake --install .
else
    ${SUDO} cmake --install .
fi

# The patched tools look for data under TESSDATA_PREFIX. convert_dataset.py
# needs eng.traineddata there to write .lstmf files.
ENG="${MOE_SOURCE_DIR}/tessdata_best/eng.traineddata"
TESSDATA_DIR="${INSTALL_PREFIX}/share/tessdata"
if [ -f "${ENG}" ]; then
    if [ -w "${TESSDATA_DIR}" ]; then
        cp "${ENG}" "${TESSDATA_DIR}/"
    else
        ${SUDO} cp "${ENG}" "${TESSDATA_DIR}/"
    fi
else
    echo "  NOTE: ${ENG} not found; clone tessdata_best before converting data."
fi

# ── Verify ───────────────────────────────────────────────
echo ""
echo "======================================================"
if [ -x "${INSTALL_PREFIX}/bin/tesseract" ] &&
   [ -x "${INSTALL_PREFIX}/bin/lstmtraining" ] &&
   [ -x "${INSTALL_PREFIX}/bin/lstmeval" ]; then
    echo "  BUILD COMPLETE."
    echo ""
    echo "  Binary: ${INSTALL_PREFIX}/bin/lstmtraining"
    "${INSTALL_PREFIX}/bin/lstmtraining" --version 2>&1 | head -2
    echo ""
    echo "  Next steps:"
    echo "    export MOE_LSTMTRAINING=${INSTALL_PREFIX}/bin/lstmtraining"
    echo "    export TESSDATA_PREFIX=${TESSDATA_DIR}"
    echo "    export PATH=${INSTALL_PREFIX}/bin:\$PATH"
else
    echo "  BUILD FAILED — expected tesseract, lstmtraining, and lstmeval in ${INSTALL_PREFIX}/bin."
    echo "  Inspect the cmake/make output above; fix and re-run."
    exit 1
fi
echo "======================================================"
