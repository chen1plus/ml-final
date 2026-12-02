# Shared env for this checkout: keep all caches inside the repo (sandbox has no write
# access to ~/.cache).
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.cache/uvpython}"
export TMPDIR="${TMPDIR:-$PWD/.cache/tmp}"
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export PY="$PWD/.venv/bin/python"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$HF_HOME"
