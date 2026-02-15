#!/usr/bin/env bash
# validate.sh — Run mechanical checks on changed files.
# Usage: ./validate.sh [file1] [file2] ...
# If no files given, auto-detects changed files from the current PR branch.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

# --- Determine files to check ---
if [ $# -gt 0 ]; then
    FILES=("$@")
else
    BASE_BRANCH="${BASE_BRANCH:-main}"
    mapfile -t FILES < <(git diff --name-only "$BASE_BRANCH"...HEAD 2>/dev/null || git diff --name-only HEAD~1)
fi

if [ ${#FILES[@]} -eq 0 ]; then
    echo "No changed files detected."
    exit 0
fi

echo "=== Files to validate ==="
printf '  %s\n' "${FILES[@]}"
echo ""

ERRORS=0

# --- Python checks ---
PY_FILES=()
for f in "${FILES[@]}"; do
    [[ "$f" == *.py ]] && [ -f "$f" ] && PY_FILES+=("$f")
done

if [ ${#PY_FILES[@]} -gt 0 ]; then
    echo "=== Python: Syntax Check ==="
    for f in "${PY_FILES[@]}"; do
        if python3 -c "import ast; ast.parse(open('$f').read())" 2>&1; then
            echo "  OK: $f"
        else
            echo "  FAIL: $f"
            ERRORS=$((ERRORS + 1))
        fi
    done
    echo ""

    echo "=== Python: Lint (ruff) ==="
    if command -v ruff &>/dev/null; then
        ruff check "${PY_FILES[@]}" --no-fix 2>&1 || ERRORS=$((ERRORS + 1))
    else
        echo "  ruff not installed, skipping. Install with: pip install ruff"
    fi
    echo ""

    echo "=== Python: Type Check (mypy) ==="
    if command -v mypy &>/dev/null; then
        mypy "${PY_FILES[@]}" --ignore-missing-imports --no-error-summary 2>&1 || ERRORS=$((ERRORS + 1))
    else
        echo "  mypy not installed, skipping. Install with: pip install mypy"
    fi
    echo ""

    echo "=== Python: Import Check ==="
    for f in "${PY_FILES[@]}"; do
        # Try importing the module to catch missing deps
        MODULE=$(echo "$f" | sed 's|/|.|g' | sed 's|\.py$||')
        if python3 -c "import importlib; importlib.import_module('$MODULE')" 2>&1; then
            echo "  OK: $f"
        else
            echo "  WARN: $f (import failed — may need virtualenv or deps)"
        fi
    done
    echo ""
fi

# --- JavaScript/TypeScript checks ---
JS_FILES=()
for f in "${FILES[@]}"; do
    [[ "$f" == *.js || "$f" == *.ts || "$f" == *.jsx || "$f" == *.tsx ]] && [ -f "$f" ] && JS_FILES+=("$f")
done

if [ ${#JS_FILES[@]} -gt 0 ]; then
    echo "=== JS/TS: Lint (eslint) ==="
    if command -v npx &>/dev/null && [ -f "node_modules/.bin/eslint" ]; then
        npx eslint "${JS_FILES[@]}" 2>&1 || ERRORS=$((ERRORS + 1))
    else
        echo "  eslint not available, skipping."
    fi
    echo ""

    echo "=== JS/TS: Type Check (tsc) ==="
    if [ -f "tsconfig.json" ] && command -v npx &>/dev/null; then
        npx tsc --noEmit 2>&1 || ERRORS=$((ERRORS + 1))
    else
        echo "  TypeScript not configured, skipping."
    fi
    echo ""
fi

# --- General checks ---
echo "=== General: Large Files ==="
for f in "${FILES[@]}"; do
    [ -f "$f" ] || continue
    SIZE=$(wc -c < "$f")
    if [ "$SIZE" -gt 1048576 ]; then
        echo "  WARNING: $f is $(( SIZE / 1024 ))KB — consider if this should be committed"
    fi
done
echo ""

echo "=== General: Secrets Scan ==="
for f in "${FILES[@]}"; do
    [ -f "$f" ] || continue
    if grep -nEi '(api_key|api_secret|password|secret_key|private_key|access_token)\s*[:=]\s*["\x27][^"\x27]{8,}' "$f" 2>/dev/null; then
        echo "  POTENTIAL SECRET in $f — verify this is not a real credential"
        ERRORS=$((ERRORS + 1))
    fi
done
echo ""

echo "=== General: Conflict Markers ==="
for f in "${FILES[@]}"; do
    [ -f "$f" ] || continue
    if grep -n '^[<>=]\{7\}' "$f" 2>/dev/null; then
        echo "  MERGE CONFLICT MARKERS in $f"
        ERRORS=$((ERRORS + 1))
    fi
done
echo ""

# --- Tests ---
echo "=== Tests ==="
if [ -f "pytest.ini" ] || [ -f "setup.cfg" ] || [ -d "tests" ]; then
    if command -v pytest &>/dev/null; then
        pytest --tb=short -q 2>&1 || ERRORS=$((ERRORS + 1))
    else
        echo "  pytest not installed, skipping."
    fi
elif [ -f "package.json" ] && grep -q '"test"' package.json 2>/dev/null; then
    npm test 2>&1 || ERRORS=$((ERRORS + 1))
else
    echo "  No test runner detected, skipping."
fi
echo ""

# --- Summary ---
echo "==============================="
if [ "$ERRORS" -gt 0 ]; then
    echo "VALIDATION FAILED: $ERRORS issue(s) found"
    exit 1
else
    echo "VALIDATION PASSED: All checks clean"
    exit 0
fi
