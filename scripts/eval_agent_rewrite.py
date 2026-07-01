"""Evaluate agent rewrite accuracy on holdout set.

For each holdout file:
  1. Generate DSL via skeleton (or agent runtime if wired up)
  2. Run flagdsl.check()
  3. Record: verifier pass rate, rule violations, semantic accuracy

Usage:
    python scripts/eval_agent_rewrite.py

Reports JSON summary.
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
HOLDOUT_DIR = REPO_ROOT / "tests" / "fixtures" / "holdout"
OUTPUT_DIR = REPO_ROOT / "tests" / "fixtures" / "holdout_dsl"
SCRIPTS = REPO_ROOT / "scripts"

# Add repo root to path
sys.path.insert(0, str(REPO_ROOT))

from flagdsl import check
from scripts.dsl_skeleton import generate


def run_skeleton_agent(orig_path: Path) -> Path:
    """Use scripts/dsl_skeleton.py to auto-generate DSL.
    Replace this with real agent runtime invocation in production."""
    dsl_path = OUTPUT_DIR / (orig_path.stem + ".flagdsl.py")
    dsl_path.write_text(generate(str(orig_path)))
    return dsl_path


def evaluate():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for orig in sorted(HOLDOUT_DIR.glob("*.py")):
        try:
            dsl = run_skeleton_agent(orig)
            result = check(str(orig), str(dsl))
            results.append({
                "file": orig.name,
                "dsl_path": str(dsl.relative_to(REPO_ROOT)),
                "verifier_passed": len(result.verifier_failures) == 0,
                "is_clean": result.is_clean(),
                "errors": len(result.errors),
                "warnings": len(result.warnings),
                "violations": [
                    {"rule_id": v.rule_id, "severity": v.severity.name,
                     "line": v.line, "message": v.message[:80]}
                    for v in result.violations[:5]
                ],
            })
        except Exception as e:
            results.append({
                "file": orig.name,
                "error": f"{type(e).__name__}: {str(e)[:100]}",
            })

    print(json.dumps({"results": results}, indent=2))

    # Summary
    total = len(results)
    passed = sum(1 for r in results if r.get("is_clean"))
    verifier_failed = sum(1 for r in results if not r.get("verifier_passed", True))
    print(f"\n=== Summary ===")
    print(f"Total: {total}")
    print(f"Clean (is_clean=True): {passed}/{total} ({100*passed//max(total,1)}%)")
    print(f"Verifier failures: {verifier_failed}/{total}")
    if passed < total:
        print("\nFailures:")
        for r in results:
            if not r.get("is_clean"):
                print(f"  - {r['file']}: {r.get('errors', '?')} err / {r.get('warnings', '?')} warn")


if __name__ == "__main__":
    evaluate()
