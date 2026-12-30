"""Run all PyGeminal example scripts and summarize their main results.

Usage (from the project root):
    python examples/run_examples.py                 # run all examples
    python examples/run_examples.py h2_pccd         # one example (name or file)
    python examples/run_examples.py h2_apig lih_ssg # several examples
    python examples/run_examples.py -k pccd         # filter by filename substring
    python examples/run_examples.py --list          # list examples and exit
    python examples/run_examples.py -v              # also show full output

Each example is executed in a separate Python process (with the project root
added to PYTHONPATH), so the examples work without an editable install.  For
each example the script prints PASS/FAIL, elapsed wall time and the main
result lines (energies, convergence flags, lowering, total wall time).  A
final summary lists how many examples ran/passed/failed/skipped and the names
of any failures.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"
GAMESS_FIXTURE = ROOT / "tests" / "data" / "gamess_h2_sto3g.dat"

# Examples that need a command-line argument beyond their own defaults.
DEFAULT_ARGS = {
    "h2dimer_gamess_dat.py": [str(GAMESS_FIXTURE)],
}

# Patterns used to pick the main result/summary lines from example output.
_RESULT_PATTERNS = re.compile(
    r"^\[PyGeminal\]"
    r"|^\[pyscf\]"
    r"|^\[gamess\]"
    r"|RHF energy"
    r"|\bnao\s*="
    r"|\bnelec\b"
    r"|Active space"
    r"|pCCD|VpCCD|APIG|APSG|GVB-pp|\bSSG\b|DOCI|\bOO-"
    r"|lowering"
    r"|Total wall time"
    r"|converged\s*[=:]"
    r"|orbital-optimized converged"
    r"|Final amplitudes"
    r"|1-RDM"
    r"|E\(CI\)|E_CI|E\(HF det\)|E_SCF|E_CSF"
    r"|lowest\s*=|lowest determinant|CSF-basis"
    r"|moves\s*=|subspaces\s*=|max\|t\|"
    r"|natural orbital occupations"
    r"|e_tot=",
    re.IGNORECASE,
)


def _list_examples():
    return sorted(
        p for p in EXAMPLES_DIR.glob("*.py") if p.name != pathlib.Path(__file__).name
    )


def _resolve_examples(names):
    available = _list_examples()
    if not names:
        return available
    selected = []
    for name in names:
        stem = pathlib.Path(name).stem
        matches = [p for p in available if p.stem == stem or p.name == name]
        if not matches:
            print("Unknown example: %s" % name)
            return None
        selected.extend(matches)
    return selected


def _extract_results(output, verbose=False):
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    if verbose:
        return lines
    picked = [line for line in lines if _RESULT_PATTERNS.search(line)]
    if picked:
        return picked
    return lines[-5:]


def _run_example(path, timeout=None):
    cmd = [sys.executable, str(path)] + list(DEFAULT_ARGS.get(path.name, []))
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    t0 = time.perf_counter()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=(float(timeout) if timeout else None),
        )
        elapsed = time.perf_counter() - t0
        output = (completed.stdout or "") + "\n" + (completed.stderr or "")
        failed_traceback = "Traceback (most recent call last)" in output
        ok = completed.returncode == 0 and not failed_traceback
        return ("PASS" if ok else "FAIL"), completed.returncode, output, elapsed
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        output = ""
        if exc.stdout:
            output += exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout
        if exc.stderr:
            output += "\n" + (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else exc.stderr)
        return "TIMEOUT", None, output, elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", nargs="*", help="example name(s) or file(s)")
    parser.add_argument("-k", dest="keyword", default=None,
                        help="only run examples whose filename contains this substring")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print the complete captured output of each example")
    parser.add_argument("--list", action="store_true",
                        help="list examples and exit")
    parser.add_argument("--timeout", type=float, default=0.0,
                        help="optional per-example timeout in seconds (0 = none)")
    args = parser.parse_args(argv)

    selected = _resolve_examples(args.examples)
    if selected is None:
        return 2
    if args.keyword:
        selected = [p for p in selected if args.keyword.lower() in p.name.lower()]
    if args.list:
        for path in selected:
            print(path.relative_to(ROOT))
        return 0
    if not selected:
        print("No examples selected.")
        return 2

    records = []
    total_start = time.perf_counter()
    n_total = len(selected)
    for idx, path in enumerate(selected, 1):
        status, rc, output, elapsed = _run_example(path, timeout=args.timeout)
        rel = path.relative_to(ROOT)
        rc_text = "" if rc is None else "  rc=%s" % rc
        print("[%2d/%2d] %-5s  %s  (%.3f s)%s"
              % (idx, n_total, status, rel.as_posix(), elapsed, rc_text))
        for line in _extract_results(output, verbose=args.verbose):
            print("      | " + line)
        if status in ("FAIL", "TIMEOUT"):
            tail = [l for l in output.splitlines() if l.strip()][-15:]
            if tail:
                print("      --- last output lines ---")
                for line in tail:
                    print("      | " + line)
        records.append({
            "name": path.name,
            "status": status,
            "elapsed": elapsed,
            "returncode": rc,
        })

    total_elapsed = time.perf_counter() - total_start
    n_pass = sum(1 for r in records if r["status"] == "PASS")
    n_fail = sum(1 for r in records if r["status"] in ("FAIL", "TIMEOUT"))
    bad = [r for r in records if r["status"] in ("FAIL", "TIMEOUT")]

    print("\n" + "=" * 78)
    print("Example summary: %d total, %d passed, %d failed, 0 skipped"
          % (n_total, n_pass, n_fail))
    print("Total time: %.3f s" % total_elapsed)
    if bad:
        print("Failed examples:")
        for rec in bad:
            print("  - %s [%s] rc=%s" % (rec["name"], rec["status"], rec["returncode"]))
        print("Result: FAILED")
        return 1
    print("Result: ALL EXAMPLES PASSED (%d/%d)" % (n_pass, n_total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
