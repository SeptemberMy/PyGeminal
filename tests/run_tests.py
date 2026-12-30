"""Run the PyGeminal test suite with per-test status and a final summary.

Usage (from the project root):
    python tests/run_tests.py                    # all tests in tests/
    python tests/run_tests.py pccd               # only tests/test_pccd.py
    python tests/run_tests.py core pccd detci    # several modules
    python tests/run_tests.py -k test_h4         # filter test names / methods

Each test is run individually so its PASS/FAIL status, run time and any
printed result/comparison lines are reported.  The final summary lists the
number of passed/failed/errored/skipped tests and the names of failures.

The script puts the project root on sys.path, so it also works without
``pip install -e .`` (PySCF is still required for the molecular tests).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import pathlib
import sys
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _resolve_patterns(names):
    """Map user-supplied names (e.g. 'pccd', 'test_core') to test patterns."""
    if not names:
        return ["test_*.py"]
    patterns = []
    for name in names:
        stem = pathlib.Path(name).name
        if stem.endswith(".py"):
            patterns.append(stem)
        elif stem.startswith("test_"):
            patterns.append(stem + ".py")
        else:
            patterns.append("test_%s.py" % stem)
    return patterns


def _iter_tests(suite):
    """Yield individual TestCase objects from a (possibly nested) suite."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


def _run_single(test):
    """Run one test with captured stdout/stderr; return (result, output, time)."""
    single = unittest.TestSuite([test])
    result = unittest.TestResult()
    buffer = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        single.run(result)
    elapsed = time.perf_counter() - t0
    return result, buffer.getvalue(), elapsed


def _classify(result):
    """Return (status, detail) for a completed unittest.TestResult."""
    if result.skipped:
        return "SKIP", result.skipped[0][1]
    if result.failures:
        return "FAIL", result.failures[0][1]
    if result.errors:
        return "ERROR", result.errors[0][1]
    if getattr(result, "unexpectedSuccesses", None):
        return "FAIL", "unexpected success"
    return "PASS", ""


def _print_output(output):
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    for line in lines:
        print("      | " + line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", help="test modules (e.g. pccd, core)")
    parser.add_argument("-k", dest="keyword", default=None,
                        help="only run tests matching this substring")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="accepted for compatibility (per-test output is always shown)")
    parser.add_argument("--list", action="store_true",
                        help="list discovered test modules and exit")
    args = parser.parse_args(argv)

    patterns = _resolve_patterns(args.modules)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for pattern in patterns:
        matched = sorted(TESTS_DIR.glob(pattern))
        if not matched:
            print("No test file matches %r in %s" % (pattern, TESTS_DIR))
            return 2
        if args.list:
            for path in matched:
                print(path.relative_to(ROOT))
            continue
        for path in matched:
            sub = loader.discover(
                start_dir=str(TESTS_DIR),
                pattern=path.name,
                top_level_dir=str(TESTS_DIR),
            )
            suite.addTests(sub)

    if args.list:
        return 0

    tests = list(_iter_tests(suite))
    if args.keyword:
        tests = [t for t in tests if args.keyword.lower() in t.id().lower()]

    if not tests:
        print("No tests selected.")
        return 2

    records = []
    total_start = time.perf_counter()
    n_total = len(tests)
    for idx, test in enumerate(tests, 1):
        result, output, elapsed = _run_single(test)
        status, detail = _classify(result)
        test_id = test.id()
        print("[%2d/%2d] %-5s  %s  (%.3f s)"
              % (idx, n_total, status, test_id, elapsed))
        _print_output(output)
        if status in ("FAIL", "ERROR") and detail:
            print("      Traceback:")
            for line in detail.rstrip().splitlines():
                print("      | " + line)
        records.append({
            "id": test_id,
            "status": status,
            "detail": detail,
            "elapsed": elapsed,
        })

    total_elapsed = time.perf_counter() - total_start
    n_pass = sum(1 for r in records if r["status"] == "PASS")
    n_fail = sum(1 for r in records if r["status"] == "FAIL")
    n_error = sum(1 for r in records if r["status"] == "ERROR")
    n_skip = sum(1 for r in records if r["status"] == "SKIP")
    bad = [r for r in records if r["status"] in ("FAIL", "ERROR")]

    print("\n" + "=" * 78)
    print("Test summary: %d total, %d passed, %d failed, %d errors, %d skipped"
          % (n_total, n_pass, n_fail, n_error, n_skip))
    print("Total time: %.3f s" % total_elapsed)
    if bad:
        print("Failed/errored tests:")
        for rec in bad:
            last = rec["detail"].strip().splitlines()[-1] if rec["detail"].strip() else ""
            print("  - %s [%s] %s" % (rec["id"], rec["status"], last))
        print("Result: FAILED")
        return 1
    print("Result: ALL TESTS PASSED (%d/%d)" % (n_pass, n_total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
