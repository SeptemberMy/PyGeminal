"""Run the pygeminal test suite.

Usage (from the project root):
    python tests/run_tests.py                    # all tests in tests/
    python tests/run_tests.py pccd               # only tests/test_pccd.py
    python tests/run_tests.py core pccd detci    # several modules
    python tests/run_tests.py -k test_h4         # filter test names / methods

The script puts the project root on sys.path, so it also works without
``pip install -e .`` (PySCF is still required for the molecular tests).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", help="test modules (e.g. pccd, core)")
    parser.add_argument("-k", dest="keyword", default=None, help="only run tests matching this substring")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose test output")
    parser.add_argument("--list", action="store_true", help="list discovered test modules and exit")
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

    if args.keyword:
        filtered = unittest.TestSuite()
        for group in suite:
            for case in group:
                for test in case:
                    if args.keyword.lower() in test.id().lower():
                        filtered.addTest(test)
        suite = filtered

    verbosity = 2 if args.verbose else 1
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
