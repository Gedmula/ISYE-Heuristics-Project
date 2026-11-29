"""Run every test without pytest:  python -m tests.run_all   (from the code/ folder)"""
import importlib
import inspect
import sys
import time

MODULES = ["tests.test_decoder", "tests.test_pruning", "tests.test_abac"]

if __name__ == "__main__":
    failed = passed = 0
    for name in MODULES:
        mod = importlib.import_module(name)
        for fname, fn in inspect.getmembers(mod, inspect.isfunction):
            if fname.startswith("test_"):
                t = time.time()
                try:
                    fn()
                    passed += 1
                    print(f"PASS {name}.{fname} ({time.time() - t:.1f}s)")
                except AssertionError as e:
                    failed += 1
                    print(f"FAIL {name}.{fname}: {e!r}")
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
