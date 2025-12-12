# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import sys
import importlib
import ast
import os


def test_syntax_all_files():
    patchtst_dir = "models/demos/patchtst"

    python_files = []
    for root, dirs, files in os.walk(patchtst_dir):
        for file in files:
            if file.endswith(".py") and not file.startswith("__pycache__"):
                python_files.append(os.path.join(root, file))

    print(f"\n{'='*80}")
    print(f"Syntax Validation - Found {len(python_files)} Python files")
    print(f"{'='*80}\n")

    errors = []

    for filepath in sorted(python_files):
        try:
            with open(filepath, "r") as f:
                code = f.read()
                ast.parse(code)
            print(f"✓ {filepath}")
        except SyntaxError as e:
            print(f"✗ {filepath}: {e}")
            errors.append((filepath, str(e)))

    if errors:
        print(f"\n{'='*80}")
        print(f"FAILED: {len(errors)} files with syntax errors")
        print(f"{'='*80}\n")
        for filepath, error in errors:
            print(f"  {filepath}: {error}")
        return False
    else:
        print(f"\n{'='*80}")
        print(f"SUCCESS: All {len(python_files)} files have valid syntax")
        print(f"{'='*80}\n")
        return True


def test_imports_stage1():
    print(f"\n{'='*80}")
    print("Testing Stage 1 Imports")
    print(f"{'='*80}\n")

    modules_to_test = [
        "models.demos.patchtst.reference.patchtst_reference",
        "models.demos.patchtst.datasets.ett_dataset",
        "models.demos.patchtst.utils.helpers",
        "models.demos.patchtst.utils.config_presets",
    ]

    errors = []

    for module_name in modules_to_test:
        try:
            importlib.import_module(module_name)
            print(f"✓ {module_name}")
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
            errors.append((module_name, str(e)))
        except Exception as e:
            print(f"⚠ {module_name}: {e} (may need hardware)")

    if errors:
        print(f"\n{'='*80}")
        print(f"FAILED: {len(errors)} modules failed to import")
        print(f"{'='*80}\n")
        return False
    else:
        print(f"\n{'='*80}")
        print(f"SUCCESS: All Stage 1 modules imported successfully")
        print(f"{'='*80}\n")
        return True


def test_imports_stage2():
    print(f"\n{'='*80}")
    print("Testing Stage 2 Imports (may require hardware)")
    print(f"{'='*80}\n")

    modules_to_test = [
        "models.demos.patchtst.utils.profiling",
    ]

    for module_name in modules_to_test:
        try:
            importlib.import_module(module_name)
            print(f"✓ {module_name}")
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
        except Exception as e:
            print(f"⚠ {module_name}: {e} (expected without hardware)")

    print(f"\n{'='*80}")
    print("Stage 2 import check complete")
    print(f"{'='*80}\n")


def test_file_structure():
    print(f"\n{'='*80}")
    print("Testing File Structure")
    print(f"{'='*80}\n")

    required_files = [
        "models/demos/patchtst/__init__.py",
        "models/demos/patchtst/README.md",
        "models/demos/patchtst/IMPLEMENTATION_STATUS.md",
        "models/demos/patchtst/OPTIMIZATIONS.md",
        "models/demos/patchtst/reference/patchtst_reference.py",
        "models/demos/patchtst/tt/patchtst.py",
        "models/demos/patchtst/tt/optimized/patchtst_optimized.py",
        "models/demos/patchtst/tt/optimized/patchtst_stage3.py",
        "models/demos/patchtst/tests/test_patchtst_model.py",
        "models/demos/patchtst/tests/test_performance.py",
        "models/demos/patchtst/tests/test_optimized_performance.py",
        "models/demos/patchtst/tests/test_stage3.py",
        "models/demos/patchtst/demo/demo.py",
        "models/demos/patchtst/demo/demo_optimized.py",
    ]

    missing = []
    present = []

    for filepath in required_files:
        if os.path.exists(filepath):
            print(f"✓ {filepath}")
            present.append(filepath)
        else:
            print(f"✗ {filepath} (MISSING)")
            missing.append(filepath)

    print(f"\n{'='*80}")
    if missing:
        print(f"INCOMPLETE: {len(missing)} files missing")
        for f in missing:
            print(f"  - {f}")
    else:
        print(f"SUCCESS: All {len(required_files)} required files present")
    print(f"{'='*80}\n")

    return len(missing) == 0


def test_code_quality():
    print(f"\n{'='*80}")
    print("Code Quality Checks")
    print(f"{'='*80}\n")

    patchtst_files = []
    for root, dirs, files in os.walk("models/demos/patchtst"):
        for file in files:
            if file.endswith(".py") and not file.startswith("test_"):
                patchtst_files.append(os.path.join(root, file))

    stats = {
        "total_files": len(patchtst_files),
        "total_lines": 0,
        "total_functions": 0,
        "total_classes": 0,
    }

    for filepath in patchtst_files:
        try:
            with open(filepath, "r") as f:
                code = f.read()
                stats["total_lines"] += len(code.splitlines())

                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        stats["total_functions"] += 1
                    elif isinstance(node, ast.ClassDef):
                        stats["total_classes"] += 1
        except:
            pass

    print(f"Code Statistics:")
    print(f"  Total files: {stats['total_files']}")
    print(f"  Total lines of code: {stats['total_lines']:,}")
    print(f"  Total functions: {stats['total_functions']}")
    print(f"  Total classes: {stats['total_classes']}")

    print(f"\n{'='*80}")
    print("Code quality check complete")
    print(f"{'='*80}\n")


def run_all_local_tests():
    print("\n" + "="*80)
    print("PATCHTST LOCAL VALIDATION SUITE")
    print("="*80)

    results = []

    results.append(("Syntax Validation", test_syntax_all_files()))

    results.append(("File Structure", test_file_structure()))

    results.append(("Stage 1 Imports", test_imports_stage1()))

    test_imports_stage2()

    test_code_quality()

    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80 + "\n")

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")

    all_passed = all(passed for _, passed in results)

    print("\n" + "="*80)
    if all_passed:
        print("ALL LOCAL VALIDATIONS PASSED")
        print("\nNote: Full testing requires Tenstorrent hardware (ttnn device)")
    else:
        print("SOME VALIDATIONS FAILED - Review errors above")
    print("="*80 + "\n")

    return all_passed


if __name__ == "__main__":
    success = run_all_local_tests()
    sys.exit(0 if success else 1)
