
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
MODULES_DIR = PROJECT_ROOT / "modules"

MODULES = [
    "01_explore_data.py",
    "02_traffic_quality_refinement.py",
    "03_acbs_smote.py",
    "04_miras.py",
    "05_arpo.py",
    "06_st_tabtransformer.py",
    "07_hierarchical_detection.py",
    "08_adaptive_ensemble.py",
    "09_evaluate.py",
]


def run_module(module_name):
    module_path = MODULES_DIR / module_name

    if not module_path.exists():
        print(f"\nERROR: Module not found: {module_path}")
        return False

    print("\n" + "=" * 80)
    print(f"RUNNING: {module_name}")
    print("=" * 80)

    result = subprocess.run(
        [sys.executable, str(module_path)],
        cwd=str(PROJECT_ROOT)
    )

    if result.returncode != 0:
        print(f"\nFAILED: {module_name}")
        return False

    print(f"\nCOMPLETED: {module_name}")
    return True


def main():
    print("=" * 80)
    print("IoMT-SHIELD")
    print("Adaptive Optimization and Hierarchical Ensemble Learning")
    print("Intrusion Detection in IoMT Networks")
    print("=" * 80)

    print(f"\nPython executable: {sys.executable}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Total modules: {len(MODULES)}")

    for index, module_name in enumerate(MODULES, start=1):
        print(f"\nPIPELINE STEP {index}/{len(MODULES)}")

        if not run_module(module_name):
            print("\nPIPELINE STOPPED")
            print(f"Failed module: {module_name}")
            sys.exit(1)

    print("\n" + "=" * 80)
    print("IoMT-SHIELD PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nFinal evaluation results:")


if __name__ == "__main__":
    main()
