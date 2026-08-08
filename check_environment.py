import platform
import sys

def main() -> None:
    print("========== ENVIRONMENT CHECK ==========")
    print("Python version:", sys.version)
    print("Python executable:", sys.executable)
    print("Machine architecture:", platform.machine())

    expected_fragment = "/TET_VCM_POC/.venv/bin/python"

    if expected_fragment in sys.executable:
        print("Virtual environment: PASS")
    else:
        print("Virtual environment: FAIL")
        print("VS Code đang không sử dụng Python trong .venv.")


if __name__ == "__main__":
    main()