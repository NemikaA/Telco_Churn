"""Main orchestrator for CM2604 Telco Customer Churn Classification project."""

import io
import sys
from pathlib import Path

from eda import run_eda
from model_pipeline import run_modeling_and_ethics


class _TeeStream(io.TextIOBase):
    """Duplicate writes to both the original stdout and a log buffer."""

    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, text: str) -> int:
        self._primary.write(text)
        self._secondary.write(text)
        return len(text)

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()


def main() -> None:
    """Execute Task 1 EDA and Task 2/3 Modeling & Fairness Audit, saving run_summary.txt."""
    log_buffer = io.StringIO()
    original_stdout = sys.stdout
    sys.stdout = _TeeStream(original_stdout, log_buffer)
    try:
        run_eda()
        run_modeling_and_ethics()
    finally:
        sys.stdout = original_stdout

    summary_path = Path("run_summary.txt")
    summary_path.write_text(log_buffer.getvalue(), encoding="utf-8")
    print(f"\nFull run log saved to '{summary_path}'.")


if __name__ == "__main__":
    main()
