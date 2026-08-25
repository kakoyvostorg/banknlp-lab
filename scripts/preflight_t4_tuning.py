from __future__ import annotations

from pathlib import Path

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import write_json  # noqa: E402
from scripts.preflight_t4_recovery_archive import main as verify_archive  # noqa: E402
from scripts.run_t4_tuning import validate_tuning_inputs  # noqa: E402


def main() -> None:
    archive = Path("artifacts/reliability_t4_resume.tar.gz")
    archive_report = verify_archive(archive, Path("artifacts/recovery_archive_preflight.json"))
    report = {
        **validate_tuning_inputs(),
        "archive_sha256": archive_report["archive_sha256"],
        "reusable_stages": archive_report["stages"],
    }
    write_json("artifacts/tuning_preflight.json", report)
    print(
        f"tuning_preflight={report['status']} "
        f"archive_sha256={report['archive_sha256']}"
    )


if __name__ == "__main__":
    main()

