from __future__ import annotations

from pathlib import Path

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import write_json  # noqa: E402
from banknlp.experiments.protocol import validate_cloud_preflight  # noqa: E402

PROTOCOL_PATH = Path("configs/reliability/protocol.yaml")
CONFIG_PATHS = [
    Path("configs/reliability/teacher.yaml"),
    Path("configs/reliability/lora_r8.yaml"),
    Path("configs/reliability/student.yaml"),
    Path("configs/reliability/student_kd.yaml"),
]
JOB_PATH = Path("jobs/sweep_t4.yaml")


def main() -> None:
    result = validate_cloud_preflight(PROTOCOL_PATH, CONFIG_PATHS, JOB_PATH)
    write_json("artifacts/cloud_preflight.json", result)
    print(
        "cloud_preflight=passed "
        f"protocol={result['protocol_version']} sha256={result['protocol_sha256']}"
    )


if __name__ == "__main__":
    main()
