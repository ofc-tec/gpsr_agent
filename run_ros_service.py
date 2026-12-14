#!/usr/bin/python3
"""Start the GPSR ROS service with system Python and project-local dependencies."""

import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if not (root / "gpsr_agent").is_dir():
        package_share = Path(__file__).absolute().parents[2] / "share" / "gpsr_ros"
        root = Path((package_share / "checkout-path").read_text().strip())
    dependencies = root / ".ros-python-deps"
    if not dependencies.is_dir():
        raise SystemExit(
            "Install planner dependencies from the repository root with "
            "/usr/bin/python3 -m pip install --target .ros-python-deps "
            "./gpsr_agent 'langchain-openai>=1.7.2' 'Brotli>=1.2.0'"
        )
    sys.path[:0] = [str(root / "gpsr_agent"), str(dependencies)]

    from gpsr_agent.ros_service import main as run_service

    run_service()


if __name__ == "__main__":
    main()
