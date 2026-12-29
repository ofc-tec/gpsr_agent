# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=1.12,<2"]
# ///
"""Minimal stdio MCP bridge to Takeshi's existing GPSR planning service."""

import ast
import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("gpsr_ros")
EVALUATIONS = Path(__file__).resolve().parent / "gpsr_agent" / "evaluations.jsonl"
pending_reviews = {}


def decode_response(stdout: str) -> dict:
    """Decode the ROS CLI's response repr without executing any code."""
    _, marker, response = stdout.rpartition("\nresponse:\n")
    if not marker:
        raise ValueError("ROS CLI response marker not found")
    call = ast.parse(response.strip(), mode="eval").body
    if not isinstance(call, ast.Call) or call.args:
        raise ValueError("Unexpected ROS response representation")
    name = getattr(call.func, "attr", getattr(call.func, "id", None))
    if name != "PlanGpsr_Response":
        raise ValueError("Unexpected ROS response type")
    fields = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    if (type(fields.get("success")) is not bool
            or not isinstance(fields.get("plan_json"), str)
            or not isinstance(fields.get("error"), str)):
        raise ValueError("Unexpected PlanGpsr response fields")
    return fields


@mcp.tool()
def plan_gpsr(command: str) -> str:
    """Send one GPSR instruction to the running ROS planner, not the robot executor.

    Returns raw ROS output and a review ID for submit_feedback.
    Show the plan to the human and do not execute it or submit feedback
    before the human explicitly approves the verdict and feedback text.
    """
    if not command.strip():
        raise ValueError("A GPSR command is required.")

    # JSON is valid YAML, and passing argv directly avoids shell interpolation.
    request_yaml = json.dumps({"command": command}, ensure_ascii=False)
    setup_path = "/home/oscar/robotino_ros2_ws/install/setup.bash"
    cmd = f"source {setup_path} && ros2 service call /gpsr/plan robotino_interfaces/srv/PlanGpsr {shlex.quote(request_yaml)}"
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            executable="/bin/bash",
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ros2 not found. Launch OpenCode from a ROS-sourced terminal.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("No completed /gpsr/plan response within 120 seconds.") from exc

    if result.returncode:
        raise RuntimeError(
            f"ROS service call failed (exit {result.returncode}):\n"
            f"{result.stdout}{result.stderr}"
        )
    try:
        response = decode_response(result.stdout)
        raw_plan = response["plan_json"]
        if response["success"]:
            plan = json.loads(raw_plan)
            if not isinstance(plan, dict) or plan.get("command") != command.strip():
                raise ValueError("Returned plan does not match the instruction")
        else:
            # The service normally returns no plan when validation fails.
            try:
                plan = json.loads(raw_plan) if raw_plan else None
            except json.JSONDecodeError:
                plan = raw_plan
    except (ValueError, SyntaxError, TypeError) as exc:
        return result.stdout + f"\nFeedback unavailable: cannot decode ROS response ({exc})."

    review_id = f"evaluation_{uuid4().hex}"
    pending_reviews[review_id] = {
        "id": review_id,
        "instruction": command,
        "plan": plan,
        "validation": {
            "valid": response["success"],
            "errors": [response["error"]] if response["error"] else [],
        },
        "source": "ros_service",
        "ros_response": response,
    }
    return result.stdout + f"\nReview ID: {review_id}"


@mcp.tool()
def submit_feedback(
    review_id: str, accepted: bool, feedback: str, human_confirmed: bool
) -> str:
    """Save a human-reviewed evaluation for a plan_gpsr response.

    Ask the human to explicitly approve or reject the actual plan and the
    feedback text before calling. Never set human_confirmed from your own
    assessment. Rejected plans require substantive written feedback.
    This appends to evaluations.jsonl; it does not update knowledge or execute.
    """
    if not human_confirmed:
        raise ValueError("Explicit human confirmation is required.")
    if review_id not in pending_reviews:
        raise ValueError("Unknown or already saved review ID; use the ID from plan_gpsr.")
    feedback = feedback.strip()
    if not accepted and not feedback:
        raise ValueError("Rejected plans require written feedback.")
    pending = pending_reviews[review_id]
    if accepted and not pending["validation"]["valid"]:
        raise ValueError("A failed ROS service response cannot be accepted as a valid plan.")

    if not (EVALUATIONS.parent / "knowledge").is_dir():
        raise RuntimeError(f"GPSR knowledge directory not found: {EVALUATIONS.parent}")
    evaluation = {
        **pending,
        "accepted": accepted,
        "feedback": feedback,
        "feedback_reviewed": True,
        "feedback_source": "human",
        "review_action": "manual",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "unknown (ROS service)",
        "critic": None,
        "critic_model": None,
    }
    # Match the existing CLI's JSONL schema and append-only behavior.
    with EVALUATIONS.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(evaluation, ensure_ascii=False) + "\n")
    del pending_reviews[review_id]
    return f"Saved evaluation: {review_id}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
