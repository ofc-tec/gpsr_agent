"""Expose the GPSR planner as an optional ROS 2 service."""

import json
import traceback

from langchain.tools import tool

from .agent import init_planner_model, SYSTEM, build_agent, get_facts, get_precepts, parse_plan



def takeshi_test_prompt(known_locations, observation_areas, counting_catalog):
    """Describe the deployed location and counting configuration."""
    destinations = ", ".join(sorted(known_locations))
    areas = {
        name: area.get("navigation_location")
        for name, area in observation_areas.items()
        if area.get("capabilities", {}).get("detect") is True
    }
    from takeshi_tree.counting_catalog import countable_object_labels

    categories = ", ".join(sorted(counting_catalog)) or "(none)"
    objects = ", ".join(sorted(countable_object_labels(counting_catalog))) or "(none)"
    return SYSTEM + f"""
For this Takeshi test, use only the following exact location IDs:
- navigate_to: {destinations}
- observation areas and their navigation locations: {json.dumps(areas, sort_keys=True)}
Use the observation area ID for detection or counting and its room ID for navigation.
To look for a particular object, use detect_object with object and location only.
To check whether anyone is present, use detect_person with location only.
It detects a person in the camera view and cannot determine identity.
Navigation goes to the observation area's room before the observation.
When asked to find or count something, return to gpsr_instruction_point and use
report_results with empty args after the observation. The report uses the result
from execution. Leave report_results out of navigation-only plans.
For a fetch request, navigate to the source and grasp the requested object.
Give grasp exactly one selector: object for a named item or category for a
specific competition category listed below, excluding "any". For example,
for "a snack" use grasp(category="snack"). Grasp detects objects and chooses
the nearest matching 3D detection at execution time. Do not guess a member,
count objects, or require a separate detection step to bind a category.
For the operator or an unspecified recipient, navigate to gpsr_instruction_point
then give(target="instructor"). This searches for a person at the instruction point.
For another recipient, navigate to their location and use find_person_by_attributes
with require_match=true for requested filters, or detect_person for any person.
Immediately follow that selection with give(target="selected_person"). Never
substitute the instructor for a missing match. Give approaches the localized
human itself, moves the arm to neutral and then opens the gripper. Do not
append a release step. Give cannot verify that the recipient took the object.
For count_objects, provide location and exactly one selector. Use category for
a group of objects ({categories}), including "any" for objects in general.
Use object for one named kind of object ({objects}). Use its canonical singular
label so the count excludes other members of its category.
If the requested selector is unavailable, return empty steps and explain why.
Competition facts do not authorize extra test locations. If the spoken location
does not clearly identify a configured location, return empty steps and explain what needs clarification.
Keep the original transcript in command.
"""


def validate_takeshi_response(text, node):
    """Check planner output against the same skill contracts used by execution."""
    from takeshi_tree.plan_to_bt import prepare_gpsr_plan
    from takeshi_tree.skill_registry import skill_arguments

    from takeshi_tree.counting_catalog import countable_object_labels

    _, validation = parse_plan(
        text, action_keys=skill_arguments(),
        object_labels=countable_object_labels(getattr(node, "counting_catalog", {})),
    )
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    plan = validation["plan"]
    # An empty plan conveys the explanation for an unsupported or unclear request.
    if plan["steps"]:
        prepare_gpsr_plan(plan, node)
    return plan


def takeshi_tools(validate_response):
    """Expose the installed executor's capabilities and validation to the agent."""
    from takeshi_tree.skill_registry import skill_arguments

    @tool
    def get_capabilities() -> str:
        """List the GPSR actions and argument names supported by Takeshi."""
        return json.dumps(skill_arguments())

    @tool
    def check_plan(plan_json: str) -> str:
        """Check a proposed GPSR plan encoded as a JSON object string."""
        try:
            plan = validate_response(plan_json)
        except ValueError as error:
            return json.dumps({"valid": False, "errors": [str(error)]})
        return json.dumps({"valid": True, "errors": [], "plan": plan})

    return [get_facts, get_precepts, get_capabilities, check_plan]


def plan_request(planner, request, response, logger, validate_response):
    """Generate and validate one plan without invoking CLI feedback."""
    command = request.command.strip()
    if not command:
        response.error = "A command is required"
        return response

    logger.info("Generating GPSR plan")
    try:
        result = planner.invoke({"messages": [{"role": "user", "content": command}]})
        plan = validate_response(result["messages"][-1].text)
        if plan["command"] != command:
            response.error = "Plan command does not match the requested command"
            return response
        response.plan_json = json.dumps(plan, ensure_ascii=False)
        response.success = True
    except ValueError as exc:
        response.error = str(exc)
    except Exception as exc:
        response.error = f"Planner failed ({type(exc).__name__})"
        frames = "".join(traceback.format_tb(exc.__traceback__)).rstrip()
        detail = f": {exc}" if isinstance(exc, TypeError) else ""
        logger.error(f"{response.error}{detail}\n{frames}")
    return response


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from robotino_interfaces.srv import PlanGpsr
    from takeshi_tree.counting_catalog import configure_counting_catalog
    from takeshi_tree.known_locations import DEFAULT_KNOWN_LOCATIONS, load_known_locations
    from takeshi_tree.trees.observe_objects import load_observation_areas

    rclpy.init(args=args)
    node = None
    try:
        node = rclpy.create_node("gpsr_planner")
        locations_file = node.declare_parameter("known_locations", DEFAULT_KNOWN_LOCATIONS).value
        node.known_locations = load_known_locations(locations_file)
        observation_areas = load_observation_areas()
        node.counting_catalog = configure_counting_catalog(node)

        def validate_response(text):
            return validate_takeshi_response(text, node)

        from takeshi_tree.gpsr_dialogue import DIALOGUE_PROMPT, answer_request

        model = init_planner_model()
        planner = build_agent(
            model=model,
            system_prompt=takeshi_test_prompt(node.known_locations, observation_areas, node.counting_catalog) + DIALOGUE_PROMPT,
            tools=takeshi_tools(validate_response),
        )
        logger = node.get_logger()
        node.create_service(
            PlanGpsr, "/gpsr/plan",
            lambda request, response: plan_request(
                planner, request, response, logger, validate_response,
            ),
        )
        node.create_service(
            PlanGpsr, "/gpsr/answer",
            lambda request, response: answer_request(model, request, response, logger),
        )
        logger.info("GPSR planner ready on /gpsr/plan and /gpsr/answer")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
