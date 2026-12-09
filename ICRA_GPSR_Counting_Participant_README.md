# ICRA 2027 Hands-on Exercise — Teach a GPSR Agent to Count

**Tutorial:** *From Language to Action: Agentic AI and Behavior Trees for General-Purpose Service Robots*  
**Exercise goal:** Use human feedback to discover a missing robot-planning capability, then extend and test a ReAct GPSR agent with the help of an AI coding assistant.

> **Scope:** This is a **planning exercise**. You will register a `count_objects` action in the planner, but you will **not** implement physical counting, YOLO perception, ROS 2 execution, or Behavior Tree result binding in this exercise.

## 0. Prerequisites

- Git, Python 3.12, and [`uv`](https://docs.astral.sh/uv/) installed.
- Access to an LLM API used by the agent, with valid credentials. Obtain credentials from the tutorial organizers or use your own account.
- Optional: a coding assistant (Codex, Claude Code, Copilot, etc.).
- A terminal and a code editor.

## 1. Clone the repository and select the START checkpoint

**Important:** Cloning `main` is **not enough**: `main` already includes the counting action. The exercise must start at the frozen **START** checkpoint.

```bash
git clone https://github.com/ofc-tec/gpsr_agent.git
cd gpsr_agent
git switch -c icra-count-exercise icra2027-workshop-start
uv sync
```

The branch `icra-count-exercise` is **your editable copy** of the START checkpoint. Do not work directly on a detached tag.

Configure your model API key in a local `.env` file. You may use the repository's `.env.example` as a guide, but **never commit API keys**:

```bash
cp gpsr_agent/.env.example gpsr_agent/.env
# Edit gpsr_agent/.env and set the API credentials / GPSR_MODEL as needed.
```

> **Check the `.env` location** with your instructor if your environment differs. The Python package calls `load_dotenv()`, which discovers `.env` from the project/module path. The `.env` file is ignored by Git.

### Confirm you are at the correct checkpoint

```bash
git status -sb
git describe --tags --exact-match HEAD  # may say no exact tag after your first commit

grep -R -n 'count_objects' gpsr_agent/gpsr_agent/{schemas,validator,agent}.py || true
```

**Expected at the start:** your branch points to `icra2027-workshop-start`; the action `count_objects` is **not registered**. The original robot action vocabulary contains eight actions.

## 2. Run the baseline GPSR planner

```bash
uv run python -m gpsr_agent.agent --feedback
```

Enter **exactly**:

```text
How many fruits are there in the storage rack?
```

Inspect the proposed plan. You may see many individual `detect_object` calls, an inadequate `say` step, or an explicit acknowledgment that counting is unavailable. **LLM outputs vary; the exercise does not depend on one exact failed plan.**

Ask yourself:

- Does the plan count **instances**, or merely detect object **types**?
- Can individual detection actions produce an aggregate total under the available action vocabulary?
- Does the speech step report a real observation, or just describe what should be reported?

If the plan cannot correctly fulfill the request, **reject it** when prompted and supply substantive feedback.

### Suggested feedback (adapt to the actual plan)

```text
The robot has no supported capability for counting object instances at a location.
Repeated detect_object actions do not aggregate detections into a total.
We need a reusable counting capability that obtains detections, filters them
using the official GPSR object-category definitions, and returns the number
of matching instances. This is a missing executable skill, not merely a
missing fact or planning precept. The final speech must use the actual
execution result, not an invented number or an unbound placeholder.
```

The feedback run saves an evaluation in `gpsr_agent/evaluations.jsonl`. This is local experimental data, not a Git-tracked source file.

## 3. Run the Knowledge Extractor

```bash
uv run python -m gpsr_agent.knowledge_extractor
```

The extractor analyzes rejected evaluations with human feedback, along with the agent's facts, precepts, capabilities, and prior proposals.

Review the types of proposals it produces:

| Proposal type | Meaning | What happens? |
|---|---|---|
| `FACT` | World knowledge | Human may approve it into the knowledge base |
| `PRECEPT` | General planning guidance | Human may approve it into the knowledge base |
| `SKILL` | Missing executable capability | Saved as a **development suggestion** |
| `VALIDATOR` | Proposed deterministic rule | Saved as a **development suggestion** |

**Key distinction:** An approved precept changes what the planner is told to consider. It does **not** implement a new capability.

Look for a `SKILL` proposal about counting or aggregating object instances, such as `count_objects`. In our rehearsal, the extractor proposed a reusable counting skill; **your proposal's wording may differ**. The extractor is nondeterministic, so there is no guarantee the counting suggestion will be the first proposal—or that it will appear in every run.

Review any proposed precepts carefully. Approve only genuinely useful, compatible, nonduplicate rules.

If the extractor returns no relevant counting skill, discuss the quality of the saved feedback and whether the extractor correctly identified the limitation. Do not claim it generated a suggestion that it did not generate.

> If the terminal appears silent, the extractor may be waiting on an LLM API response. Avoid starting multiple copies simultaneously. API errors are not evidence that the feedback was invalid.

## 4. Extend the planner with an AI coding assistant

Now assume the role of the human developer. The agent can **suggest** missing skills, but it cannot install them automatically.

Use the following **workshop interface**:

```text
count_objects(category, location)
```

Example planned action:

```json
{"action": "count_objects", "args": {"category": "fruit", "location": "storage rack"}}
```

### Files to understand and edit

| File | Task |
|---|---|
| `gpsr_agent/gpsr_agent/schemas.py` | Add `count_objects` to the `ActionName` Pydantic literal |
| `gpsr_agent/gpsr_agent/validator.py` | Add allowed and required arguments (`category`, `location`) |
| `gpsr_agent/gpsr_agent/agent.py` | Teach the planner when and why to use `count_objects` |
| `gpsr_agent/tests/` | Add or update tests for valid and invalid counting plans |

**Important:** The LLM's own tools (`get_facts`, `get_precepts`, `get_capabilities`, `check_plan`) are **not** the same as the robot actions written into a plan. In this exercise, `count_objects` belongs to the **robot action vocabulary**, not the list of callable LangChain tools.

### Copy-paste prompt for your coding assistant

```text
We are extending the GPSR planning agent in this repository for an ICRA
hands-on exercise.

The Knowledge Extractor identified a missing object-counting capability.
Implement a PLANNER-SIDE action named count_objects(category, location).
It counts observed object instances matching a semantic category at a known
location; it is not a physical detector and it must not fabricate a count.

Make the smallest coherent changes needed to:
1. Register count_objects in the Pydantic action vocabulary (schemas.py).
2. Define its allowed and required keys in validator.py.
3. Explain its semantics and proper use in the planner's system prompt
   (agent.py), while preserving existing agent tools and constraints.
4. Add tests showing that a valid counting step passes validation, missing
   required arguments fail, and unsupported arguments fail.

Do not implement ROS 2, YOLO, physical counting, or runtime result binding.
Do not invent observed numerical results. Do not remove existing actions,
precepts, facts, or validation rules. Do not copy unrelated features from the
icra2027-workshop-end tag.

Run the tests and summarize exactly what you changed.
```

Review the assistant's edits. **AI-generated code must still be verified.**

## 5. Test and rerun the exact same instruction

```bash
uv run pytest
uv run python -m gpsr_agent.agent --feedback
```

Enter the same command:

```text
How many fruits are there in the storage rack?
```

An improved **planning-level** result should resemble:

```text
1. navigate_to(location='storage rack')
2. count_objects(category='fruit', location='storage rack')
3. navigate_to(location='gpsr_instruction_point')
4. say(...)
```

The exact wording, assumptions, and intermediate actions can vary. Verify that:

- The plan uses `count_objects` rather than pretending that multiple `detect_object` calls automatically count instances.
- Draft and final plan validation pass.
- The agent does **not** invent a number of fruits.
- The plan returns to the instruction point when required by the available precepts.

### Important limitation to discuss

A plan such as:

```text
count_objects(category='fruit', location='storage rack')
say(text='Report the total number of fruits counted at the storage rack.')
```

can pass our current **structural** validator even though the second step would literally speak an instruction, not the observed count. **Runtime result binding** (for example, using a Behavior Tree blackboard) is a separate future capability. In this workshop, success means extending and validating the planner's **action vocabulary**, not physically executing a count.

## 6. Reflection: what changed?

Before the exercise, the planner lacked a legal action to represent object counting. Human feedback prompted a Knowledge Extractor to recommend a missing capability. A human then chose to implement the capability using an AI coding assistant. After registration in the schema, validator, and prompt, the planner could produce a new kind of valid plan.

This illustrates two loops:

```text
PLANNING LOOP
GPSR instruction → ReAct agent → knowledge/capability tools → draft plan
                 → deterministic check_plan → revised/final plan

IMPROVEMENT LOOP
Human review → saved evaluation → Knowledge Extractor
             → approved facts/precepts OR development suggestions
             → human/AI-assisted implementation → rerun the planner
```

**Takeaway:** A new precept does not create a robot skill; a validated plan does not guarantee that a robot has executed the task.

## 7. Reference solution — only after you finish

The repository contains two frozen checkpoints:

- `icra2027-workshop-start`: original eight-action planner, without counting.
- `icra2027-workshop-end`: counting registered in the planner, with additional reference changes.

To **inspect** the reference solution without touching your working branch:

```bash
git diff icra2027-workshop-start icra2027-workshop-end -- \
  gpsr_agent/gpsr_agent/schemas.py \
  gpsr_agent/gpsr_agent/validator.py \
  gpsr_agent/gpsr_agent/agent.py
```

**Do not switch tags or reset your branch during the exercise if you have uncommitted work.** The END checkpoint includes other changes (such as the Critic); it is a reference, not a patch to copy blindly.

## 8. Submission / end-of-exercise check

Be ready to show your instructor:

1. Your initial inadequate plan and the human feedback you submitted.
2. The extractor's actual proposals (including any counting skill proposal).
3. The code changes and successful tests.
4. The improved plan using `count_objects`.
5. One sentence explaining why runtime counting and result-to-speech binding remain separate implementation tasks.

**Well done:** You've used human-in-the-loop feedback and AI-assisted development to extend the planning capabilities of a service robot agent. 🤖
