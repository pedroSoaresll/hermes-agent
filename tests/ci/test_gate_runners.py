"""Runner and checkout invariants for the required-check closure (OPS-82, step 1).

`all-checks-pass` in ci.yaml waits for every job it needs. A job that calls a local reusable
workflow also waits for every job of that workflow (windows-install-update-e2e.yml is called
from tests-os.yml), and the steps of those jobs can use local composite actions. A job in that
closure that runs on a Blacksmith label, or a step that uses the useblacksmith/ action, needs a
Blacksmith app installed on this repository. Without it the job runs no steps and is cancelled
after 24 hours, so the gate never reports. The closure therefore runs on GitHub-hosted labels and
checks out with the upstream action only. Each failure names the file and line.
"""

import re
from functools import cache
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
GATE_FILE = "ci.yaml"
GATE_JOB = "all-checks-pass"
GATE_NAME = "All required checks pass (v2)"
GATE_RUNNER = "ubuntu-latest"
HOSTED_LABELS = frozenset({"ubuntu-latest", "windows-latest", "macos-latest"})

LOCAL_WORKFLOW = re.compile(r"^\./\.github/workflows/([\w.-]+\.ya?ml)$")
LOCAL_ACTION = re.compile(r"^\./(\.github/actions/[\w./-]+)$")
MATRIX_REF = re.compile(r"^\$\{\{\s*matrix\.([\w-]+)\s*\}\}$")
# The one shape the repo uses for a label that depends on a condition:
# `${{ <value> == 'x' && 'a' || 'b' }}`. Any other operand is not a known label, so it stays
# unresolved and fails (for example `${{ inputs.runner || 'ubuntu-latest' }}`).
LABEL_TERNARY = re.compile(
    r"^\$\{\{\s*[\w.-]+ (?:==|!=) '[^']*' && '([^']+)' \|\| '([^']+)'\s*\}\}$"
)


@cache
def _load(path):
    return YAML(typ="rt").load(Path(path).read_text(encoding="utf-8"))


def _jobs(file):
    return _load(WORKFLOWS / file).get("jobs") or {}


def _line(node, key=None, index=None):
    """1-based line in the YAML text of a mapping value, a sequence item, or the node itself."""
    if key is not None:
        return node.lc.value(key)[0] + 1
    if index is not None:
        return node.lc.item(index)[0] + 1
    return node.lc.line + 1


def _needs(job):
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def _called_workflow(job):
    match = LOCAL_WORKFLOW.match(str(job.get("uses", "")))
    return match.group(1) if match else None


def _closure():
    """(file, job id) for every job the gate waits on, starting from the gate's needs."""
    gate = _jobs(GATE_FILE)[GATE_JOB]
    todo = [(GATE_FILE, need) for need in _needs(gate)]
    found = set()
    while todo:
        item = todo.pop()
        if item in found:
            continue
        found.add(item)
        file, job_id = item
        job = _jobs(file)[job_id]
        todo.extend((file, need) for need in _needs(job))
        callee = _called_workflow(job)
        if callee:
            todo.extend((callee, called_id) for called_id in _jobs(callee))
    return found


def _local_action(step):
    match = LOCAL_ACTION.match(str(step.get("uses", "")))
    return match.group(1) if match else None


def _steps():
    """Every step the closure runs, as (file to report, step), including composite action steps."""
    found = []
    pending = []
    for file, job_id in sorted(_closure()):
        for step in _jobs(file)[job_id].get("steps") or []:
            found.append((f".github/workflows/{file}", step))
            if _local_action(step):
                pending.append(_local_action(step))
    seen = set()
    while pending:
        action = pending.pop()
        if action in seen:
            continue
        seen.add(action)
        doc = _load(ROOT / action / "action.yml")
        for step in (doc.get("runs") or {}).get("steps") or []:
            found.append((f"{action}/action.yml", step))
            if _local_action(step):
                pending.append(_local_action(step))
    return found


def _matrix_values(job, key):
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    if not isinstance(matrix, dict):
        return []
    values = []
    if key in matrix:
        node = matrix[key]
        if isinstance(node, list):
            values += [(str(v), _line(node, index=i)) for i, v in enumerate(node)]
        else:
            values.append((str(node), _line(matrix, key=key)))
    for entry in matrix.get("include") or []:
        if isinstance(entry, dict) and key in entry:
            values.append((str(entry[key]), _line(entry, key=key)))
    return values


def _runs_on(job):
    """(label, line) for each label the job can select. An expression the check cannot resolve
    is returned as its own text, which is never a hosted label, so it fails."""
    if "runs-on" not in job:
        return [("<no runs-on>", _line(job))]
    value = job["runs-on"]
    line = _line(job, key="runs-on")
    if isinstance(value, list):
        return [(str(label), line) for label in value]
    text = str(value).strip()
    ref = MATRIX_REF.match(text)
    if ref:
        return _matrix_values(job, ref.group(1)) or [(text, line)]
    if "${{" in text:
        ternary = LABEL_TERNARY.match(text)
        if ternary:
            return [(ternary.group(1), line), (ternary.group(2), line)]
        return [(text, line)]
    return [(text, line)]


def _runner_violations():
    found = []
    for file, job_id in sorted(_closure()):
        if (file, job_id) == (GATE_FILE, GATE_JOB):
            continue  # checked by test_gate_job_has_its_name_and_a_hosted_runner
        job = _jobs(file)[job_id]
        if "uses" in job:
            if _called_workflow(job) is None:
                found.append(
                    f".github/workflows/{file}:{_line(job, key='uses')} {job_id} "
                    f"calls {job['uses']}, which is not a local workflow"
                )
            continue  # a local call: its jobs are in the closure and checked there
        for label, line in _runs_on(job):
            if label not in HOSTED_LABELS:
                found.append(
                    f".github/workflows/{file}:{line} {job_id} runs-on {label}"
                )
    return found


def _checkout_violations():
    found = []
    for where, step in _steps():
        uses = str(step.get("uses", ""))
        if uses.lower().startswith("useblacksmith/"):
            found.append(f"{where}:{_line(step, key='uses')} step uses {uses}")
    return found


def _job(text):
    return YAML(typ="rt").load(text)["jobs"]["t"]


def test_closure_follows_the_gate_needs_and_local_calls():
    gate = _jobs(GATE_FILE)[GATE_JOB]
    needed = {(GATE_FILE, need) for need in _needs(gate)}
    assert needed, "the gate job lists no needs"
    assert needed <= _closure(), sorted(needed - _closure())
    # The nested call: tests-os.yml calls windows-install-update-e2e.yml, and its jobs must
    # be followed too.
    assert any(file == "windows-install-update-e2e.yml" for file, _ in _closure())


def test_gate_job_has_its_name_and_a_hosted_runner():
    gate = _jobs(GATE_FILE)[GATE_JOB]
    assert gate.get("name") == GATE_NAME, (
        f"ci.yaml:{_line(gate, key='name')} name {gate.get('name')}"
    )
    assert str(gate.get("runs-on")) == GATE_RUNNER, (
        f"ci.yaml:{_line(gate, key='runs-on')} runs-on {gate.get('runs-on')}"
    )


def test_closure_runs_on_github_hosted_labels_only():
    assert _closure(), "the closure is empty, so nothing is checked"
    found = _runner_violations()
    assert not found, (
        "closure jobs run on labels outside "
        + ", ".join(sorted(HOSTED_LABELS))
        + ":\n"
        + "\n".join(found)
    )


def test_closure_uses_no_blacksmith_action():
    assert _closure(), "the closure is empty, so nothing is checked"
    found = _checkout_violations()
    assert not found, "closure steps use useblacksmith/:\n" + "\n".join(found)


def test_runner_expressions_resolve_only_when_every_operand_is_known():
    ternary = _job(
        "jobs:\n  t:\n    runs-on: "
        "${{ matrix.cell == 'build-fail' && 'ubuntu-latest' || 'macos-latest' }}\n"
    )
    assert [label for label, _ in _runs_on(ternary)] == [
        "ubuntu-latest",
        "macos-latest",
    ]
    matrix = _job(
        "jobs:\n  t:\n    runs-on: ${{ matrix.runner }}\n    strategy:\n      matrix:\n"
        "        include:\n          - runner: windows-latest\n"
    )
    assert [label for label, _ in _runs_on(matrix)] == ["windows-latest"]
    # A caller-supplied value or a fallback operand is not a known label: it fails.
    unknown = _job(
        "jobs:\n  t:\n    runs-on: ${{ inputs.runner || 'ubuntu-latest' }}\n"
    )
    assert [label for label, _ in _runs_on(unknown)] == [
        "${{ inputs.runner || 'ubuntu-latest' }}"
    ]
