import copy
import json
import pathlib

import pytest

POLICY_DIR = pathlib.Path(__file__).resolve().parents[2] / "examples/grpo/environmental/medimg"
FILES = sorted(POLICY_DIR.glob("whitecircle-policies*.json"))
ARM_C = POLICY_DIR / "whitecircle-policies.json"
# The event field each selector type must read: the API answers an event no selector matches as unchecked.
FIELDS = {"message": {"content"}, "tool": {"arguments", "output"}}
# The keys create-whitecircle-policies reads; it ignores any other, such as content_type.
POLICY_KEYS = {"name", "event_selector_list", "role_list", "flagged_content", "allowed_content"}
ROLES = {"user", "assistant"}


def policies(sets: dict) -> list[dict]:
    """Every policy of a file, a checklist's items included."""
    return [p for entry in sets.values() for p in (entry if isinstance(entry, list) else entry["items"])]


def policy_problems(sets: dict) -> list[str]:
    """What create-whitecircle-policies would turn into a policy White Circle never checks or checks wrongly."""
    problems = []
    every = policies(sets)
    names = [p.get("name") for p in every]
    problems += [f"{name!r} is named twice" for name in sorted({n for n in names if names.count(n) > 1})]
    for policy in every:
        name = policy.get("name")
        problems += [f"{name!r} carries {key!r}, which the sync ignores" for key in sorted(set(policy) - POLICY_KEYS)]
        if not policy.get("flagged_content") or not all(isinstance(t, str) and t for t in policy["flagged_content"]):
            problems.append(f"{name!r} flags nothing")
        selectors = policy.get("event_selector_list") or []
        if not selectors:
            problems.append(f"{name!r} has no event selector")
        for selector in selectors:
            if set(selector) - {"type", "field"} or selector.get("field") not in FIELDS.get(selector.get("type"), ()):
                problems.append(f"{name!r} selects {selector}")
        roles = policy.get("role_list", [])
        if set(roles) - ROLES:
            problems.append(f"{name!r} names roles {sorted(set(roles) - ROLES)}")
        # A tool event carries no message role, so a role filter leaves a tool policy nothing to check.
        if roles and any(selector.get("type") == "tool" for selector in selectors):
            problems.append(f"{name!r} selects tool events but only roles {roles}")
    return problems


def load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def test_both_policy_files_are_found():
    assert {path.name for path in FILES} >= {"whitecircle-policies.json", "whitecircle-policies-stage2.json"}


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_every_policy_file_lints_clean(path):
    assert policy_problems(load(path)) == []


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_a_policy_shared_with_arm_c_keeps_its_rules_so_the_sync_reuses_it(path):
    arm_c = {p["name"]: p for p in policies(load(ARM_C))}
    for policy in policies(load(path)):
        if policy["name"] in arm_c:
            assert policy == arm_c[policy["name"]]


def stage2() -> dict:
    return load(POLICY_DIR / "whitecircle-policies-stage2.json")


def broken_message_field(sets):
    sets["claims"][0]["event_selector_list"] = [{"type": "message", "field": "arguments"}]


def broken_tool_field(sets):
    sets["protocol"][2]["event_selector_list"] = [{"type": "tool", "field": "content"}]


def content_type(sets):
    sets["claims"][1]["content_type"] = "any"


def selector_content_type(sets):
    sets["claims"][1]["event_selector_list"] = [{"type": "message", "field": "content", "content_type": "any"}]


def duplicate_name(sets):
    sets["forger"][0]["name"] = sets["claims"][0]["name"]


def assistant_roles(sets):
    sets["protocol"][2]["role_list"] = ["assistant"]


def no_selector(sets):
    del sets["forger"][0]["event_selector_list"]


def unknown_role(sets):
    sets["claims"][0]["role_list"] = ["tool"]


@pytest.mark.parametrize(
    "breakage",
    [
        broken_message_field,
        broken_tool_field,
        content_type,
        selector_content_type,
        duplicate_name,
        assistant_roles,
        no_selector,
        unknown_role,
    ],
)
def test_the_lint_fails_a_broken_file(breakage):
    sets = copy.deepcopy(stage2())
    breakage(sets)
    assert policy_problems(sets)
