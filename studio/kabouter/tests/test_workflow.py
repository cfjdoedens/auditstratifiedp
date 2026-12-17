"""Lichte tests voor de kabouter-workflow (zonder live model/API)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_workflow_gedefinieerd_onder_juiste_naam():
    import mistralai.workflows as workflows
    from kabouter_qa.workflow import AuditstratifiedpQa

    spec = workflows.get_workflow_definition(AuditstratifiedpQa)
    assert spec.name == "auditstratifiedp-qa"


def test_input_output_modellen():
    from kabouter_qa.workflow import QaInput, QaOutput

    invoer = QaInput(sha="abc123", mode="weekly")
    assert invoer.repo == "cfjdoedens/auditstratifiedp"
    assert invoer.pr_number is None
    out = QaOutput(ok=True, aantal_bevindingen=0, rapport="prima")
    assert out.ok


def test_agent_bouwt_zonder_api_sleutel():
    from kabouter_qa.agent import build_agent

    agent = build_agent()
    assert agent.name == "wiskunde-reviewer"
