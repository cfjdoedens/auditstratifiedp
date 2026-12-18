"""Workflow 'auditstratifiedp-qa': start de QA-kabouter op een commit.

Input: repo, SHA, optioneel PR-nummer en mode ("pr" of "weekly").
Output: ok-flag en het Markdown-rapport van de agent.
"""

from __future__ import annotations

import json
import re

import mistralai.workflows as workflows
import temporalio.workflow
from pydantic import BaseModel, Field


class QaInput(BaseModel):
    repo: str = Field(default="cfjdoedens/auditstratifiedp")
    sha: str = Field(description="Commit SHA om te auditten")
    pr_number: int | None = Field(default=None)
    mode: str = Field(default="pr", pattern="^(pr|weekly)$")


class QaOutput(BaseModel):
    ok: bool
    aantal_bevindingen: int
    rapport: str


@workflows.activity(start_to_close_timeout=__import__("datetime").timedelta(minutes=30))
async def kabouter_review(invoer: QaInput) -> QaOutput:
    import os

    if "MISTRAL_API_KEY" not in os.environ and "MISTRAL_CLIENT_API_KEY" in os.environ:
        os.environ["MISTRAL_API_KEY"] = os.environ["MISTRAL_CLIENT_API_KEY"]

    from kabouter_qa.agent import build_agent

    agent = build_agent()
    pr_deel = f"PR-nummer: {invoer.pr_number}. " if invoer.pr_number else ""
    prompt = (
        f"Voer een QA-audit uit op repo {invoer.repo}, commit {invoer.sha}, "
        f"mode '{invoer.mode}'. {pr_deel}"
        "Voer alle stappen in je instructies uit en rapporteer via GitHub."
    )
    state = await agent.run(prompt)
    tekst = state.text or ""

    ok = True
    aantal = 0
    match = re.search(r"\{.*\}", tekst, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            ok = bool(data.get("ok", True))
            aantal = int(data.get("aantal_bevindingen", 0))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return QaOutput(ok=ok, aantal_bevindingen=aantal, rapport=tekst)


@workflows.workflow.define(name="auditstratifiedp-qa")
class AuditstratifiedpQa:
    @workflows.workflow.entrypoint
    async def run(self, invoer: QaInput) -> QaOutput:
        return await temporalio.workflow.execute_activity(
            kabouter_review,
            invoer,
            start_to_close_timeout=__import__("datetime").timedelta(minutes=30),
        )
