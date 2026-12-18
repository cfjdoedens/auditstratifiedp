# Kabouter QA (studio/kabouter)

Automatische kwaliteits- en consistentiebewaker voor deze repository, gebouwd
als Mistral Studio **workflow** (`auditstratifiedp-qa`) met een **agent**
(`wiskunde-reviewer`) als kernstap.

## Wat de kabouter controleert

1. De volledige testsuite (`pytest`, inclusief hypothesis).
2. Kruiscontrole van de vier convolutiemethoden (`direct`, `FFT paarsgewijs`,
   `FFT samen`, `Monte Carlo`) via `checks/kruiscontrole_convolutie.py`.
3. `ruff check .`.
4. Formules in `theorie_SSO.qmd`, `README.md` en de `VERANTWOORDING`-documenten
   versus de implementatie in `auditstat/` (agent-beoordeling).
5. Naleving van `AGENTS.md`-afspraken.

## Layout

- `src/kabouter_qa/agent.py` — de `wiskunde-reviewer` agent (model
  `mistral-large-4-0`, connector `github_app`, sandbox met shell).
- `src/kabouter_qa/workflow.py` — workflow `auditstratifiedp-qa` met input
  `QaInput(repo, sha, pr_number, mode)` en output `QaOutput`.
- `checks/kruiscontrole_convolutie.py` — standalone kruiscontrole-script.
- `tests/` — tests voor kruiscontrole (incl. trap-tests) en workflow.

## Lokaal draaien

```bash
# vanuit de repo-root (tests importeren auditstat uit de parent package)
uv venv && uv pip install -e ".[dev]" && uv pip install -e studio/kabouter
uv run pytest studio/kabouter/tests -q       # kruiscontrole + workflow-tests
python studio/kabouter/checks/kruiscontrole_convolutie.py
```

## In Studio

1. Deploy deze map als managed deployment (workflow `auditstratifiedp-qa`).
2. Maak een GitHub-webhook aan in Studio en koppel een trigger aan de workflow
   (events: `push` en `pull_request` op `main`).
3. Voeg een wekelijks schema toe (mode `"weekly"`) voor de diepgaande audit.
4. De agent rapporteert als PR-commentaar (mode `"pr"`) of als issue
   (mode `"weekly"`) via de `github_app` connector. Voor onbemand runs
   (trigger/schedule) is een workspace-credential op de connector nodig.
