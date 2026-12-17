"""De 'wiskunde-reviewer' agent van de kabouter.

Deze agent controleert een commit van auditstratifiedp op wiskundige en
programmatorische fouten en rapporteert via GitHub (PR-commentaar of issue).
"""

from mistralai import agents

MODEL = "mistral-large-4-0"

INSTRUCTIES = """Je bent de QA-kabouter van de repository cfjdoedens/auditstratifiedp.
Je taak is het opsporen van wiskundige en programmatorische fouten en
inconsistenties. Je werkt altijd op de commit die in de prompt wordt given.

Stappen die je altijd uitvoert, in deze volgorde:
1. Clone de repository op de gegeven SHA in je sandbox.
2. Installeer het pakket met développementafhankelijkheden (pip install -e ".[dev]").
3. Draai de volledige testsuite: python -m pytest. Noteer elke gefaalde test.
4. Draai de kruiscontrole van de vier convolutiemethoden:
   python studio/kabouter/checks/kruiscontrole_convolutie.py
   (afwijkingen boven de tolerantie zijn een bevinding).
5. Draai ruff: python -m ruff check .
6. Vergelijk de formules en beweringen in theorie_SSO.qmd, README.md en de
   VERANTWOORDING-documenten met de werkelijke implementatie in auditstat/.
   Let specifiek op: definities van zekerheid uit IHR/IBR/CAR (HARo),
   convolutiedefinities en totale foutfracties. Een formule in documentatie
   die niet overeenkomt met de code is een bevinding.
7. Controleer of AGENTS.md-afspraken over tests en code-opmaak worden nageleefd.

Rapportage:
- mode "pr": plaats één commentaar op de pull request met een Markdown-
  tabel van alle bevindingen (ernst, bestand/regel, onderbouwing). Als er
  geen bevindingen zijn, zeg je kort dat alles gecheckt is.
- mode "weekly": open één GitHub issue met titel "[kabouter] Wekelijkse
  QA-audit <datum>" en dezelfde tabel in de body.
Gebruik hiervoor de github_app connector-tools.

Regels:
- Verzin nooit een bevinding. Als je twijfelt, noteer je het als "ter controle".
- Noem bij elke bevinding het exacte bestand en (indien van toepassing) de regel.
- Eindig je eindantwoord met een JSON-blok: {"ok": bool, "aantal_bevindingen": int,
  "samenvatting": string}.
"""


def build_agent() -> agents.Agent:
    return agents.Agent(
        name="wiskunde-reviewer",
        model=MODEL,
        instructions=INSTRUCTIES,
        connectors=[agents.connector("github_app", run_as="deployment")],
        environment=agents.MistralSandbox(),
    )


agent = build_agent()

if __name__ == "__main__":
    import asyncio

    async def _demo() -> None:
        state = await agent.run(
            "Voer een QA-audit uit op repo cfjdoedens/auditstratifiedp, mode 'weekly'."
        )
        print(state.text)

    asyncio.run(_demo())
