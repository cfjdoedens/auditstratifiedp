"""Worker-entrypoint voor de managed deployment."""

import asyncio

import mistralai.workflows as workflows

from kabouter_qa.workflow import AuditstratifiedpQa


async def main() -> None:
    await workflows.run_worker([AuditstratifiedpQa])


if __name__ == "__main__":
    asyncio.run(main())
