import asyncio

from browser_use import Agent
from browser_use.llm.google.chat import ChatGoogle

TASK = """
Scenario:

1. Go to https://studio-blackroom-dev.pubuditha2001.workers.dev/
2. Explore the site and find all the workflows and user journeys available.
3. For each workflow or user journey, list the steps involved and the expected outcomes.
"""

async def main() -> None:
	agent = Agent(
		task=TASK,
        llm=ChatGoogle(model='gemma-4-26b-a4b-it'),
        demo_mode=True,
	)
	await agent.run(max_steps=5)


if __name__ == '__main__':
	asyncio.run(main())
