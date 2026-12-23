class Workflow:
    """Round-1 executor-only template used as the search root."""

    def __init__(self, llm, tools, prompts):
        self.llm = llm
        self.prompts = prompts

    async def __call__(self, problem):
        return await self.llm.custom(
            problem, instruction=self.prompts.SYSTEM_PROMPT
        )
