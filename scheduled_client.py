import asyncio
import os
from typing import Optional
from langchain_openai import ChatOpenAI
from api_gateway import global_gateway
from langsmith import traceable

ROLE_ENV_MAP = {
    "planner": "OLLAMA_PLANNER_MODEL",
    "coder": "OLLAMA_CODER_MODEL",
    "qa": "OLLAMA_QA_MODEL",
    "reviewer": "OLLAMA_REVIEWER_MODEL",
}


def resolve_local_model(role: Optional[str] = None) -> str:
    """
    Resolves the local Ollama model for a given agent role.
    Falls back to OLLAMA_MODEL or 'llama3.1:latest'.
    """
    default_model = os.environ.get("OLLAMA_MODEL", "llama3.1:latest").strip() or "llama3.1:latest"
    if role:
        env_key = ROLE_ENV_MAP.get(role.lower())
        if env_key:
            role_model = os.environ.get(env_key, "").strip()
            if role_model:
                return role_model
    return default_model


class ScheduledChatOpenAI(ChatOpenAI):
    """
    Local-first LangChain ChatOpenAI client backed by Ollama's OpenAI-compatible API,
    scheduled through APIGateway priority admission and GPU concurrency control.
    Zero cloud rate limits, 100% local execution.
    """
    agent_priority: int = 5
    agent_role: str = "general"
    provider_mode: str = "ollama"

    def __init__(self, *args, **kwargs):
        provider = kwargs.pop("provider_mode", "ollama")
        role = kwargs.pop("agent_role", "general")
        super().__init__(*args, **kwargs)
        self.provider_mode = provider
        self.agent_role = role

    @traceable(name="Local Ollama Generate", run_type="llm")
    async def _agenerate(self, *args, **kwargs):
        max_retries = 2
        last_error = None

        for attempt in range(max_retries):
            async with global_gateway.slot(priority=self.agent_priority):
                try:
                    return await super()._agenerate(*args, **kwargs)
                except Exception as exc:
                    last_error = exc
                    if attempt < max_retries - 1:
                        print(
                            f" 🦙 [OLLAMA RETRY] Role={self.agent_role} Model={self.model_name} "
                            f"transient error ({type(exc).__name__}), retrying in 1.5s..."
                        )
                        await asyncio.sleep(1.5)
                    else:
                        raise last_error

    @traceable(name="Local Ollama Stream", run_type="llm")
    async def _astream(self, *args, **kwargs):
        async with global_gateway.slot(priority=self.agent_priority):
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk


def get_scheduled_chat_client(
    priority: int = 5,
    temperature: float = 0.0,
    provider: Optional[str] = None,
    role: Optional[str] = None,
) -> ScheduledChatOpenAI:
    """
    Factory that returns a priority-scheduled local Ollama chat client.
    Supports role-specific local models (defaulting to llama3.1:latest).
    """
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").strip()
    ollama_model = resolve_local_model(role=role)
    max_tokens = int(os.environ.get("OLLAMA_MAX_TOKENS", "2048"))

    client = ScheduledChatOpenAI(
        model=ollama_model,
        api_key="ollama",
        base_url=ollama_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=300,
        max_retries=2,
        provider_mode="ollama",
        agent_role=role or "general",
    )
    client.agent_priority = priority
    return client

