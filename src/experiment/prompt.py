"""Prompt template and LLM interaction for the discount calculation benchmark.

Defines the system prompt and the async function that sends requests to
OpenAI-compatible models.
"""

import logging
import os
from typing import Optional

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a discount calculation assistant. I will provide a customer profile and you must calculate their discount percentage and explain your reasoning.

Discount rules:
- Age 65+ OR student status: 15% discount
- Annual income < $30,000: 20% discount
- Premium member for 2+ years: 10% discount
- New customer (< 6 months): 5% discount

Rules can stack up to a maximum of 35% discount.

Respond in JSON format only:
{
  "discount_percentage": number,
  "reason": "clear explanation of which rules apply and calculations",
  "applied_rules": ["list", "of", "applied", "rule", "names"]
}
"""

DEFAULT_MODEL = "gpt-4o-mini"

_client: Optional[AsyncOpenAI] = None


def get_client() -> AsyncOpenAI:
    """Create or return a cached AsyncOpenAI client.

    Raises:
        RuntimeError: If ``OPENAI_API_KEY`` is not set.
    """
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Please export it before running benchmarks:\n"
            "  export OPENAI_API_KEY=your_key_here"
        )
    _client = AsyncOpenAI(api_key=api_key)
    return _client


async def run_prompt(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send a discount calculation prompt to the specified LLM model.

    Args:
        prompt: The customer profile text to evaluate.
        model: OpenAI model identifier to use.

    Returns:
        The model's response as a raw JSON string.
    """
    client = get_client()
    logger.debug("Sending prompt to model=%s", model)

    response = await client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    result = response.choices[0].message.content.strip()
    logger.debug("Received response: %s", result[:100])
    return result
