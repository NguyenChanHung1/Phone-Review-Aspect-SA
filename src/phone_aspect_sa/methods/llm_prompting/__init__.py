"""LLM prompting: label aspect sentiment by prompting a chat model served behind
an OpenAI-compatible API.

Modules:
    method: the LLMPrompting method, registered as "llm-prompting".
    prompts: prompt text of the zero-shot, few-shot and three-hop styles, the
        choice of few-shot examples, and the parser of the model's answer.
    client: calls to the server, with a response cache.
"""

from .method import LLMPrompting

__all__ = ["LLMPrompting"]
