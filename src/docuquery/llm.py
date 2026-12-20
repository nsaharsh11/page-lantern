"""Multi-provider LLM factory supporting Groq, Gemini, OpenAI, and Ollama."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import LLMConfig, SUPPORTED_PROVIDERS


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM provider is missing credentials or misconfigured."""


def create_chat_model(config: LLMConfig) -> BaseChatModel:
    """Instantiate a LangChain chat model for the selected provider."""
    provider = config.provider.lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Unsupported provider '{provider}'. Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    model_name = config.resolved_model()
    api_key = config.resolved_api_key()

    if provider == "groq":
        if not api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is missing. Enter it in the sidebar or set it in your .env file "
                "(free key at https://console.groq.com/keys)."
            )
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    if provider == "gemini":
        if not api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is missing. Enter it in the sidebar or set it in your .env file "
                "(key at https://aistudio.google.com/apikey)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=config.temperature,
            max_output_tokens=config.max_tokens,
        )

    if provider == "openai":
        if not api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is missing. Enter it in the sidebar or set it in your .env file."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    # provider == "ollama"
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model_name,
        base_url=config.resolved_base_url(),
        temperature=config.temperature,
        num_predict=config.max_tokens,
    )
