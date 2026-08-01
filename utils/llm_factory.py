from collections.abc import Generator

from langchain_core.messages import BaseMessage

from .config import get_secret


def _providers(temperature: float, streaming: bool = True):
    gemini_key = get_secret("GOOGLE_API_KEY") or get_secret("GEMINI_API_KEY")
    groq_key = get_secret("GROQ_API_KEY")

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        yield ChatGoogleGenerativeAI(
            model=get_secret("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=gemini_key,
            temperature=temperature,
            streaming=streaming,
        )

    if groq_key:
        from langchain_groq import ChatGroq

        yield ChatGroq(
            model=get_secret("GROQ_MODEL", "llama-3.3-70b-versatile"),
            groq_api_key=groq_key,
            temperature=temperature,
            streaming=streaming,
        )


def stream_with_fallback(
    messages: list[BaseMessage],
    temperature: float = 0.4,
) -> Generator[str, None, None]:
    errors: list[str] = []
    for llm in _providers(temperature=temperature, streaming=True):
        try:
            for chunk in llm.stream(messages):
                if getattr(chunk, "content", None):
                    yield chunk.content
            return
        except Exception as exc:
            errors.append(f"{llm.__class__.__name__}: {exc}")

    if errors:
        yield "All configured LLM providers failed:\n" + "\n".join(errors)
    else:
        yield "No LLM API key configured. Add GOOGLE_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY."


def invoke_with_fallback(messages: list[BaseMessage], temperature: float = 0.4) -> str:
    errors: list[str] = []
    for llm in _providers(temperature=temperature, streaming=False):
        try:
            result = llm.invoke(messages)
            return result.content or ""
        except Exception as exc:
            errors.append(f"{llm.__class__.__name__}: {exc}")

    if errors:
        return "All configured LLM providers failed:\n" + "\n".join(errors)
    return "No LLM API key configured. Add GOOGLE_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY."
