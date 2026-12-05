"""AI-Powered LinkedIn Post Generator.

A LangGraph agent built with LangChain:

    START -> router -> (conditional handover) -> tech_writer    -> END
                                              -> general_writer -> END

* The router agent classifies the topic as "Tech" or "General" with
  structured output and records its reasoning.
* A conditional edge hands the state to the matching writer agent.
* Each writer agent has its own system prompt and writes a 2-4 paragraph
  professional LinkedIn post in the requested language, ending with a
  question or call-to-action.

LLM provider: Google Gemini or Groq (both have free API keys) or Anthropic
Claude. The provider is picked from the API key found in .env.

Usage (CLI):
    python linkedin_agent.py --topic "AI in Healthcare" --language English
    python linkedin_agent.py --demo
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# Newer Gemini models use fixed sampling settings and warn that temperature is ignored.
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")

load_dotenv(override=True)

# Supported LLM providers. Gemini and Groq both have free API keys (no card needed).
PROVIDERS = {
    #  provider    (API key env var,  default model)
    "gemini":    ("GOOGLE_API_KEY",    "gemini-3.8-flash"),
    "groq":      ("GROQ_API_KEY",      "llama-3.3-70b-versatile"),
    "anthropic": ("ANTHROPIC_API_KEY", "claude-opus-5-5"),
}
PLACEHOLDER_HINTS = ("paste", "your-", "your_", "...")

Category = Literal["Tech", "General"]


# --------------------------------------------------------------------------- #
# State and schemas
# --------------------------------------------------------------------------- #
class PostState(TypedDict, total=False):
    """Data that flows through the graph."""

    topic: str            # user input
    language: str         # user input
    category: Category    # set by the router
    route_reason: str     # set by the router
    writer: str           # name of the writer agent that produced the post
    post: str             # final LinkedIn post


class RouteDecision(BaseModel):
    """Structured output returned by the router agent."""

    category: Category = Field(
        description=(
            "'Tech' if the topic is mainly about technology: software, AI/ML, data, "
            "cloud, cybersecurity, hardware, the internet, gadgets, engineering, "
            "or the use of a technology in some field. 'General' for everything "
            "else: careers, leadership, productivity, wellbeing, culture, "
            "business, education, personal growth and similar."
        )
    )
    reason: str = Field(description="One short sentence explaining the classification.")


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
ROUTER_SYSTEM = """You are the routing agent of a LinkedIn post generator.
Classify the user's topic as exactly one of:
- Tech: the topic is centred on a technology, technical field, or the application
  of technology (e.g. "AI in Healthcare", "Kubernetes cost optimisation",
  "Cybersecurity for small businesses").
- General: anything that is not primarily about technology (e.g. "Remote Work
  Productivity", "Leadership lessons", "Work-life balance", "Networking tips").
If a topic mixes both, choose the one that is the main subject.
The topic may be written in any language."""

POST_FORMAT_RULES = """Rules for the post:
1. Write the ENTIRE post in {language}. Use natural, fluent {language}; keep
   widely used technical terms or brand names as they are if that is normal in
   {language}.
2. 2 to 4 short paragraphs (each 1-3 sentences), separated by a blank line.
3. Professional, engaging tone: open with a strong hook, add real insight, and
   keep it concise.
4. The LAST paragraph must end with a thoughtful question or a clear
   call-to-action for readers.
5. No title, no hashtags, no markdown formatting, no preamble such as
   "Here is your post". Output only the post text."""

TECH_WRITER_SYSTEM = """You are the Tech Writer Agent: a senior technology
thought leader who writes LinkedIn posts for engineers, product people and tech
leaders. Ground the post in concrete technical substance (how it works, real
use cases, trade-offs, what's next), explain jargon briefly, and avoid hype.

""" + POST_FORMAT_RULES

GENERAL_WRITER_SYSTEM = """You are the General Writer Agent: an experienced
professional-development writer who writes LinkedIn posts for a broad business
audience. Focus on human insight, practical advice and relatable examples; keep
it warm, credible and jargon-free.

""" + POST_FORMAT_RULES

WRITER_USER = "Topic: {topic}\nLanguage: {language}\n\nWrite the LinkedIn post."


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def _is_real_key(value: str | None) -> bool:
    return bool(value) and not any(h in value.lower() for h in PLACEHOLDER_HINTS)


def get_provider() -> str:
    """Pick the LLM provider: LLM_PROVIDER if set, else the first one with a real key."""
    chosen = os.getenv("LLM_PROVIDER", "").strip().lower()
    if chosen:
        if chosen not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}, got {chosen!r}")
        return chosen
    for name, (key_var, _) in PROVIDERS.items():
        if _is_real_key(os.getenv(key_var)):
            return name
    return "gemini"


def get_model_name(provider: str | None = None) -> str:
    provider = provider or get_provider()
    return os.getenv("LLM_MODEL", "").strip() or PROVIDERS[provider][1]


def check_api_key() -> str:
    """Return 'provider / model', or raise a clear error if no usable key is set."""
    provider = get_provider()
    key_var = PROVIDERS[provider][0]
    if not _is_real_key(os.getenv(key_var)):
        raise RuntimeError(
            f"No API key found for provider '{provider}'. Put a real key in the .env file, "
            "e.g. GOOGLE_API_KEY=... (free from https://aistudio.google.com/apikey) "
            "or GROQ_API_KEY=... (free from https://console.groq.com/keys)."
        )
    return f"{provider} / {get_model_name(provider)}"


_GEMINI_LIMITER = None


def _gemini_rate_limiter():
    """One limiter shared by the router and both writers.

    Gemini's free tier allows only ~5 requests per minute, so requests are spaced
    out (default 4 per minute, override with GEMINI_RPM in .env) instead of failing
    with 429 RESOURCE_EXHAUSTED.
    """
    global _GEMINI_LIMITER
    if _GEMINI_LIMITER is None:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        rpm = float(os.getenv("GEMINI_RPM", "4"))
        _GEMINI_LIMITER = InMemoryRateLimiter(
            requests_per_second=rpm / 60,
            check_every_n_seconds=0.2,
            max_bucket_size=1,   # no bursts
        )
    return _GEMINI_LIMITER


def make_llm(role: Literal["router", "writer"] = "writer") -> BaseChatModel:
    """Create the chat model for the router or the writers, for the chosen provider."""
    provider = get_provider()
    model = get_model_name(provider)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=0 if role == "router" else 0.7,
            rate_limiter=_gemini_rate_limiter(),  # stay under the free-tier per-minute limit
            max_retries=4,
            timeout=120,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            temperature=0 if role == "router" else 0.7,
            max_tokens=2000,
            max_retries=6,
        )

    # anthropic (paid). Server-side fallbacks: a declined request is retried on a
    # fallback model instead of returning nothing.
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=model,
        max_tokens=8000,
        effort="low" if role == "router" else "medium",
        max_retries=3,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )


def make_router_llm() -> Runnable:
    """Router model that returns a RouteDecision (structured output)."""
    method = "function_calling" if get_provider() == "groq" else "json_schema"
    return make_llm("router").with_structured_output(RouteDecision, method=method)


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
def _text(message) -> str:
    """Extract the plain text from a chat model response."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def build_graph(router_llm: Runnable | None = None,
                writer_llm: BaseChatModel | Runnable | None = None):
    """Build and compile the router -> writer LangGraph.

    The models can be injected (used by the offline tests); by default the provider
    chosen from .env is used (see get_provider()).
    """
    router_llm = router_llm or make_router_llm()
    writer_llm = writer_llm or make_llm("writer")

    def router_agent(state: PostState) -> PostState:
        decision: RouteDecision = router_llm.invoke([
            SystemMessage(ROUTER_SYSTEM),
            HumanMessage(f"Topic: {state['topic']}"),
        ])
        return {"category": decision.category, "route_reason": decision.reason}

    def make_writer(name: str, system_prompt: str):
        def writer_agent(state: PostState) -> PostState:
            values = {"topic": state["topic"], "language": state["language"]}
            reply = writer_llm.invoke([
                SystemMessage(system_prompt.format(**values)),
                HumanMessage(WRITER_USER.format(**values)),
            ])
            post = _text(reply)
            if not post:
                stop = getattr(reply, "response_metadata", {}).get("stop_reason")
                raise RuntimeError(f"{name} returned no text (stop_reason={stop!r}).")
            return {"writer": name, "post": post}
        return writer_agent

    def route_to_writer(state: PostState) -> str:
        """Conditional handover: Tech -> tech_writer, otherwise general_writer."""
        return "tech_writer" if state["category"] == "Tech" else "general_writer"

    graph = StateGraph(PostState)
    graph.add_node("router", router_agent)
    graph.add_node("tech_writer", make_writer("Tech Writer Agent", TECH_WRITER_SYSTEM))
    graph.add_node("general_writer", make_writer("General Writer Agent", GENERAL_WRITER_SYSTEM))

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_to_writer,
        {"tech_writer": "tech_writer", "general_writer": "general_writer"},
    )
    graph.add_edge("tech_writer", END)
    graph.add_edge("general_writer", END)
    return graph.compile()


_default_app = None


def generate_post(topic: str, language: str = "English", app=None) -> PostState:
    """Run the agent for one topic/language and return the final state."""
    global _default_app
    if app is None:
        _default_app = _default_app or build_graph()
        app = _default_app
    return app.invoke({"topic": topic.strip(), "language": language.strip()})


def check_post(post: str) -> dict:
    """Light checks of the output requirements (paragraph count, closing line)."""
    paragraphs = [p for p in post.split("\n\n") if p.strip()]
    last = post.strip()
    return {
        "paragraphs": len(paragraphs),
        "paragraphs_ok": 2 <= len(paragraphs) <= 4,
        # Informational only: a call-to-action may legitimately end with '.' or '!'
        "ends_with_question": last.endswith(("?", "？", "؟")),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
DEMO_INPUTS = [
    ("AI in Healthcare", "English"),        # Tech topic in English
    ("Remote Work Productivity", "Bengali"),  # General topic in Bengali
]


def print_result(result: PostState) -> None:
    checks = check_post(result["post"])
    line = "=" * 72
    print(line)
    print(f"Topic     : {result['topic']}")
    print(f"Language  : {result['language']}")
    print(f"Routing   : {result['category']}  ->  {result['writer']}")
    print(f"Why       : {result['route_reason']}")
    closing = "question" if checks["ends_with_question"] else "call-to-action"
    print(f"Checks    : {checks['paragraphs']} paragraphs "
          f"({'ok' if checks['paragraphs_ok'] else 'outside 2-4'}), ends with a {closing}")
    print(line)
    print(result["post"])
    print()


def run_verbose(topic: str, language: str = "English", app=None) -> PostState:
    """Run the agent step by step, printing each node's output (routing trace)."""
    app = app or build_graph()
    state: PostState = {"topic": topic.strip(), "language": language.strip()}
    print(f"[input]    topic={state['topic']!r}  language={state['language']!r}")
    for update in app.stream(state, stream_mode="updates"):
        for node, output in update.items():
            state.update(output)
            if node == "router":
                target = "tech_writer" if output["category"] == "Tech" else "general_writer"
                print(f"[router]   category = {output['category']}  ({output['route_reason']})")
                print(f"[handover] router -> {target}")
            else:
                print(f"[{node}] post written by {output['writer']}")
    print_result(state)
    return state


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Bengali etc. on Windows consoles

    parser = argparse.ArgumentParser(description="AI-Powered LinkedIn Post Generator")
    parser.add_argument("--topic", help='e.g. "AI in Healthcare"')
    parser.add_argument("--language", default="English", help="e.g. English, Spanish, Bengali")
    parser.add_argument("--demo", action="store_true", help="run the two assignment examples")
    args = parser.parse_args()

    try:
        print(f"LLM: {check_api_key()}")
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))

    if args.demo:
        inputs = DEMO_INPUTS
    elif args.topic:
        inputs = [(args.topic, args.language)]
    else:
        topic = input("Topic: ").strip()
        language = input("Language [English]: ").strip() or "English"
        inputs = [(topic, language)]

    app = build_graph()
    for topic, language in inputs:
        print()
        run_verbose(topic, language, app=app)


if __name__ == "__main__":
    main()
