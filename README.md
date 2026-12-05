# AI-Powered LinkedIn Post Generator

An AI agent built with **LangChain** and **LangGraph** that writes professional LinkedIn posts from a user-provided **topic** and **language**. A router agent classifies the topic as *Tech* or *General* and hands the work to the matching writer agent.

## Project files

| File | What it is |
|---|---|
| `linkedin_agent.py` | The agent: state, prompts, router agent, two writer agents, the LangGraph graph, and a CLI |
| `linkedin_post_agent.ipynb` | Demo notebook: graph, routing on its own, and the two required examples |
| `test_routing.py` | Offline tests of the routing and handover (fake models, no API key needed) |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for your API key |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put ONE API key in .env
```

### Choosing the LLM (free options)

The agent works with three providers. It uses whichever one has a real key in `.env`:

| Provider | Key in `.env` | Cost | Default model |
|---|---|---|---|
| Google Gemini (recommended) | `GOOGLE_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | free tier, no card | `gemini-3.8-flash` |
| Groq | `GROQ_API_KEY` from [console.groq.com/keys](https://console.groq.com/keys) | free tier, no card | `llama-3.3-70b-versatile` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | paid | `claude-opus-5-5` |

Optional: `LLM_PROVIDER` forces a provider, and `LLM_MODEL` changes the model. Gemini writes better Bengali, so it's the recommended free choice. Free tiers have small per-minute and per-day limits. Gemini's free tier allows about 5 requests per minute, so the agent spaces its Gemini requests with a shared LangChain `InMemoryRateLimiter` (4 per minute by default, `GEMINI_RPM` in `.env` changes it). One post takes 2 requests, so expect about 30 seconds per post; a full notebook run makes 10 requests and takes about 3 minutes.

## How to run

**Notebook:** open `linkedin_post_agent.ipynb`, select the `.venv` kernel, and run all cells.

**Command line:**

```powershell
python linkedin_agent.py --demo                                    # the two assignment examples
python linkedin_agent.py --topic "AI in Healthcare" --language English
python linkedin_agent.py --topic "Leadership Lessons" --language Spanish
python linkedin_agent.py                                           # asks for topic and language
```

**Tests (offline):**

```powershell
python test_routing.py
```

## Agent workflow

```mermaid
graph TD
    START([START]) --> router[Router Agent<br/>classify topic]
    router -. "category == Tech" .-> tech[Tech Writer Agent]
    router -. "category == General" .-> general[General Writer Agent]
    tech --> END([END])
    general --> END
```

All nodes share one state object (`PostState`):

| Field | Set by | Meaning |
|---|---|---|
| `topic`, `language` | user | the inputs |
| `category` | router | `"Tech"` or `"General"` |
| `route_reason` | router | one-sentence reason for the classification |
| `writer` | writer | which writer agent produced the post |
| `post` | writer | the final LinkedIn post |

### Step 1: user input
The user provides a topic (for example "AI in Healthcare") and a language (for example English, Spanish or Bengali).

### Step 2: router agent (classification)
The `router` node sends the topic to the LLM with a classification prompt. It uses **structured output** (`with_structured_output(RouteDecision, method="json_schema")`), so the model must return JSON that matches this schema:

```python
class RouteDecision(BaseModel):
    category: Literal["Tech", "General"]
    reason: str
```

Because the answer is schema-checked, the router can only ever answer `Tech` or `General`; there is no free text to parse. The rules in the prompt:

- **Tech**: the topic centres on a technology, a technical field, or the use of technology in some field (AI in Healthcare, cloud cost optimisation, cybersecurity, blockchain in supply chains).
- **General**: everything else (remote work productivity, leadership, careers, work-life balance, networking).
- Mixed topics are classified by their main subject. Topics can be written in any language.

The router runs at temperature 0 (low effort on Claude), since classification should be consistent.

### Step 3: conditional handover
The handover is a LangGraph **conditional edge**:

```python
def route_to_writer(state):
    return "tech_writer" if state["category"] == "Tech" else "general_writer"

graph.add_conditional_edges("router", route_to_writer,
                            {"tech_writer": "tech_writer", "general_writer": "general_writer"})
```

- Tech topic: the state goes to the **Tech Writer Agent**.
- Anything else: the state goes to the **General Writer Agent**.

Exactly one writer runs for each request. `test_routing.py` checks this.

### Step 4: writer agents
The two writers share the same format rules but have different personas:

| | Tech Writer Agent | General Writer Agent |
|---|---|---|
| Persona | senior technology thought leader | professional-development writer |
| Audience | engineers, product people, tech leaders | broad business audience |
| Focus | how it works, use cases, trade-offs, what's next; jargon explained, no hype | human insight, practical advice, relatable examples; no jargon |

Format rules given to both writers:

1. The whole post is written in the user's language.
2. 2–4 short paragraphs separated by blank lines.
3. A professional, engaging tone with a strong opening hook.
4. The post ends with a thoughtful question or a call-to-action.
5. No title, hashtags, markdown or preamble; the output is only the post.

### Step 5: output
The final state holds the post plus the routing details. `run_verbose()` prints a trace like this:

```
[input]    topic='AI in Healthcare'  language='English'
[router]   category = Tech  (The topic is about applying AI technology in healthcare.)
[handover] router -> tech_writer
[tech_writer] post written by Tech Writer Agent
========================================================================
Topic     : AI in Healthcare
Language  : English
Routing   : Tech  ->  Tech Writer Agent
Checks    : 3 paragraphs (ok), ends with question: True
========================================================================
<the LinkedIn post>
```

`check_post()` counts the paragraphs and checks whether the post ends with a question, so the format requirements can be checked at a glance.

## Demonstration examples

| # | Topic | Language | Expected route |
|---|---|---|---|
| 1 | AI in Healthcare | English | Tech → Tech Writer Agent |
| 2 | Remote Work Productivity | Bengali | General → General Writer Agent |

Run them with `python linkedin_agent.py --demo` or sections 4 and 5 of the notebook.

## Implementation notes

- **Models:** `make_llm()` builds a LangChain chat model for the chosen provider: `ChatGoogleGenerativeAI`, `ChatGroq` or `ChatAnthropic`. The graph, prompts and routing are the same for all three.
- **Reliability:** requests are retried with backoff on rate limits and transient errors. If a writer returns no text, the run stops with a clear error instead of printing an empty post.
- **Testability:** `build_graph(router_llm=..., writer_llm=...)` accepts injected models, so the routing can be tested without API calls.
