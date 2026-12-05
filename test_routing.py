"""Offline tests for the routing / conditional handover (no API key needed).

The LLMs are replaced with fakes so only the graph wiring is tested.
Run:  python -m pytest -q   (or)   python test_routing.py
"""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from linkedin_agent import RouteDecision, build_graph, check_post


def fake_router(category: str):
    return RunnableLambda(lambda _msgs: RouteDecision(category=category, reason="fake"))


def fake_writer(captured: list):
    def write(messages):
        captured.append(messages)
        return AIMessage("Para one.\n\nPara two.\n\nWhat do you think?")
    return RunnableLambda(write)


def run(category: str):
    calls: list = []
    app = build_graph(router_llm=fake_router(category), writer_llm=fake_writer(calls))
    result = app.invoke({"topic": "Some topic", "language": "Bengali"})
    return result, calls


def test_tech_topic_goes_to_tech_writer():
    result, calls = run("Tech")
    assert result["category"] == "Tech"
    assert result["writer"] == "Tech Writer Agent"
    assert "Tech Writer Agent" in calls[0][0].content          # tech system prompt used
    assert len(calls) == 1                                       # only one writer ran


def test_general_topic_goes_to_general_writer():
    result, calls = run("General")
    assert result["writer"] == "General Writer Agent"
    assert "General Writer Agent" in calls[0][0].content
    assert len(calls) == 1


def test_language_is_passed_to_writer():
    _, calls = run("General")
    assert "ENTIRE post in Bengali" in calls[0][0].content


def test_check_post():
    checks = check_post("A.\n\nB.\n\nC?")
    assert checks == {"paragraphs": 3, "paragraphs_ok": True, "ends_with_question": True}
    assert not check_post("Only one paragraph.")["paragraphs_ok"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
