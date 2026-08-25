"""
The agentic loop, built as a LangGraph StateGraph.

Why LangGraph instead of a hand-rolled while-loop: the assignment explicitly
asks for an architecture, not a single script, and this loop has a real
branch (pass -> stop, fail + budget left -> retry, fail + budget gone ->
stop-with-best-effort). A StateGraph makes that branch a first-class,
inspectable edge instead of an if/else buried in a function, and it gives us
a state object (LessonState) that's the single source of truth passed
between nodes -- which is exactly the "memory persists across runs" +
"observability" asks in the JD: every node reads/writes one place, so
logging the whole run is just logging the final state.

Flow:

    generate --> evaluate --> [route] --pass-------------> finalize --> END
                                  |
                                  +--fail, attempts left--> generate (loop)
                                  |
                                  +--fail, attempts exhausted--> finalize --> END
"""

from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END

from src.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    EVALUATOR_SYSTEM_PROMPT,
    build_generation_user_prompt,
    build_evaluation_user_prompt,
)
from src.rubric import checkpoint_ids
from src.llm_client import parse_json_response


class AttemptRecord(TypedDict):
    attempt: int
    lesson: str
    checkpoints: List[dict]
    overall_pass: bool


class LessonState(TypedDict):
    topic: str
    max_retries: int          # e.g. 2 -> up to 3 total generation attempts
    attempt: int               # 0-indexed, current attempt number
    lesson: str                 # current draft
    feedback: Optional[str]     # feedback fed into the NEXT generation call
    common_pitfalls: Optional[str]  # from Memory, injected only on attempt 0
    history: List[AttemptRecord]    # full rejection log, every attempt
    passed: bool


def build_graph(llm_client):
    """
    llm_client: anything with .complete(system, user) -> str
    (LLMClient for real runs, MockLLMClient for tests -- see llm_client.py)
    """

    def generate_node(state: LessonState) -> LessonState:
        user_prompt = build_generation_user_prompt(
            topic=state["topic"],
            feedback=state.get("feedback"),
            common_pitfalls=state.get("common_pitfalls") if state["attempt"] == 0 else None,
        )
        lesson = llm_client.complete(GENERATOR_SYSTEM_PROMPT, user_prompt, temperature=0.7)
        state["lesson"] = lesson.strip()
        return state

    def evaluate_node(state: LessonState) -> LessonState:
        user_prompt = build_evaluation_user_prompt(state["topic"], state["lesson"])
        raw = llm_client.complete(EVALUATOR_SYSTEM_PROMPT, user_prompt, temperature=0.0)

        try:
            result = parse_json_response(raw)
            checkpoints = result["checkpoints"]
            overall_pass = bool(result.get("overall_pass", all(c["pass"] for c in checkpoints)))
        except Exception as e:
            # Judge output malformed -> fail closed, don't ship on a parse error.
            checkpoints = [
                {"id": cid, "pass": False, "reason": f"Judge response unparsable: {e}"}
                for cid in checkpoint_ids()
            ]
            overall_pass = False

        state["history"].append({
            "attempt": state["attempt"],
            "lesson": state["lesson"],
            "checkpoints": checkpoints,
            "overall_pass": overall_pass,
        })
        state["passed"] = overall_pass

        if not overall_pass:
            failed = [c for c in checkpoints if not c["pass"]]
            state["feedback"] = "\n".join(
                f"- [{c['id']}] {c['reason']}" for c in failed
            )
        return state

    def route_after_evaluate(state: LessonState) -> str:
        if state["passed"]:
            return "finalize"
        if state["attempt"] >= state["max_retries"]:
            return "finalize"  # budget exhausted, ship best effort
        return "retry"

    def bump_attempt_node(state: LessonState) -> LessonState:
        state["attempt"] += 1
        return state

    def finalize_node(state: LessonState) -> LessonState:
        return state

    graph = StateGraph(LessonState)
    graph.add_node("generate", generate_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("bump_attempt", bump_attempt_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("generate")
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {"finalize": "finalize", "retry": "bump_attempt"},
    )
    graph.add_edge("bump_attempt", "generate")
    graph.add_edge("finalize", END)

    return graph.compile()


def run_pipeline(topic: str, llm_client, memory=None, max_retries: int = 2) -> LessonState:
    common_pitfalls = memory.common_pitfalls_text() if memory else None

    initial_state: LessonState = {
        "topic": topic,
        "max_retries": max_retries,
        "attempt": 0,
        "lesson": "",
        "feedback": None,
        "common_pitfalls": common_pitfalls,
        "history": [],
        "passed": False,
    }

    app = build_graph(llm_client)
    final_state = app.invoke(initial_state, config={"recursion_limit": 50})

    if memory:
        failed_by_attempt = [
            [c["id"] for c in rec["checkpoints"] if not c["pass"]]
            for rec in final_state["history"]
        ]
        memory.record_run(
            topic=topic,
            attempts=len(final_state["history"]),
            final_passed=final_state["passed"],
            failed_checkpoints_by_attempt=failed_by_attempt,
        )

    return final_state
