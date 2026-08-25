"""
CLI entrypoint.

Usage:
    python -m src.main --topic "RAG (Retrieval-Augmented Generation)"
    python -m src.main --topic "Recursion" --max-retries 2 --model claude-sonnet-4-6

Requires ANTHROPIC_API_KEY to be set in the environment (see .env.example).
Writes two files into outputs/:
    outputs/<slug>_lesson.md          the final (passing or best-effort) lesson
    outputs/<slug>_rejection_log.json every attempt, every checkpoint, every reason
"""

import argparse
import json
import os
import re
import sys

from dotenv import load_dotenv
from src.llm_client import LLMClient, GroqLLMClient, GeminiLLMClient
from src.memory import Memory
from src.graph import run_pipeline
load_dotenv()


def slugify(topic: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", topic.strip().lower()).strip("_")
    return s[:40] or "topic"


def main():
    parser = argparse.ArgumentParser(description="Self-evaluating lesson content generator")
    parser.add_argument("--topic", required=True, help="Topic to generate a beginner lesson on")
    parser.add_argument("--max-retries", type=int, default=2, help="Max regenerate attempts after the first (default 2)")
    parser.add_argument("--provider", choices=["anthropic", "groq", "gemini"], default="gemini",
                         help="Which LLM API to use. gemini and groq are free-tier, no card required. "
                              "anthropic is paid but generally higher quality.")
    parser.add_argument("--model", default=None,
                         help="Override the default model for the chosen provider.")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    if args.provider == "gemini":
        llm = GeminiLLMClient(model=args.model or "gemini-3.6-flash")
    elif args.provider == "groq":
        llm = GroqLLMClient(model=args.model or "openai/gpt-oss-120b")
    else:
        llm = LLMClient(model=args.model or "claude-sonnet-4-6")

    memory = Memory()

    print(f"[pipeline] topic={args.topic!r} max_retries={args.max_retries}")
    final_state = run_pipeline(args.topic, llm, memory=memory, max_retries=args.max_retries)

    os.makedirs(args.out_dir, exist_ok=True)
    slug = slugify(args.topic)

    lesson_path = os.path.join(args.out_dir, f"{slug}_lesson.md")
    with open(lesson_path, "w") as f:
        f.write(final_state["lesson"])

    log_path = os.path.join(args.out_dir, f"{slug}_rejection_log.json")
    with open(log_path, "w") as f:
        json.dump({
            "topic": args.topic,
            "final_passed": final_state["passed"],
            "total_attempts": len(final_state["history"]),
            "attempts": final_state["history"],
        }, f, indent=2)

    status = "PASSED" if final_state["passed"] else "SHIPPED AS BEST EFFORT (budget exhausted)"
    print(f"[pipeline] done in {len(final_state['history'])} attempt(s) -- {status}")
    print(f"[pipeline] lesson  -> {lesson_path}")
    print(f"[pipeline] log     -> {log_path}")

    if not final_state["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
