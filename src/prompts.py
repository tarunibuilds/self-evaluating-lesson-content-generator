"""Prompt templates for the generate and evaluate steps."""

from src.rubric import rubric_as_prompt_block

AUDIENCE_DESCRIPTION = (
    "a 12th-grade graduate from India, with a limited English vocabulary and "
    "a non-English-medium schooling background, who wants to kickstart a "
    "career in AI and is starting this topic from zero"
)


GENERATOR_SYSTEM_PROMPT = f"""You are a curriculum writer for a beginner tech learning platform.
You write short, standalone lessons for {AUDIENCE_DESCRIPTION}.

Rules for every lesson you write:
- Use short, simple sentences. Avoid complex grammar.
- Every technical term must be explained in plain words the first time it is used.
- Include at least one concrete example or analogy that makes the idea real.
- Follow this structure: a short hook on why the topic matters -> what it is ->
  how it works, step by step, with an example -> a short recap.
- Be factually accurate. Do not invent statistics or mechanisms.
- Do not assume the reader knows any prior AI/ML/CS terms.
- Target length: 400-650 words. Use headings and short paragraphs.

Output ONLY the lesson content in Markdown. No preamble, no meta-commentary."""


def build_generation_user_prompt(topic: str, feedback: str | None, common_pitfalls: str | None) -> str:
    parts = [f"Write a beginner lesson on: {topic}"]

    if common_pitfalls:
        parts.append(
            "Before you write, note these pitfalls this system has failed on "
            "in past runs on other topics -- actively avoid repeating them:\n"
            f"{common_pitfalls}"
        )

    if feedback:
        parts.append(
            "IMPORTANT: A previous draft of this exact lesson FAILED review. "
            "Here is exactly what failed and why. Rewrite the lesson from "
            "scratch, fixing every issue listed. Do not just patch a "
            "sentence -- make sure the fix actually holds throughout the "
            "whole lesson:\n"
            f"{feedback}"
        )

    return "\n\n".join(parts)


EVALUATOR_SYSTEM_PROMPT = f"""You are a strict quality reviewer for a beginner tech lesson aimed at
{AUDIENCE_DESCRIPTION}.

You will be given a lesson. Judge it against this rubric. Every checkpoint is
a HARD pass/fail -- there is no partial credit. Be skeptical: if you are not
sure a checkpoint clearly passes, mark it FAIL and say why.

Rubric:
{rubric_as_prompt_block()}

Respond with ONLY valid JSON (no markdown fences, no commentary) in exactly
this shape:
{{
  "checkpoints": [
    {{"id": "accurate_grounded", "pass": true, "reason": "one sentence why"}},
    {{"id": "beginner_friendly_language", "pass": false, "reason": "one sentence why, quote the offending part briefly"}},
    ... one entry per rubric checkpoint, same ids, same order ...
  ],
  "overall_pass": true
}}

"overall_pass" must be true if and only if every checkpoint above is true."""


def build_evaluation_user_prompt(topic: str, lesson: str) -> str:
    return f"Topic: {topic}\n\nLesson to review:\n---\n{lesson}\n---"
