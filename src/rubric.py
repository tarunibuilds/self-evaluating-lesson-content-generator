"""
Rubric definition for the self-evaluating lesson generator.

Design principle: every checkpoint is a HARD pass/fail, not a 1-5 score.
Numeric scores invite the judge model to "average out" a real problem
(e.g. give a 7/10 to a lesson that still has undefined jargon). A boolean
checkpoint forces the judge to commit: does this specific failure mode
exist in the text or not. That's what makes the gate usable by a
regenerate loop -- you can turn a FAIL directly into a rewrite instruction.
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Checkpoint:
    id: str
    description: str
    # Concrete instruction to the judge model on how to decide pass/fail.
    # Written to be checkable from the text alone, no outside judgement calls.
    judge_instruction: str


RUBRIC: List[Checkpoint] = [
    Checkpoint(
        id="accurate_grounded",
        description="Accurate & grounded",
        judge_instruction=(
            "FAIL if the lesson contains any factual error about the topic, "
            "a claim that overstates or misdescribes how the technology works, "
            "or a made-up statistic/fact with no basis. PASS only if every "
            "factual claim in the lesson is correct and defensible."
        ),
    ),
    Checkpoint(
        id="beginner_friendly_language",
        description="Beginner-friendly language",
        judge_instruction=(
            "FAIL if sentences are long/complex, use passive academic tone, "
            "or assume prior CS/ML background the audience does not have. "
            "PASS only if a 12th-grade graduate with limited English vocabulary "
            "and a non-English-medium background could read every sentence "
            "on the first pass without re-reading it."
        ),
    ),
    Checkpoint(
        id="teaches_by_example",
        description="Teaches by example",
        judge_instruction=(
            "FAIL if the lesson only defines concepts abstractly with no "
            "concrete example, analogy, or walk-through. PASS only if there "
            "is at least one concrete, relatable example (a scenario, "
            "analogy, or worked mini-example) that makes an abstract idea "
            "tangible."
        ),
    ),
    Checkpoint(
        id="no_unexplained_jargon",
        description="Clear, no unexplained jargon",
        judge_instruction=(
            "FAIL if any technical term (e.g. embedding, vector database, "
            "hallucination, retrieval, context window, token, corpus) "
            "appears without being explained in plain language at first use. "
            "PASS only if every technical term used is either avoided or "
            "explained in simple words when it first appears."
        ),
    ),
    Checkpoint(
        id="covers_key_points",
        description="Covers the key points",
        judge_instruction=(
            "FAIL if the lesson does not clearly answer WHAT the topic is, "
            "WHY it matters / what problem it solves, and HOW it works at a "
            "conceptual step-by-step level. PASS only if a reader finishing "
            "the lesson could explain all three (what/why/how) in their own "
            "words."
        ),
    ),
    Checkpoint(
        id="coherent_teaching_flow",
        description="Coherent teaching flow",
        judge_instruction=(
            "FAIL if the lesson jumps between ideas out of order, repeats "
            "itself, or introduces a concept before the reader has the "
            "background to understand it. PASS only if the lesson builds "
            "in a logical order: hook/why-it-matters -> what it is -> how it "
            "works (with example) -> short recap."
        ),
    ),
]


def rubric_as_prompt_block() -> str:
    """Render the rubric as text to embed in the judge's system prompt."""
    lines = []
    for i, cp in enumerate(RUBRIC, start=1):
        lines.append(f"{i}. id=\"{cp.id}\" — {cp.description}\n   Rule: {cp.judge_instruction}")
    return "\n".join(lines)


def checkpoint_ids() -> List[str]:
    return [cp.id for cp in RUBRIC]
