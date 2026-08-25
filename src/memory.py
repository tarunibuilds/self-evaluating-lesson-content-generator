"""
Persistent memory across runs.

This is what makes the pipeline "self-evolving" rather than just a
generate/evaluate loop that forgets everything when the process exits.

Every run appends a record: which checkpoints failed, how many attempts it
took, on which topic. Over time, memory.common_pitfalls_text() surfaces the
checkpoints that fail most often across ALL topics, and that summary gets
injected into the generation prompt for the NEXT run (see prompts.py /
build_generation_user_prompt). So if "beginner_friendly_language" keeps
failing across runs, future first-drafts get an explicit nudge to fix that
before the judge even sees them -- the system tightens its own first-attempt
quality over time instead of relying purely on the regenerate loop.

Storage is a flat JSON file. That's a deliberate choice for a take-home:
it's inspectable, diffable in git, and needs no external service. Swapping
this for SQLite or a vector store later is a one-file change because
everything else talks to `Memory`, not to the file.
"""

import json
import os
from datetime import datetime, timezone
from typing import List, Dict, Any


class Memory:
    def __init__(self, path: str = "memory/pipeline_memory.json"):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            self._write({"runs": []})

    def _read(self) -> Dict[str, Any]:
        with open(self.path, "r") as f:
            return json.load(f)

    def _write(self, data: Dict[str, Any]) -> None:
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def record_run(self, topic: str, attempts: int, final_passed: bool, failed_checkpoints_by_attempt: List[List[str]]) -> None:
        data = self._read()
        data["runs"].append({
            "topic": topic,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attempts": attempts,
            "final_passed": final_passed,
            "failed_checkpoints_by_attempt": failed_checkpoints_by_attempt,
        })
        self._write(data)

    def failure_frequency(self) -> Dict[str, int]:
        """Count how often each checkpoint id has failed across all runs, all attempts."""
        data = self._read()
        freq: Dict[str, int] = {}
        for run in data["runs"]:
            for attempt_fails in run["failed_checkpoints_by_attempt"]:
                for cp_id in attempt_fails:
                    freq[cp_id] = freq.get(cp_id, 0) + 1
        return freq

    def common_pitfalls_text(self, top_n: int = 3, min_count: int = 2) -> str | None:
        """
        Return a short bullet list of the most common past failures, formatted
        for injection into the generation prompt. Returns None if there isn't
        enough history yet to say anything useful (avoids noise on run #1).
        """
        freq = self.failure_frequency()
        ranked = sorted(freq.items(), key=lambda kv: -kv[1])
        ranked = [(cp, n) for cp, n in ranked if n >= min_count][:top_n]
        if not ranked:
            return None
        lines = [f"- \"{cp}\" has failed {n}x in past runs" for cp, n in ranked]
        return "\n".join(lines)
