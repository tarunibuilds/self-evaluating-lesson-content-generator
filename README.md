# Self-Evaluating Lesson Content Generator

A generate → evaluate → regenerate agentic pipeline that writes a beginner
lesson on a given topic, judges it against a hard pass/fail rubric, and
rewrites it (up to a bounded number of times) until it clears the bar —
without a human in the loop.

Built for: NxtWave GenAI Engineer take-home assessment.
Sample topic run included: **Introduction to RAG** (`sample_run/`, `outputs/`).

---

## 1. Architecture

```
        ┌───────────┐        ┌───────────┐
        │  generate │──────▶ │ evaluate  │
        └───────────┘        └─────┬─────┘
              ▲                    │
              │              [route on result]
              │                    │
      ┌───────┴────────┐    ┌──────┴───────┐    ┌──────────┐
      │  bump_attempt   │◀───│ fail + budget │    │ pass, OR │──▶ finalize ─▶ END
      │ (attempt += 1)  │    │  left: retry  │    │ budget=0 │
      └─────────────────┘    └──────────────┘    └──────────┘
```

Implemented as a [LangGraph](https://github.com/langchain-ai/langgraph)
`StateGraph` (`src/graph.py`). Each node reads and writes one shared
`LessonState` object, which doubles as the run's audit trail — logging a run
is just serializing the final state.

**Why a graph instead of a `while` loop:** the loop has a real branch
(pass → stop / fail+budget → retry / fail+no-budget → stop-anyway), and the
JD explicitly cares about *architecture and reasoning*, not just working
code. A `StateGraph` makes that branch an inspectable, named edge
(`route_after_evaluate`) instead of an `if` buried inside a function, and it
gives every future addition (a "fact-check" node, a "difficulty calibration"
node) a clean place to slot in without restructuring control flow.

### Nodes

| Node | Responsibility |
|---|---|
| `generate` | Calls the LLM with the generator system prompt. On retries, injects the *specific* failed-checkpoint reasons from the previous attempt. On attempt 0 only, injects cross-run "common pitfalls" from memory. |
| `evaluate` | Calls the LLM as a judge against the rubric (`src/rubric.py`), returns strict JSON: one `pass`/`fail` + one-sentence `reason` per checkpoint. No partial credit. |
| `route_after_evaluate` | Pure function, no LLM call. Decides `finalize` vs `retry`. |
| `bump_attempt` | Increments the attempt counter. Separated from `generate` so the loop-termination condition (`attempt >= max_retries`) is checked in one place, not duplicated. |
| `finalize` | Terminal node. The state at this point *is* the deliverable: the lesson (pass or best-effort) + the full attempt history. |

**Loop always terminates:** `max_retries` (default 2) bounds total
generations to `max_retries + 1`. If the lesson never passes, the pipeline
still exits and ships the last draft, tagged `final_passed: false` — a
take-home rubric doesn't get to hang the process, and neither should a
production content pipeline.

---

## 2. The rubric (`src/rubric.py`)

Six hard pass/fail checkpoints, each with an explicit rule the judge model
is told to apply — no 1–5 scores. A numeric score lets a judge "average
away" a real problem (rate a jargon-heavy lesson 7/10 anyway); a boolean
forces a commitment, and a `FAIL` maps directly onto a rewrite instruction
in the next `generate` call. That mapping — *failed checkpoint → specific
feedback string → next prompt* — is the actual mechanism that makes
regeneration converge instead of just re-rolling the dice.

1. `accurate_grounded` — no factual errors or invented claims
2. `beginner_friendly_language` — readable by the target audience on one pass
3. `teaches_by_example` — at least one concrete example or analogy
4. `no_unexplained_jargon` — every technical term defined at first use
5. `covers_key_points` — what / why / how, all three, all present
6. `coherent_teaching_flow` — hook → what → how (+ example) → recap, no forward references

If the judge's JSON is malformed or unparsable, the pipeline **fails
closed** (treats it as a full-rubric FAIL and retries) rather than silently
shipping unreviewed content — see `test_malformed_judge_output_fails_closed_not_open`
in the test suite.

---

## 3. Memory / self-evolving behavior (`src/memory.py`)

A flat JSON file (`memory/pipeline_memory.json`, gitignored — see
`memory/pipeline_memory.example.json` for the shape) that appends one record
per run: topic, attempt count, and which checkpoints failed on which
attempt.

`Memory.common_pitfalls_text()` ranks checkpoints by how often they've
failed **across all past runs, all topics**, and returns the top few if they
show up at least twice. `run_pipeline()` injects that text into the very
first generation prompt of the *next* run — so if `beginner_friendly_language`
keeps failing across topics, future first drafts get warned about it before
the judge ever sees them. This is the "learn from repeated failures to
sharpen prompts" ask: the system's first-attempt quality should trend up
over time, not just its retry behavior.

I chose a plain JSON file over a database for a take-home: it's readable in
a PR diff, needs no external service, and every other module talks to the
`Memory` class, not the file directly — swapping it for SQLite later is a
one-file change.

---

## 4. Repo layout

```
src/
  rubric.py       # the 6 pass/fail checkpoints + judge instructions
  prompts.py      # generator + judge system/user prompt builders
  llm_client.py   # Anthropic, Gemini, Groq, and Mock LLM clients
  memory.py       # cross-run persistent memory + pitfall summarization
  graph.py         # the LangGraph StateGraph: generate/evaluate/route/finalize
  main.py          # CLI entrypoint
tests/
  test_pipeline.py # graph control-flow tests against MockLLMClient, no API key needed
sample_run/        # the actual attempt-by-attempt run this README describes
outputs/            # final deliverables: lesson.md + rejection_log.json
memory/
  pipeline_memory.example.json
```

---

## 5. Setup & run

### macOS / Linux

```bash
pip install -r requirements.txt
cp .env.example .env        # add your key for whichever provider you use

# Default provider is Gemini (free tier, no card required):
export GEMINI_API_KEY=AIza...
python -m src.main --topic "Introduction to RAG"

# Or use Groq instead (also free):
export GROQ_API_KEY=gsk_...
python -m src.main --topic "Introduction to RAG" --provider groq

# Or use Anthropic instead (paid):
export ANTHROPIC_API_KEY=sk-ant-...
python -m src.main --topic "Introduction to RAG" --provider anthropic
```

### Windows (CMD)

```
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env
notepad .env
```

Add your key to the `.env` file that opens, e.g.:

```
GEMINI_API_KEY=your_actual_key_here
```

Then run:

```
python -m src.main --topic "Introduction to RAG" --provider gemini
```

Get a free Gemini key at https://aistudio.google.com/apikey (just a Google
account, no card, no phone verification). Default model is `gemini-3.6-flash`;
override with `--model`.

`LLMClient` (Anthropic), `GroqLLMClient`, and `GeminiLLMClient` all share the exact same `.complete(system, user)`
interface (see `src/llm_client.py`), so `graph.py` never branches on provider —
swapping one for another is a one-line change in `main.py`.

Each run writes:
- `outputs/<slug>_lesson.md` — the final lesson
- `outputs/<slug>_rejection_log.json` — every attempt, every checkpoint, every reason, pass or fail

`<slug>` is derived from `--topic` (see `slugify()` in `src/main.py`). Running
with `--topic "Introduction to RAG"` — the exact topic this assignment
specifies — produces `outputs/introduction_to_rag_lesson.md` and
`outputs/introduction_to_rag_rejection_log.json`, matching the sample files
already checked into this repo.

Run the test suite (no API key needed, uses `MockLLMClient`):

```bash
pytest tests/ -v
```

Covers: first-try pass, fail-then-pass-on-retry (and that the specific
failed checkpoint actually gets threaded into the retry prompt), budget
exhaustion terminating the loop, and fail-closed behavior on a malformed
judge response.

---

## 6. Sample run: "Introduction to RAG"

`sample_run/` walks through exactly what the pipeline produced end to end,
attempt by attempt, matching `outputs/introduction_to_rag_rejection_log.json`:

- **Attempt 0** (`sample_run/attempt_0_lesson.md`): drafted in dense,
  academic language — "grounded in an external corpus rather than relying
  solely on parametric knowledge" — with terms like *embedding*, *vector
  database*, and *top-k* left unexplained, and no concrete example.
  The evaluator (`sample_run/attempt_0_evaluation.json`) correctly fails it
  on `beginner_friendly_language`, `teaches_by_example`, and
  `no_unexplained_jargon`, while correctly passing it on accuracy, coverage,
  and structure.
- **Attempt 1** (`sample_run/attempt_1_lesson.md`): regenerated using those
  three failure reasons as explicit feedback. Reframes RAG around an
  open-book-exam analogy, defines every term in plain words on first use,
  and walks through a concrete "company leave policy" example. The evaluator
  (`sample_run/attempt_1_evaluation.json`) passes all six checkpoints.

This is the "evaluator catching a deliberate error" case for the video demo.

---

## 7. Design trade-offs / things I'd do differently at scale

- **Judge = same model family as generator.** Cheap and simple for a
  take-home; in production I'd want either a stronger/different model as
  judge (to reduce correlated blind spots) or a second, adversarial pass
  specifically hunting for the failure mode the generator is most prone to.
- **max_retries=2 is a blunt budget.** A smarter version would spend retries
  adaptively — one more attempt if only one checkpoint failed, escalate to
  human review or a bigger rewrite if three+ failed.
- **Memory is global, not per-topic-cluster.** Right now "common pitfalls"
  are pooled across all topics. At real scale I'd bucket by content type
  (concept lesson vs. coding exercise vs. MCQ) since their failure modes
  differ.
- **No RAG-of-its-own for accuracy grounding.** `accurate_grounded` is
  judged purely by the model's own knowledge. For higher-stakes or
  fast-moving topics, the evaluate step should retrieve source material
  (docs, changelogs) and check claims against it, not just self-consistency.
