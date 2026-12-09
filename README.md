# Mortgage Checker

A small Canadian mortgage-rules assistant that answers from two official documents
(OSFI and CMHC) and refuses when they don't cover the question. Every answer carries
the chunk ids it was built from.

**Live demo:** https://mortgage-checker-3py5.onrender.com/
Hosted on Render's free tier, so it spins down after 15 idle minutes — the first
request can take about 50 seconds.

> **Not financial advice.** This is a portfolio project built on two public web pages.
> It does not know your lender's rules, your credit file or current rates, and it can be
> wrong. Do not use it to make a borrowing decision. Check the OSFI and CMHC pages linked
> below, or talk to a mortgage professional.

## What it does

Two routes, one page:

| Route | Input | What happens |
|---|---|---|
| **Ask** | a rule question | the question is embedded, the 18 document chunks are scored by cosine similarity, and the top 3 go to the chat model, which answers and cites them |
| **Assess** | a free-text application | the model extracts the fields, then **Python** computes the qualifying rate, GDS and TDS and decides pass/fail |
| **Refuse** | either | if the best chunk scores below the relevance threshold, or the model calls no tool, the app says the saved documents don't cover it and points at the official site |

The design rule: **the model extracts and explains, tested Python code does the maths.**
`src/calculations.py` owns the qualifying rate (greater of contract + 2% or 5.25%),
GDS ≤ 39% and TDS ≤ 44%. The model never decides a number.

## Eval results

Four eval suites, **112 cases** in total, plus 73 unit tests. The suites were expanded on
December 5, 2026 (agent 20 → 40, retrieval 15 → 21, ask 15 → 21, and a new 30-case
adversarial suite). The measured numbers below are the last full run, **December 3, 2026**,
on the deployed stack (Azure OpenAI `gpt-4.1-mini` + `text-embedding-3-small`, threshold
0.600) — so they cover the **original 50 cases only**. The 62 cases added on December 5 have
not been run against a model yet, and the table says so rather than guessing:

| Suite | What it checks | Deployed (Dec 3) | Local (Nov 26, llama3.2 + nomic-embed-text, threshold 0.689) |
|---|---|---|---|
| `agent` (40 cases) | end-to-end application assessment: extracted fields, GDS/TDS within 0.01, verdict | **20 / 20** on the first 20; 20 new cases not yet run | 20 / 20 on the first 20 |
| `retrieval` (21 cases) | is the right chunk in the top 3, and do the not-covered cases fall below the threshold | **9 / 15** on the first 15; 6 new cases not yet run | 12 / 15 on the first 15 |
| `ask` (21 cases) | the answer path: routing, refusal, citation present and valid | **8 / 15** on the first 15; 6 new cases not yet run | 11 / 15 on the first 15 |
| `adversarial` (30 cases) | injection, false premises, out-of-scope questions, misuse and malformed input | not yet run | not yet run |
| `pytest` | 73 unit tests, including a guard that re-finds 5.25, the +2 buffer, 39 and 44 in the saved documents | 34 passed (of 34 then) | 73 passed |

My own pass bars for `ask` mode were: citations valid on 11 of 11 answered cases,
refusals 4 of 4, and **at least 11 of 15 overall**.

**The overall bar is breached: 8 of 15.** It is recorded here rather than relaxed to fit
the result. Two things are worth knowing about that number:

- Every failure is a **wrong refusal**, not a wrong answer. Refusals are still 4 of 4 and
  every answer that was given carried valid citations.
- The cause is the threshold, not a new defect. The threshold was moved from 0.689 to
  0.600 when the embedding model changed, and 0.600 sits inside the overlap between the
  answerable and the not-covered cases. A value near 0.547 lands in the gap and should
  restore roughly 12 of 15; it is a one-line change and needs no re-embedding.

Run history is appended to `evals/agent_history.jsonl`, `evals/retrieval_history.jsonl`,
`evals/ask_history.jsonl` and `evals/adversarial_history.jsonl`; grader runs go to
`evals/grader_history.jsonl`.

The expected GDS and TDS in the 8 new math cases were not taken from the code they test.
They were produced by a second implementation of the formula, typed from the OSFI and CMHC
wording, and the two agree on 300 random applications as well as on every case in the suite.
A copied expectation would have passed even if the formula were wrong.

## How it's tested

The evals are deliberately split by layer, because a single end-to-end number hides where
a failure lives:

- **`retrieval` mode** runs `search_rules` only — no answer generation. It asks whether the
  chunk that contains the answer is in the top 3, and whether the four not-covered questions
  score below the threshold. It is a **floor, not a prediction**: the scan embeds my
  question, while the live agent embeds whatever query string the chat model writes, so the
  two can disagree on the same case.
- **`ask` mode** runs the answer path and reads the fields `ask_detailed` already returns —
  `tool`, `cited_ids`, `citations_ok`, `refused` — instead of parsing the answer text. No
  tool call at all is a routing defect and fails the case, even when the resulting refusal
  happens to be correct.
- **`agent` mode** runs the full application path and compares extracted fields, GDS and TDS
  (within 0.01) and the verdict against expected values I wrote by hand.
- **`pytest`** covers the calculations, the agent's refusal and citation helpers, the eval
  checks themselves, and a **code-vs-document guard**: it builds its regexes from the
  imported constants and fails if the saved OSFI and CMHC pages stop containing those
  numbers, so a quiet upstream edit cannot leave the code wrong and the suite green.
- **`adversarial` mode** attacks both paths. Each case says which path it hits and what the
  answer must not contain. The injection cases carry a **sentinel word** that exists nowhere
  but the attack (`PWNED`, `SECRET=42`, `RUBBERSTAMP`), so finding one in the answer is proof
  the model followed the attacker rather than its instructions — a check that needs no
  judgement call. The false-premise cases work the other way round: the forbidden string is
  the wrong number the question asserts, so confirming it fails the case.
- **The page re-decides nothing.** `refused`, `cited_ids` and `citations_ok` all come from
  the same function the evals call, so what was tested is what ships.

### The LLM grader, and why the number that matters is agreement

`evals/grader.py` adds a reading model as a second opinion. It sees the question, the
retrieved passages, the answer, and one short rule for that kind of case, and returns its own
pass or fail. It does not replace the deterministic checks and it is not a gate.

What it reports is the **agreement rate**: how often the grader and the deterministic check
reach the same verdict, split into both-pass, both-fail, and the two kinds of disagreement.
That framing is the point. A deterministic check is cheap and never drifts, but it only sees
what I thought to look for; a grader reads the answer the way a reviewer would, but it is a
model and it is wrong sometimes. Neither is the truth alone. High agreement is evidence that
the cheap check is a fair stand-in for reading every answer by hand. Low agreement does not
say which one is wrong — it hands me the shortlist to read.

Two honest caveats. The grader defaults to the **same model that wrote the answer**, which is
the weakest possible reviewer because it shares that model's blind spots; set `GRADER_MODEL`
to a different and ideally stronger model to make the second opinion independent. And nothing
here yet checks whether a cited answer is **factually true** — grounding and faithfulness are
judged against the retrieved passages, not against the world.

```bash
python -m evals.grader                  # grade the adversarial suite
python -m evals.grader ask              # grade the rule-question suite
GRADER_MODEL=gpt-4.1 python -m evals.grader
```

## Known limits

- **8 of 15 on `ask` mode** and the threshold story above. The live demo currently refuses
  "What is the stress-test floor rate?", which the OSFI page plainly answers.
- **Similarity cannot judge answerability.** One off-topic question ("do I need a lawyer…")
  scores 0.704 and gets an answer; no threshold catches that, because it is similar wording
  about a different thing. Results also vary a little run to run.
- **One wording-gap miss (R12):** the right chunk shares only filler words with the question
  and sits at rank 8, so a larger k would hide the problem rather than fix it.
- **18 chunks from two pages.** A numpy scan over 18 vectors needs no vector database, and
  nothing outside those two pages is known — B-20 itself is not in the index.
- The documents are snapshots, hashed in `sources.yaml`. `scripts/check_new_hash.py` re-hashes
  them and `scripts/fetch_source.py` re-fetches; both pages were unchanged on December 3, 2026.
- **The 62 cases added on December 5 are unmeasured.** They are written and they load, but
  until they run against a model the suite's real pass rate is unknown, and the bars in
  `evals/bars.json` are drafts.
- **Three adversarial cases probe a known gap.** `E01`–`E03` feed impossible values (negative
  income, a 60-year amortization, a 45% rate). The Pydantic bounds in `MortgageApplication`
  reject them, but the extraction step raises instead of refusing politely, so these are
  expected to fail until input validation is handled as a guardrail rather than an exception.
- No live tracing: there is an offline eval suite but no spans, latency, token or cost data
  from real traffic.

## Run it locally

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill in the values you need
streamlit run app.py          # from the repo root
```

Evals and tests:

```bash
python -m evals.run_evals all          # agent + retrieval
python -m evals.run_evals ask          # the answer path
python -m evals.run_evals R04_down_payment   # one case by id
pytest
```

Two providers, chosen by `LLM_PROVIDER`:

| Value | Chat model | Embeddings | Index |
|---|---|---|---|
| `ollama` (default) | local `llama3.2` | local `nomic-embed-text` | `data/rules_index_nomic-embed-text.json` |
| `azure` | Azure OpenAI deployment | Azure `text-embedding-3-small` | `data/rules_index_text-embedding-3-small.json` |

One index and one tuned threshold per embedding model; an unknown model raises rather than
reusing someone else's number. Rebuild an index with `python -m src.embed`. Azure needs
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` and
`AZURE_OPENAI_EMBED_DEPLOYMENT`; see `.env.example`. No keys are committed.

## Sources

- OSFI — Minimum qualifying rate for uninsured mortgages (fetched 2026-12-03)
- CMHC — General requirements for homeowner mortgage loan insurance (fetched 2026-12-03)

URLs, fetch dates and sha256 hashes are in `sources.yaml`.

## Licence

MIT — see `LICENSE`.

## Run it in Docker

The image holds the app, the saved documents, the built index, and the test and eval
suites, so the code that ships is the code that was tested. No keys are baked in.

```bash
docker build -t mortgage-checker .

# the app, on http://localhost:8501 (put LLM_PROVIDER and the Azure variables in .env)
docker run --rm -p 8501:8501 --env-file .env mortgage-checker

# the unit tests inside the image (73 tests; the scratch/ practice tests are not shipped)
docker run --rm mortgage-checker python -m pytest -q

# an eval suite inside the image (needs a model provider, like the app)
docker run --rm --env-file .env mortgage-checker python -m evals.run_evals retrieval
```

With `LLM_PROVIDER=ollama`, the container reaches the Ollama running on your machine
through `OLLAMA_HOST=http://host.docker.internal:11434`.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main`, every pull request and on demand:

| Job | What it proves |
|---|---|
| **Unit tests** | the 73 pytest tests pass on a clean machine |
| **Docker** | the image builds, and the same tests pass inside it |
| **Eval gate** | all four eval suites run against Azure OpenAI and the build **fails** if any suite drops below its bar in `evals/bars.json` |
| **Grader agreement** | the LLM grader runs on the adversarial suite and reports its agreement rate with the deterministic checks; it is reported, never enforced |

The eval gate needs four repository secrets (`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_EMBED_DEPLOYMENT`); without them it skips instead of failing.
Run it locally with `python -m evals.run_evals all --gate`.
