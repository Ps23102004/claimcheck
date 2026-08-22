# claimcheck

**Every sentence an AI tells you, checked against the sources it cited.**

Paste an AI answer and the sources it was given. `claimcheck` splits the answer into
individual factual claims and marks each one: supported by the sources, unsupported,
or contradicted. Runs entirely on your machine.

## The problem

Citations create the *feeling* of grounding. A footnote next to a paragraph does not
mean every sentence in that paragraph is actually in the source — in practice, often
one or two aren't. Nobody checks, because checking by hand is tedious, and the
sentence that's wrong rarely announces itself.

## Why this doesn't already exist

Searching returns one 0-star repo. Ragas, DeepEval, and TruLens all do **faithfulness
scoring for developers building RAG pipelines** — batch evaluation, aggregate
metrics, CI gates. None of them answer the consumer question: *this specific answer,
in front of me right now — which sentences can I trust?* Developer eval produces a
number. `claimcheck` produces a marked-up document.

## How it works

```
answer + sources -> split into claims -> retrieve evidence -> judge each claim -> marked-up view
```

- **Split into claims** (model call). One verifiable assertion per claim — compound
  sentences get split; opinions, hedges, and questions are marked `not-a-claim`
  rather than forced into a verdict.
- **Retrieve evidence** (embeddings, no model call). Sources are chunked and embedded
  with `nomic-embed-text`; the top-k chunks per claim are pulled deterministically.
- **Judge** (model call). Given a claim plus its retrieved chunks only, the model
  returns one of five verdicts:

  | Verdict | Meaning |
  |---|---|
  | `supported` | the chunks state this |
  | `partial` | partly stated; some detail is not in the sources |
  | `unsupported` | the sources don't address it either way |
  | `contradicted` | the sources say something incompatible |
  | `not-a-claim` | opinion, hedge, question, or instruction |

  Every verdict must carry the exact quoted span it relied on — a verdict without
  evidence is never shown.

Judging one short claim against 2–3 retrieved chunks is a bounded, local decision,
not open-ended reasoning — the shape a small local model handles well. The heavy
lifting is retrieval (embeddings), not generation.

## Install

No dependencies to install — pure Python standard library. You need:

- Python 3.10+
- A local [Ollama](https://ollama.com) server with `gemma4:e2b-mlx` (judging) and
  `nomic-embed-text` (retrieval) pulled

```bash
git clone <this-repo>
cd claimcheck
python3 cli.py check --answer-file fixtures/demo_answer.txt \
  --sources fixtures/demo_source_1.txt fixtures/demo_source_2.txt
```

## Usage

```bash
# check an inline answer against source files
python3 cli.py check --answer "The rocket reached orbit in 1958." --sources source.txt

# read the answer from a file, print JSON instead of formatted text
python3 cli.py check --answer-file answer.txt --sources a.txt b.txt --json

# retrieval only, no model verdicts (fast, no Ollama needed)
python3 cli.py check --answer-file answer.txt --sources a.txt --no-llm

# serve the local web UI
python3 cli.py serve
```

Sources can be local files (`.txt`/`.md`/`.pdf`) or URLs (fetch is explicit and
opt-in via `--allow-url-fetch`, never automatic), or claims can be pulled straight
out of a Claude Code / ChatGPT conversation export, sourced from the tool results in
that conversation.

## Measured results

`verify_fixture.py` runs the real pipeline (live Ollama calls, no mocking) against
the shipped fixtures and checks output against hand-labeled ground truth:
**6/6 correct on strict verdicts (`supported`/`unsupported`/`contradicted`/
`not-a-claim`) across 3 runs.**

## Limitations

- **`partial` vs. `supported` is unreliable on bundled claims.** When one claim
  packages two assertions and only one is confirmed by the sources, the model
  reproducibly grabs the confirmed half and calls the whole claim `supported`
  instead of `partial`. This is a real, repeatable failure mode of the current
  prompt on the 2B model, not a hypothetical edge case — it's called out here
  rather than left for you to discover.
- Retrieval can miss: an `unsupported` verdict may mean the evidence existed and the
  retriever simply didn't surface it. The retrieved chunks are always shown so you
  can see what was actually considered.
- Checks claims against **the sources you gave it** — it is not a fact-checker
  against reality, and does not claim to be.
- Accuracy numbers above are for `gemma4:e2b-mlx` specifically; other local models
  will score differently.

## Honesty

**`unsupported` is not `false`.** It means *not in these sources*, not "wrong" — the
UI marks it in a neutral color for exactly this reason, never red. Per-verdict
counts, including `not-a-claim`, are always reported in full; a tool that quietly
drops the sentences it couldn't handle would be inflating its own coverage. No
confidence number is ever shown for a verdict the model didn't earn a calibrated
score for.

## License

MIT — see [LICENSE](LICENSE).
