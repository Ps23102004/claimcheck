# claimcheck — spec

**Every sentence an AI tells you, checked against the sources it cited.**

Paste an AI answer and the sources it was given. `claimcheck` splits the answer
into individual factual claims and marks each one: supported by the sources,
unsupported, or contradicted. Runs entirely on your machine.

Citations create the *feeling* of grounding. A footnote next to a paragraph does
not mean every sentence in that paragraph is in the source — and in practice,
often one or two aren't. Nobody checks, because checking is tedious.

## Why this doesn't exist

Searching returns one 0-star repo. Ragas, DeepEval and TruLens all do
**faithfulness scoring for developers building RAG pipelines** — batch
evaluation, aggregate metrics, CI gates.

None of them answer the consumer question: *this specific answer, in front of me
right now — which sentences can I trust?* Developer eval produces a number.
This produces a marked-up document.

## The pipeline

```
answer + sources → split claims → retrieve evidence → judge each → marked-up view
```

**Split into claims** (model). One verifiable assertion per claim. Compound
sentences split; opinions, hedges, and questions are marked `not-a-claim` rather
than forced into a verdict — a tool that judges "this might be worth
considering" as unsupported is noise.

**Retrieve evidence** (embeddings, no model call). Chunk the sources, embed with
`nomic-embed-text`, and pull the top-k chunks per claim. Deterministic and fast.

**Judge** (model). Given claim + retrieved chunks only, return one of:

| Verdict | Meaning |
|---|---|
| `supported` | the chunks state this |
| `partial` | partly stated; some detail is not in the sources |
| `unsupported` | the sources don't address it either way |
| `contradicted` | the sources say something incompatible |
| `not-a-claim` | opinion, hedge, question, or instruction |

**`unsupported` is not `false`.** It means *not in these sources*. The
distinction has to be visible in the UI, not buried in docs — conflating them
would make the tool a liar in the opposite direction.

Every verdict must carry the exact quoted span it relied on. A verdict without
evidence is not shown.

## Why a small model works here

Judging one short claim against 2-3 retrieved chunks is a bounded, local
decision — not open-ended reasoning. Short input, fixed label set, many
independent calls. That's the shape a 2B handles well, and per-call cost is zero.

The heavy lifting is retrieval, which is embeddings, not generation.

## Inputs

- Paste text directly
- `--sources` files (txt/md/pdf) or URLs (fetch is explicit and opt-in, never automatic)
- Claude Code / ChatGPT conversation JSON, with sources taken from tool results

## Frontend — Apple Glass

Local web UI, single page, offline, no build step.

The answer renders as a document with per-claim underlines in verdict colours.
Click a claim: a glass panel slides in with the retrieved evidence, the exact
quoted span highlighted, and the verdict's reasoning.

Colour is the secondary signal, never the only one — icons and text labels
carry the verdict too, so it works for colourblind readers and in monochrome.

Dark-first, layered translucency, continuous rounded corners, depth via
z-stacking. Spring motion that settles. Honour `prefers-reduced-motion` and
`prefers-reduced-transparency`.

## Honesty requirements

- The tool checks claims against **the sources you gave it**. It is not a
  fact-checker against reality, and must never imply it is.
- Retrieval can miss. An `unsupported` verdict may mean the evidence was there
  and the retriever failed. Show the retrieved chunks so the user can see what
  was actually considered, and let them re-run a claim against the full source.
- Report per-verdict counts honestly, including `not-a-claim`. A tool that
  quietly drops the sentences it couldn't handle is inflating its own coverage.
- Never render a confidence number the model didn't earn. If it can't be
  calibrated, don't show one.
