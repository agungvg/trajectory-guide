# TrajectoryGuide — WSDM Cup 2027 Agentic Search

Hybrid retrieval + reranking + adaptive guidance over instruction
trajectories for the fixed agent in ALFWorld, WebShop and HotpotQA.
CPU-only, offline, **stdlib-only** — no model download, no network, no keys.

> ⚠️ **Registration status (verified 26 Dec 2026):** official registration
> closed **23:59 Hong Kong time (UTC+8), 22 Dec 2026** and the Google Form is
> no longer accepting responses. 27 Dec is the *mid-term submission cutoff*
> for already-registered teams, not registration. See
> `REGISTRATION-DRAFT.md` for the late-exception appeal draft. This repo is
> the ready-to-submit baseline if an exception is granted (final deadline
> 5 Feb 2027) and a reusable agentic-search component regardless.

## Method

The organizers fix the agent, model (Qwen3.5-9B in the starter kit), tools
and budget (300 s / 50 actions / 50 model calls per task). The only thing a
submission controls is the guidance text returned before each model call.
Official validation baselines: No Retrieval 0.1988 · Random 0.3282 ·
BM25 0.4141 · Dense Static (BGE-small) 0.4278.

TrajectoryGuide improves on single-trajectory BM25/Dense in four ways:

1. **Hybrid retrieval** — BM25 + TF-IDF cosine over word and char 4-grams,
   fused with Reciprocal Rank Fusion, per domain.
2. **Procedure rerank** — verb/procedure match (heat/clean/cool/search…)
   weighted above noun overlap, plus trajectory quality (success, brevity).
   Procedures transfer across objects; nouns don't.
3. **MMR diversity** — top-3 guidance examples are de-duplicated so the
   agent sees varied procedures, not three copies of one.
4. **Adaptive guidance composition** — generalized action skeleton (object
   numbers/locations stripped), domain playbook (ALFWorld transformation,
   WebShop constraint-checking, HotpotQA bridge-entity), current-state
   summary, and loop/stuck detection from interaction history.

Interface (starter-kit compatible, duck-typed):
`create_algorithm()`, `prepare(trajectories, domain)`, `reset(domain)`,
`get_guidance(goal, observation, available_actions, history) -> Guidance(text, retrieved_ids)`.

## Honest local evaluation

`python3 eval_harness.py` — synthetic labeled corpus (32 trajectories,
16 held-out queries across 8 procedure families). This measures
procedure-retrieval quality only; it is **not** an estimate of the official
hidden-test score (that requires the gated 5.6 GB dataset + fixed agent).

| Mode | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| BM25 only | 0.750 | 1.000 | 0.875 |
| Hybrid (BM25+TF-IDF RRF) | 0.812 | 1.000 | 0.906 |
| **Hybrid + rerank (this method)** | **1.000** | **1.000** | **1.000** |

Tests: `python3 -m pytest tests/ -q` (6 tests; also runnable as plain
functions without pytest).

## Submission packaging (official format)

One `submission.zip` whose top level contains exactly:
`algorithm-image.tar`, `algorithms/`, `docker/Dockerfile.algorithm`,
`docker/requirements.algorithm.txt`, `.dockerignore`, `README.md`.
Image tag: `trajectory-guide:cpu`, method path:
`algorithms/methods/trajectory_guide.py`, build:
`docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t trajectory-guide:cpu .`
No extra models or training data; no trajectory corpus or answer bank in
the image (per rules). 5 submission attempts total per team, never reset.
Portal: https://wsdm2027-submission-portal.wsdm2027-cup.workers.dev

## Next steps to beat Dense Static (0.4278) if admitted

- Download gated HF dataset (`agentic-search-review-team/agentic-search`,
  ~5.6 GB), wire `prepare()` to the real corpus format, run dev tasks.
- Bake BGE-small-en-v1.5 embeddings into the image as a third RRF leg.
- Per-step re-retrieval keyed on current observation + remaining sub-goal.
- Tune guidance length / top-k on the 50 dev tasks per domain.

## Team

Agung Premana (Lyso) — solo, Jakarta, Indonesia. GitHub: agungvg.
