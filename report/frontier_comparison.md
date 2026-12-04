# Matched-corpus comparison and reader capacity

The Voyager run ~/si650_evidence_sets_20261124_frontier reuses the 2,417
MuSiQue-Answerable official development questions in two corpus settings.
The first rebuilds the development union used by FACTA, with 21,100 raw
passages and 21,099 canonical title-and-text pairs. The second retains the
101,958-passage train-plus-development index used in the original project.
The public development questions were used in earlier project evaluations.

## Evidence retrieval

The frozen grounded sub-question repair runs separately within each index.
On the development-only replay, both lexical search and dense search are
limited to the published corpus manifest. All returned pools were checked
against the manifest. The two scoring passes each preserve 60 passage
candidates and 32 proposals, and each reader receives five passages.

| 2,417 official questions | Corpus | Recall@5 | Complete@5 |
| --- | --- | ---: | ---: |
| Earlier context and Qwen blend | Development only | 62.52% | 29.29% |
| Grounded sub-question repair | Development only | 64.89% | 33.17% |
| Repair with direct sub-question relevance | Development only | 65.21% | 33.64% |
| Earlier grounded repair | Train and development | 58.85% | 26.82% |
| Repair with direct sub-question relevance | Train and development | 59.26% | 27.75% |
| Published FACTA | Development only | 58.60% | — |

The matched-corpus repair raises Recall@5 by 2.37 points ([+1.79, +2.97])
and Complete@5 by 3.88 points ([+2.79, +5.10]) over the previous replay.
Reranking the same candidate sets adds up to 0.25 times the positive
sub-question relevance of the best nominated paragraph when the set
also contains the grounded anchor. The Qwen3-Reranker-0.6B scores these
question–paragraph pairs. Calibration chooses the added score by mean
per-hop Complete@5, with overall completeness at least the reference.
Its paired Complete@5 change is +0.47 points ([+0.26, +0.72]) on the
matched corpus and +0.92 ([+0.58, +1.31]) on the wide corpus.
Each interval resamples groups on the same questions. FACTA's reported
point estimate is a cross-system comparison. [FACTA Table 2](https://aclanthology.org/2026.findings-aacl.90.pdf).

## Reader screening

The 360-question calibration screen compares Qwen3-8B and Qwen3.6-35B-A3B
in Q4_K_M, using a constrained short JSON answer and a brief rationale
followed by an answer marker. Both use the same five passages clipped at
148 FLAN tokens. The 8B and 35B models are pinned to public GGUF revisions
and llama.cpp b12683 with CUDA 12.8. There is no external generation API.
The 35B checkpoint has 3B active parameters per token and comes from the
same base family as the larger-backbone DeFT-RAG comparison. Quantization,
prompts, and retrieval differ across systems. [Qwen3.6 model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). [DeFT-RAG](https://arxiv.org/html/2610.37826v2).

| Reader on identical calibration evidence | F1 |
| --- | ---: |
| Adapted FLAN-T5 | 28.71% |
| Previous grounded two-reader system | 34.53% |
| Qwen3-8B short JSON | 34.23% |
| Qwen3-8B rationale | 32.53% |
| Qwen3.6-35B brief rationale | 33.16% |
| Qwen3.6-35B short JSON | 42.08% |
| Qwen3.6-35B short JSON with permitted text-span fallback | 38.20% |

The short 35B reader gives valid JSON on all 360 queries. The rationale
outputs contain the expected answer marker on 284 queries and reach
the generation limit on 78. The initial cold CUDA smoke request timed
out at 45 seconds. The same pinned runtime completes the screen with
a longer request timeout. The sample winner advances to all 1,818
calibration questions before the official scores are read.

The clipping audit finds 124 official questions in the matched-corpus
replay whose selected raw passages contain an accepted answer phrase
that disappears at the 148-token cap. The audit measures answer-string
visibility. The longer input is evaluated with the same five passages.

Full calibration gives the selected short reader 43.10% F1 across 1,818
questions, up from 33.93% with the previous policy (paired +9.17 points,
[+6.11, +13.96]). On the 360-question panel, increasing the clip from 148
to 384 FLAN tokens with the same five passages gives 44.84% F1, a paired
gain of 2.76 points ([+0.23, +5.75]).

## Full development answer quality

| System | Index | EM | Answer F1 |
| --- | --- | ---: | ---: |
| Published FACTA | Development | 27.80% | 37.30% |
| Published Qwen3-Emb-8B baseline from G-reasoner | Development | 29.21% | 42.04% |
| Published G-reasoner | Development | 33.64% | 47.89% |
| Anchored repair, adapted FLAN | Development | 22.47% | 31.12% |
| Anchored repair, 35B at 148 FLAN tokens per passage | Development | 33.84% | 44.00% |
| Direct relevance, 35B at 384 FLAN tokens per passage | Development | **36.33%** | **46.88%** |
| Previous two-reader fallback | Train and development | 21.97% | 30.32% |
| Anchored repair, 35B at 148 FLAN tokens per passage | Train and development | 28.75% | 38.90% |
| Direct relevance, 35B at 384 FLAN tokens per passage | Train and development | **30.70%** | **41.33%** |

The 35B reader gains 12.89 F1 points ([+10.68, +15.39]) over adapted FLAN
on identical evidence in the development-only corpus and 8.59 points
([+6.70, +10.51]) over the two-reader fallback in the original corpus.
Direct relevance and longer text yield a further 2.88 points
([+0.93, +5.19]) and 2.43 points ([+0.81, +4.29]), respectively.
The total paired gain in the original corpus is 11.02 points
([+8.72, +13.53]). The new results cover every official development
question. On the development-only index, 2,096 of the 2,417 final
inputs were regenerated. On the original index, 2,072 were regenerated.
Existing predictions are reused only for inputs with identical passage
IDs and text.
The final reader and reranking procedure score 5.55 points higher in
the development-only replay than in the wider replay on the same
questions (paired interval [+3.58, +7.48]).

The final development-only F1 is 9.58 points above FACTA's and 1.01
below G-reasoner's. Recall@5 is 6.61 points above FACTA's. Exact match
is 2.69 points above G-reasoner's.
FACTA uses a Qwen3-8B reader. G-reasoner reasons over an extracted graph.
These paper scores are point estimates from the same 2,417-question
development scope. Reader, inference, and graph budgets differ across
methods. [FACTA Table 2](https://aclanthology.org/2026.findings-aacl.90.pdf).
[G-reasoner Tables 11 and 12](https://proceedings.iclr.cc/paper_files/paper/2026/file/67e2da8af2476c7441c881fc253042a6-Paper-Conference.pdf).

DeFT-RAG evaluates 1,000 questions from the LogicRAG split, retaining up
to five relevant passages per step for up to six steps.
[DeFT-RAG Table 2 and Section 4.2](https://arxiv.org/html/2610.37826v2).

## Separate effects of passage text and reranking

The 35B reader stays fixed in this follow-up ablation. The two extra
arms require regenerating only the 74 development-only and 93
train-and-development questions where direct relevance changes the set.
Every arm is scored on all 2,417 questions.

| Settings | Development-only F1 | Train-and-development F1 |
| --- | ---: | ---: |
| Anchored ranking, 148 tokens | 44.00% | 38.90% |
| Anchored ranking, 384 tokens | 46.66% | 40.72% |
| Direct relevance, 148 tokens | 44.28% | 39.63% |
| Direct relevance, 384 tokens | 46.88% | 41.33% |

With anchored ranking, increasing the cap adds 2.66 points
([+0.72, +4.96]) in the development-only corpus and 1.81 points
([+0.17, +3.75]) in the wider corpus. At the longer cap, the relation
score adds another 0.22 ([+0.01, +0.45]) and 0.62 ([+0.28, +1.00])
points, respectively. The full-development ablation measures the effects
after the final configuration was selected on calibration.

## Diagnostic results

| Hop count | Questions | Development-only F1 | Train-and-development F1 |
| --- | ---: | ---: | ---: |
| 2 | 1,252 | 54.20% | 49.84% |
| 3 | 760 | 44.69% | 38.13% |
| 4 | 405 | 28.37% | 21.06% |

The development-only reader's mean input grows from 657 to 786 Qwen
tokens. It emits about 15 tokens per answer in both configurations.
Its final F1 is 76.38% on the 817 questions with all annotated passages
in the five presented and 31.82% on the other 1,600. The question
groups can differ in difficulty. Final four-hop Complete@5 is 1.15% on
development-only and 0.49% on train and development, averaged over seeds.

Allowing 112 hidden thinking tokens gives 44.36% F1 on the same
360-question long-context calibration panel, with 358 valid JSON
answers. The paired change from the short-answer policy is −0.48 points
([−1.86, +2.16]). The final replay retains short generation.
