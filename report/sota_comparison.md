# MuSiQue comparison with published systems

The latest full-development scores and reader experiments are in
[the follow-up comparison](frontier_comparison.md). This file records the
earlier evidence and reader baselines.

The SI650 retrieval pipeline uses a shared corpus of 101,958 train and development passages, 60 pool passages, 32 proposed sets, and five returned passages. Its current frozen reranker blends context and Qwen scores 60:40. The project has previously reviewed the development questions. These runs are replays of that public evaluation with the system configuration held fixed.

## Scope and metrics

Recall@5 averages the fraction of required passages among the five returned for each question. Complete@5 measures the fraction of questions with every annotated passage returned. FACTA calls the latter All-support Recall at five, or AR@5. Answer F1 measures normalized token overlap with answer aliases.

FACTA reports Recall@5 of 58.6% and answer F1 of 37.3% on 2,417 official development questions and a pooled corpus of 21,100 development passages. Its 1,000-question comparison reports Recall@5 of 62.2% and AR@5 of 32.6% on the HippoRAG benchmark. The full-development experiment uses Qwen3-8B for its LLM calls. [FACTA, Tables 1–3 and Appendix A.2](https://aclanthology.org/2026.findings-aacl.90.pdf).

G-reasoner reports 47.89% answer F1 in its full-development experiment, with 2,417 questions and 21,100 documents. Its 74.9% Recall@5 result is in the 1,000-question table. The paper describes the same sampling recipe as earlier HippoRAG work and lists 6,119 MuSiQue documents for that table. The public HippoRAG MuSiQue file contains 11,656. We use the 47.89% row for the full-scope answer comparison and retain the scope distinction for the 74.9% result. [G-reasoner, Tables 1, 3, 11 and 12](https://openreview.net/pdf?id=zJm9nmoahk).

GRITHopper reports a success rate at each successive retrieval hop, with another opportunity to return up to \(k\) passages at each step. These figures describe a different retrieval exercise from a single five-passage output. BEAR reports MuSiQue answer F1 on a 200-query subset under a token-based context budget. [GRITHopper, Sections 3.2 and 6.2](https://aclanthology.org/2026.eacl-long.5.pdf). [BEAR, Sections 4.1 and 5.3](https://aclanthology.org/2026.emnlp-main.1348.pdf).

## Voyager protocol

For the full-development comparison, we reconstruct the pooled index from every raw passage supplied with the official 2,417 questions. For the sampled comparison, we use the 1,000 questions and passage list released with HippoRAG. Every published question ID and text maps to the official development release. Every published passage maps to the existing project corpus after the original text normalization. The raw counts are 21,100 and 11,656. Normalization merges one pair of raw passages in each scope. Both replays use the frozen Qwen encoder, context ranker, dense bridge checkpoint, and 60:40 blend. [HippoRAG public corpus and question files](https://github.com/OSU-NLP-Group/HippoRAG/tree/d5c8329422e0a0b834a15874545cb6a74b4f9b26/reproduce/dataset).

To test an improvement under the original wide-corpus budget, we compare a coarse article index with and without a two-step, query-weighted walk over article-title mentions. The new paths can substitute up to 10 passages from previously uncovered titles. All routes use the same Qwen passage encoder and final 60:40 blend. The calibration comparison ranks complete-evidence accuracy equally across hop counts after requiring at least the reference's overall Complete@5. Any selected improvement is then replayed on the established assessment cohorts. These are lightweight uses of coarse-to-fine article access and structured links. [FACTA](https://aclanthology.org/2026.findings-aacl.90/), [G-reasoner](https://proceedings.iclr.cc/paper_files/paper/2026/hash/67e2da8af2476c7441c881fc253042a6-Abstract-Conference.html), [BEAR](https://aclanthology.org/2026.emnlp-main.1348/).

We also compare the existing FLAN-T5-base reader with pinned Qwen3-1.7B on exactly the same five seed-17 passages, both on the wide index and on the pooled development index. Both readers receive each passage clipped at 148 FLAN tokens, followed by the original five-passage ordering. Qwen retokenizes these spans in its non-thinking chat format. Each model can generate up to 16 answer tokens. This evaluates the reader and its input format jointly with the evidence itself fixed. [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B).

## Retrieval results

| Questions and corpus | System | Recall@5 | Complete@5 or AR@5 |
| --- | --- | ---: | ---: |
| 2,417 official dev, 101,958 passages | SI650 frozen blend | 56.57% | 23.13% |
| 2,417 official dev, 21,100 raw passages | SI650 frozen blend | 62.52% | 29.29% |
| 2,417 official dev, 21,100 passages | FACTA, reported | 58.60% | — |
| 1,000 HippoRAG sample, 11,656 raw passages | SI650 frozen blend | 65.38% | 33.33% |
| 1,000 HippoRAG sample | FACTA, reported | 62.20% | 32.60% |

Rebuilding the full-development corpus raises our own Recall@5 by 5.95 points on the same 2,417 questions, with a source-group paired 95% interval of [+5.02, +6.84]. This shifts the numerical comparison with FACTA from 2.03 points below in the wide setting to 3.92 points above in the comparable corpus scope. On the public subset, our point estimates are 3.18 points higher in Recall@5 and 0.73 points higher in Complete@5. The comparisons to papers are differences between reported point estimates. [FACTA, Tables 1–3](https://aclanthology.org/2026.findings-aacl.90.pdf).

The coarse article search reaches 26.33% on the calibration set and the query-weighted article walk reaches 26.27%, relative to 26.31% for the existing blend. On the 188 calibration questions with four hops, the walk raises complete pool coverage from 29.26% to 30.32%. Complete raw proposal coverage stays at 14.36%. The original pool wins the prescribed hop-macro criterion and remains the selected retrieval design for this experiment.

## Answering results and format intervention

On the full official development questions, FLAN-T5-base reaches 22.79% answer F1 with five passages from the wide index and 26.56% with five passages from the pooled development index. The latter is 10.74 points below FACTA and 21.33 points below G-reasoner on the comparable question and corpus scope, with distinct readers and systems in the papers. [FACTA Table 2](https://aclanthology.org/2026.findings-aacl.90.pdf). [G-reasoner Table 12](https://openreview.net/pdf?id=zJm9nmoahk).

The direct 16-token Qwen3-1.7B exchange reaches 9.09% answer F1 on the wide index and 10.14% on the development index. Manual inspection found frequent repetition of the question before reaching the answer. The fixed cap often ended generation partway through that sentence.

The follow-up borrows the explicit short-answer boundary from HippoRAG's MuSiQue reading prompt. On a pre-seeded 360-question sample from the existing calibration questions, we compare FLAN-T5 against Qwen3-1.7B with a prefilled answer marker and with a short evidence rationale followed by the answer marker. Both Qwen formats use one synthetic two-hop demonstration. The prefilled variant has a 16-token generation cap. The rationale variant has a 96-token cap and the scorer takes the answer following the final answer marker. The format is selected on calibration Answer F1, followed by exact match. Its full-development check is a replay after an earlier prompt failure was observed on those questions. [HippoRAG MuSiQue prompt](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/hipporag/prompts/templates/rag_qa_musique.py).

| Reader and scope | FLAN-T5 F1 | Qwen3-1.7B rationale F1 | Paired F1 change, pp | 95% interval, pp |
| --- | ---: | ---: | ---: | ---: |
| Calibration sample, 360 questions, wide corpus | 24.95% | 28.79% | +3.83 | [-0.95, +12.81] |
| Official dev, 2,417 questions, wide corpus | 22.79% | 23.70% | +0.91 | [-1.71, +3.32] |
| Official dev, 2,417 questions, development corpus | 26.56% | 26.70% | +0.14 | [-2.66, +2.67] |

The prefilled format scores 23.98% F1 on calibration. The rationale format wins calibration and both full-scope paired intervals include zero. Its 26.70% F1 on the fully scoped development comparison sits 10.60 points below FACTA and 21.19 points below G-reasoner. Compared with the direct Qwen run, the rationale format uses a longer output cap and a demonstration. [FACTA Table 2](https://aclanthology.org/2026.findings-aacl.90.pdf). [G-reasoner Table 12](https://openreview.net/pdf?id=zJm9nmoahk).

The seed-17 development-corpus replay contains all annotated support in 720 of 2,417 questions. On those 720, FLAN-T5 and the rationale reader reach 46.96% and 49.91% F1, respectively. On the other 1,697, they reach 17.90% and 16.85%. This is a descriptive comparison of question groups, which may also differ in difficulty. The same pattern is visible with the wide index, where the seed-17 complete and incomplete groups contain 564 and 1,853 questions.

## Evidence ordering

The evidence-interface preprint identifies passage position as a factor in reader performance. We test highest-scoring passage first, using the existing Qwen question–passage scores and the exact five passages that FLAN-T5 already receives. Reference passages are ordered by corpus ID. The two inputs have the same tokenized spans, format and generation cap. We choose the order by calibration F1, then exact match, and replay that choice on both official scopes. [Evidence Interfaces Shape How Retrieval-Augmented Readers Use Support, Table 8](https://arxiv.org/html/2607.17108v1).

| Scope | Original order F1 | Qwen-score order F1 | Paired change, pp | 95% interval, pp |
| --- | ---: | ---: | ---: | ---: |
| Calibration sample, 360 questions | 24.95% | 25.92% | +0.97 | [-0.89, +3.74] |
| Official dev, wide corpus | 22.79% | 22.16% | -0.63 | [-1.94, +0.63] |
| Official dev, development corpus | 26.56% | 25.16% | -1.40 | [-2.70, -0.17] |

The relevance-first order wins calibration and lowers F1 on both official replays. The reference order is the stronger setting in the full-development results. The reranker estimates passage relevance, while the cited study's position stress test moves passages identified by gold support annotations.

## October 2026 DeFT-RAG comparison

We verified the LogicRAG release cited by DeFT-RAG against the HippoRAG release used above. All 1,000 question IDs and texts match. Both releases contain 11,656 raw passages, with identical title and text sets after the original normalization. We replay seed-17 evidence with the same FLAN-T5 and calibration-selected Qwen reader used on full development. [LogicRAG dataset revision](https://github.com/chensyCN/LogicRAG/blob/72a298c95ffd75890c7f9c28fd1c094201f669a7/dataset/musique.json). [DeFT-RAG, Section 4.1](https://arxiv.org/html/2610.37826v1).

| System on the verified 1,000-question subset | Answer F1 | Difference from SI650 rationale reader, pp |
| --- | ---: | ---: |
| SI650, FLAN-T5-base | 27.09% | -2.24 |
| SI650, Qwen3-1.7B rationale | 29.33% | 0.00 |
| FACTA, Qwen3-8B, reported | 38.50% | +9.17 |
| FACTA, GPT-4o-mini, reported | 44.30% | +14.97 |
| DeFT-RAG, GPT-4o-mini, reported | 58.70% | +29.37 |
| DeFT-RAG, Qwen3.6-35B-A3B, reported | 61.50% | +32.17 |

Our paired FLAN-to-Qwen change is +2.24 points with a 95% interval of [-1.30, +5.96]. The cross-paper differences are system-level point estimates. SI650 sends one set of five passages to the reader. DeFT-RAG uses up to six reasoning steps and can retrieve ten candidates and retain up to five passages at each step. It uses the answer to one sub-question to form the next. That is a specific mechanism to test for evidence-chain gaps under SI650's final five-passage constraint. [FACTA, Table 1](https://aclanthology.org/2026.findings-aacl.90.pdf). [DeFT-RAG, Algorithm 1 and Table 2](https://arxiv.org/html/2610.37826v1).

The later Voyager study tests one grounded sub-question on the full
101,958-passage project index. It raises official Complete@5 from 23.13% to
26.82%. With the earlier development-only evidence fixed, a fitting-only
FLAN-T5 adapter reaches 29.11% Answer F1. The paired change is +2.55
points with interval [-0.27, +5.03]. The difference from FACTA's
development-scope F1 is 8.19 points. [Follow-up experiment record](adaptive_decisions.md).
