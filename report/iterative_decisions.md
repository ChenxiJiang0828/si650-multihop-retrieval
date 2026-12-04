# Iterative evidence retrieval and set selection

The literature run's pool-context ranker is the reference in this follow-up. Each variant uses 60 pool passages, sends 32 distinct five-passage proposals to the final scorer, and returns one proposal. All three scoring seeds are evaluated on each question and averaged before bootstrapping source components.

## Protocol fixed before the new runs

1. Screen alternatives on the existing 1,818 calibration questions using the same 6,000 fitting questions. Compare proposal search on the exact same pool and scorer. Separately compare longer evidence-conditioned retrieval paths using complete-pool coverage. The baseline is the previous title-link and dense-bridge pool.
2. For pool comparisons, keep variants at or above the reference's overall Pool Complete@60 and rank by mean Pool Complete@60 across hop counts. For end-to-end system selection, keep variants at or above the reference's overall Complete@5 and rank by mean Complete@5 across the three hop counts. Use overall Complete@5 and then Recall@5 as ties for end-to-end selection. The reference can win each comparison.
3. Freeze the end-to-end configuration before replaying the earlier assessment and official development questions. Before screening, use metadata to reserve every official-train source component untouched by either earlier split. This reservation produces 162 questions across 128 groups, including 11 three-hop questions. Use the reserve only after locking the configuration. Its four-hop count is zero. The 348 internal and 405 official development four-hop questions are reused evaluation cohorts. The release test is outside this study.

## Hypotheses

- A frozen pool-context head estimates support at the passage level. Proposing sets from these scores can convert more fully covered pools into feasible proposals. A lightweight conditional head may improve combinations by estimating which other passage is useful given the current partial set. Compare both with the original proposal generator while retaining leading original and frozen cross-encoder proposals.
- A dense retriever conditioned on two or three prior documents may find further bridges that the previous one-anchor search did not reach. Compare the transferred one-anchor adapter with an adapter trained on longer and partially misleading states before choosing a pool.

The proposal work draws on dynamic passage selection and the use of multiple partial hypotheses in beam retrieval. [Dynamic Passage Selector](https://arxiv.org/abs/2508.09497), [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96/).

## Calibration outcomes

| Intervention | Overall Complete@5 | Set Complete@32 |
| --- | ---: | ---: |
| Prior pool-context reference | 23.87% | 42.57% |
| Support-score proposals with the frozen ranker | 23.52% | 44.39% |
| Conditional proposals with the frozen ranker | 22.61% | 44.33% |
| Support-score proposals with matched listwise retraining | 24.95% | 44.39% |
| Original proposals with exact-match supervision and hop weighting | 23.56% | 42.57% |
| Support-score proposals with exact-match supervision and hop weighting | 24.79% | 44.39% |

The support-score generator added complete options under the same pool, but both proposal generators transferred poorly with the frozen ranker. Retraining on the support-score lists recovered the loss. The weighted exact-match objective was selected by the predeclared hop-macro criterion because the gains were spread more evenly across hop categories. The 6,000 fitting queries were reused. Each new scoring cell ran for six epochs at batch size 64 with the same three seeds as the reference.

The trained three-anchor retriever raised calibration Pool Complete@60 from 50.77% to 52.04%. The increase in four-hop pool completeness was one question out of 188. Four learned query directions raised pre-slot Set Complete@32 from 41.86% to 42.85% while four-hop pool completeness declined from 29.26% to 27.13%. Their combination with the selected scoring method reached 23.63% and 22.19% overall Complete@5, respectively. The end-to-end lock kept the prior retrieval pool and selected the new proposal and weighted scoring method.

## Frozen evaluations

| Cohort | Reference | Locked | Change, pp | 95% interval, pp |
| --- | ---: | ---: | ---: | ---: |
| Reused internal assessment, 2,451 | 25.70% | 25.84% | +0.14 | [-0.80, +1.01] |
| Reused official development, 2,417 | 21.76% | 21.78% | +0.01 | [-0.78, +0.87] |
| Previously unused source groups, 162 | 23.25% | 25.31% | +2.06 | [-1.02, +5.06] |

Changes are calculated before rounding. Overall improvements remained inconclusive. Internal four-hop Complete@5 moved from 0.86% to 1.44%, driven by six additional successes among 1,044 question-seed pairs in two source groups. On official development it moved from 0.49% to 0.58%, one additional success among 1,215 question-seed pairs. The new method had only 11 previously unused three-hop questions available, and the new cohort had zero four-hop questions.

For the internal four-hop cohort, the top 60 included every required article title on 51 questions, and all annotated paragraph IDs on 37. The coverage breakdown was 297 missing at least one article, 14 missing a specific paragraph despite recovering all titles, and 37 with every annotated paragraph in the pool. The official-development equivalents were 331, 40, and 34. This is a diagnostic based on title matching. The reported success metric uses the original paragraph IDs.

With the same five passages per answer, the seed-17 fixed FLAN-T5 reader's F1 was 28.02% for the reference and 28.15% for the frozen update. The paired F1 change was +0.14 points (95% interval [-0.80, +1.11]); exact match changed from 20.48% to 20.32%.

## Stronger frozen paragraph scoring

Following the small frozen gains, an additional screen uses pinned Qwen3-Reranker-0.6B to score the 60 passages in the prior pool. It tests using the mean of Qwen passage logits within each of the original 32 sets, blending standardized set scores at a fixed 60:40 context-to-Qwen weight, and generating 32 sets from the Qwen passage signals before applying that same blend. The calibration rule is the same as above. Confirmatory wording is reserved for the untouched source-group comparison above. Any Qwen checks on the established two assessment cohorts are replays. [Qwen3-Reranker model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

The fixed blend was locked on calibration at 26.31% overall Complete@5, relative to 23.87% for the prior reference. Before reviewing either Qwen assessment, we also specified a single compute-efficiency ablation. It applies the locked blend only when the frozen seed-17 ranker's top-two standardized set-score margin falls at or below the calibration median. The budget comparison counts Qwen passage scores that a deployed gate would request. The offline analysis reuses the full scores.

| Cohort | Reference Complete@5 | Full blend | Full gain and 95% interval, pp | Gated blend | Qwen scores saved by gate |
| --- | ---: | ---: | --- | ---: | ---: |
| Reused internal assessment, 2,451 | 25.70% | 27.54% | +1.84 [+0.87, +2.64] | 26.68% | 46.6% |
| Reused official development, 2,417 | 21.76% | 23.13% | +1.37 [+0.73, +2.06] | 22.42% | 49.2% |
| Small source-group replay, 162 | 23.25% | 23.66% | +0.41 [-1.62, +2.34] | — | — |

The Qwen blend raises conditional selection among feasible sets on the internal assessment from 59.83% to 64.10%. Every model in this comparison receives the same proposals. The largest gains are on two-hop questions. Four-hop Complete@5 is 0.77% on the internal assessment and 0.58% on official development. The gated blend gains +0.98 points on the internal assessment ([+0.43, +1.45]) and +0.66 on official development ([+0.22, +1.14]) over the prior scorer. The 162-question cohort had already been used for the earlier frozen configuration, so the Qwen result is a small replay.

The frozen reader uses seed-17 evidence from the strongest previously evaluated context ranker or the Qwen blend. Answer F1 rises from 28.02% to 28.92% (+0.90 points, paired 95% interval [+0.11, +1.59]). Answer exact match rises from 20.48% to 20.93%, with a paired interval of [-0.34, +1.20] points. On an RTX 2080 Ti, scoring a warmed query's 60 passages adds a median 594 ms and p95 601 ms, including formatting and tokenization. These latency quantiles use 32 separate queries and measure the added scorer alone.

The full blend provides the strongest supported evidence-selection result in these experiments. The confidence gate is a lower-cost option. The limiting error for longer chains is the absence of needed articles in the 60-passage pool. The stronger scorer improves selection from the evidence that was retrieved.
