# Further validation of the five-passage system

The starting point is the previously verified Voyager replay. It reaches
46.88% answer F1 and 36.33% exact match on the development-only index,
and 41.33% F1 and 30.70% exact match on the original 101,958-passage
index. Both results cover all 2,417 public MuSiQue-Answerable development
questions. The reading limit is five passages and 384 FLAN tokens per passage.

## A second grounded search

A fixed Qwen3-4B-Instruct planner reads the five selected passages and
tries to name another missing relation. It must copy a candidate anchor
from the visible passages and use the anchor in a standalone question.
We discard normalized repeats of the earlier search. The extra sparse
and dense search uses the declared index, preserves the incumbent five
for each of three ranking seeds, and considers 60 pool passages and 32
candidate sets. A proposed replacement must include the new anchor and
a previously absent target with positive sub-question relevance. Its
score must exceed the incumbent by 0.08 after adding relevance terms
for both searches.

On 1,818 calibration questions, 156 second searches pass the planner's
checks. It generates 940 repetitions of the previous search, or 51.71%
of the questions. Complete Pool@60 moves from 57.59% to 58.53%. We try
new relation weights 0.25, 0.50, and 1.00 and select 1.00 by mean
three- and four-hop Complete@5, with overall Recall@5 and Complete@5
both at least the first-search baseline. Complete@5 rises from
29.85% to 30.31% (paired +0.46 points, 95% interval [+0.20, +0.81]).
All reported retrieval metrics average three seeds. Confidence intervals
resample source groups.

On the development-only replay, Recall@5 rises from 65.21% to 65.41%
and Complete@5 moves from 33.64% to 34.08% (+0.44 points, [+0.10, +0.96]).
Three-hop completeness increases from 16.23% to 16.89%, and four-hop
completeness increases from 1.15% to 1.32%. The controlled answer
comparison uses Qwen3.6-35B-A3B at the same clipping and token limits.
Prompts with unchanged passage IDs and text reuse their saved predictions.

## Reader capacity and passage order

We screened the official Qwen3.8-27B conversion in Q4_K_M using the same
360 calibration questions, five passage texts, and short JSON answer
prompt as the Qwen3.6-35B-A3B control. It produced valid answers for
360 questions. F1 was 45.10% versus 44.84%, a paired difference of +0.26
points (95% interval [−3.20, +5.89]). With two 2080 Ti GPUs per replica,
generation throughput was about 0.62 questions per second against 1.87
for the 35B control. These figures describe the measured configurations.
[Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B).
[GGUF checkpoint](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/efbb3b1f70a21d97fd4495240648405f7228554f).

The two readers agree after answer normalization on 207 questions.
Across 153 disagreements, the per-question higher F1 would average
52.22% over the full panel. This upper bound uses the answer key.
Only the 27B answer appears after normalization in the visible passages in 14
cases. The mean F1 of the two readers in those cases is 15.00% and
37.55%, respectively. We therefore test a policy that queries 27B only
when the 35B answer is absent from the context. The policy accepts a
valid alternative if its normalized text appears in a passage.

Moving the passage with the highest whole-question reranker score to
the end gives 45.64% F1 (paired +0.80 points, [−0.56, +3.49]), and
moving it to the start gives 43.37% (−1.47, [−3.34, +1.49]). The
360-question reader panel precedes query repair, so it contains none
of the later nominated targets. A separate comparison uses the
actually selected anchor and target together. Passage order is
motivated by evidence from controlled multi-hop QA.
[Yu et al., NAACL Findings 2025](https://aclanthology.org/2025.findings-naacl.360/).

## Full-development answer replay

| Index | First-search F1 | Second-search F1 | Paired F1 change | Second-search EM |
| --- | ---: | ---: | ---: | ---: |
| Development only | 46.88% | 47.05% | +0.17 [−0.01, +0.37] | 36.49% |
| Train and development | 41.33% | 41.60% | +0.26 [−0.04, +0.57] | 31.03% |

On the wider corpus, Recall@5 increases from 59.26% to 59.46% and
Complete@5 increases from 27.75% to 28.11% (paired +0.36 points,
[+0.14, +0.62]). The two reader replays generate answers for 56
and 71 sets that change and score every question. At the reader's
seed, they gain 11 and 10 complete sets, respectively, with none
lost. The development-only F1 is 0.84 points below the published
G-reasoner result. [G-reasoner Table 12](https://proceedings.iclr.cc/paper_files/paper/2026/file/67e2da8af2476c7441c881fc253042a6-Paper-Conference.pdf).

A three-hop query asks for the owner of a performer's label. The earlier
answer gives the label, Warner Bros. Records. The second search retrieves
an annotated Warner Records paragraph, and the reader gives Warner Music
Group. Several related questions use the same final link, so intervals
resample source groups.

A planning-budget replay calls the second planner only when the first set
contains the first anchor and a nominated target. This yields 1,207 of
2,417 calls and 33.95% Complete@5 on development-only, and 1,150 calls
and 28.08% on the wider index. The corresponding answer F1 values are 47.00% and 41.48%. The replay counts calls using frozen,
per-question outputs.

## Confirmation of reader controls

The selective fallback pilot increases F1 by 0.88 points on the 360
training-side calibration sample. On the 1,458 other calibration
questions it calls 27B on 264 questions and accepts 81 answers. F1
changes from 44.61% to 44.34% (paired −0.26 points, [−0.91, +0.88]).
The two samples have disjoint questions and can share source groups.
The locked reader remains the single 35B model.

An ordering check uses 382 questions for which the first repaired set
contains an anchor and positively scored target and moving the pair
changes the order. Placing this pair together at the end moves F1 from
59.05% to 57.17% (paired −1.88 points, [−5.23, +0.94]). The deployed
reader uses the original order.

In the initial order pilot, 61 of 63 repeated front-position prompts and
63 of 64 repeated end-position prompts return the same normalized answer
as the initial run when their ordered passages are unchanged. This
illustrates small run-level decoding variation.


## Evidence citations before the answer

The 35B reader returns an array of passage numbers followed by the same
short answer field. It produces valid answers on all 360 calibration
questions and citations on 323. On the questions with citations, mean
precision is 62.60%, compared with 30.96% expected under uniform selection
of equally sized subsets. Mean recall of the available annotated
passages is 77.62%. The answer F1 moves from 44.84% to 41.61% (paired
−3.23 points, [−5.79, +0.65]). The answer-only prompt remains the primary
configuration.
