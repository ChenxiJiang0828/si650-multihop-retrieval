# Evidence-chain search and set-outcome ranking

This Voyager study starts from the two-search system. It uses 6,000
fitting questions and 1,818 source-group calibration questions drawn
from the training release. The official assessment reuses all 2,417
public development questions in two corpus settings. The prior
development-only answer F1 is 47.05%, and the prior F1 on the
101,958-passage index is 41.60%. The Qwen3.6-35B reader is held fixed.

## Where the current system loses evidence

| Hop count | Calibration questions | Pool includes every support | A proposal includes every support | Selected set includes every support |
| --- | ---: | ---: | ---: | ---: |
| 2 | 1,050 | 797 | 725 | 496 |
| 3 | 580 | 205 | 127 | 49 |
| 4 | 188 | 62 | 32 | 7 |

These are seed-17 counts in the two-search calibration replay. They give
separate targets for improving the 60-passage pool, the proposal menu,
and selection of the five returned passages.

## Backward chains and five-passage proposals

The chain scorer learns which pool passage contains the final annotated
hop, which other passages are useful, and how many hops the question
requires. It uses frozen context representations and Qwen question
vectors. Given the answer-passage hypothesis and other selected
paragraphs, the link scorer predicts useful remaining supports. The
supervision is drawn from the training annotations.

The beam keeps 32 paths at each of depths two to four. Path weights
combine the terminal and transition probabilities with a learned hop
prior. We combine different permutations of a path into a single
unordered chain. A five-passage proposal earns the probability mass of
chains entirely inside it, plus a small contribution for individual
supports. This generates up to 32 extra proposals, alongside the original
32, without replacing passages in the pool. [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96/).
[Semantic Gain Graphs](https://arxiv.org/abs/2610.15285).

On calibration, complete proposal availability rises from 48.62% to
53.54%, including 21.90% to 27.59% on three-hop questions. The raw
chain-utility scorer selects complete evidence on only 28.18%, compared
with 30.31% for the incumbent. Fusion with the older contextual and
Qwen scores improves recall, with a point loss in overall completeness
at every weight tested.

## Learning outcomes for near-miss sets

We train a separate set-outcome model on the original and beam-generated
proposals from 6,000 questions. Its targets are the presence of the
complete chain, the fraction of annotated supports, and the presence
of the answer passage. The model uses mean, minimum and maximum
of the transformed member-level representations, plus chain mass,
support and terminal scores and the original contextual set score.
We combine 40% standardized learned utility with 60% of the existing
score and require a 0.40 margin over the saved incumbent in the same
menu. This variant maximizes mean per-hop Complete@5 among settings
that meet the previous overall completeness and recall.

| Index | Complete@5 before | Complete@5 after | Recall@5 before | Recall@5 after |
| --- | ---: | ---: | ---: | ---: |
| Calibration | 30.31% | 30.80% | 62.68% | 63.80% |
| Development only | 34.08% | 34.49% | 65.41% | 65.94% |
| Train and development | 28.11% | 28.31% | 59.46% | 60.20% |

On the official question set, the recall gains are +0.52 points
([+0.11, +0.92]) and +0.74 ([+0.27, +1.17]), respectively. Complete@5
changes are +0.41 ([−0.27, +1.08]) and +0.21 ([−0.41, +0.83]).
The intervals resample source groups. Results average three seeds.
Four-hop Complete@5 moves from 1.32% to 1.23% on the development-only
index and from 0.49% to 0.58% on the wider corpus.

## Fixed-reader replay and answer passage errors

| Index | Prior F1 | Set-outcome ranker F1 | Paired change |
| --- | ---: | ---: | ---: |
| Calibration reader panel (360) | 47.65% | 47.07% | −0.58 [−2.56, +0.89] |
| Development only (2,417) | 47.05% | 46.87% | −0.18 [−0.93, +0.60] |
| Train and development (2,417) | 41.60% | 41.38% | −0.21 [−1.02, +0.57] |

We regenerate 533 and 643 inputs on the two official indices. For the
other questions, the passage IDs and presented text match and we reuse
the saved answer. The Qwen3.6-35B weights, short-answer format, and
384-FLAN-token clip are the same.

At seed 17 on development-only, 52 changed inputs gain the annotated
answer passage and 36 lose it. F1 on the latter group falls from 67.35%
to 30.94%. Among the 296 changed inputs missing that passage in both
conditions, F1 falls from 23.35% to 18.47%. These conditional results
describe the observed changes. A question about the distributor of
*UHF* illustrates the first failure. The new set omits the Mike Medavoy
paragraph and the reader replaces the earlier accepted answer with
another founder's name.

We also replay four conservative policies on the 360-question calibration
panel. They preserve the strongest Qwen passage, the strongest two, at
most one passage replacement, or one replacement with the strongest
passage preserved. The strongest gets 47.21% F1, leaving 47.65% as the
calibration reference. The output of the learned ranker is retained as
an input for locating remaining bridges.
## Searching for up to two missing relations

The Qwen3.6-35B planner uses the learned ranker's five passages and the
previous two searches. It proposes up to two queries about different
missing relations. Each query copies an anchor from the current
context. The verifier rejects repeated normalized query terms with
Jaccard similarity at least 0.80 and anchors absent from the presented
passages. Sparse and dense retrieval run for each accepted query on
the declared corpus. Up to eight new passages enter the 60-passage
pool. The protected sets include both the two-search incumbent and
the learned ranker's choice.

The search proposes both one- and two-passage substitutions. A set
gets credit for a positively scored target only if it includes the
matching anchor. A joint assignment gives two actions credit for
distinct targets. It has to beat both references by 0.28 on the
standardized score. The earlier two-search set is the default on
every question, including the ones with no new action. [BridgeRAG](https://arxiv.org/abs/2604.03384).

The planner accepts actions on 1,237 of 1,818 calibration questions,
of which 385 have two. The 1,622 accepted actions lift Complete Pool@60
from 58.53% to 61.22%. The raw 32-set complete-proposal count rises
from 884 to 922. At the same score weight of 1.0, the strongest single
action gives 32.84% Complete@5 and the joint score gives 32.88%. The
1.5-weight joint score is selected and yields 33.19%, versus 30.31%
before the new search (paired +2.88 points, [+1.78, +4.46]). Recall@5
goes from 62.68% to 64.39% (+1.71, [+0.85, +2.38]).

At seed 17, 321 sets change on calibration. Fifty-seven gain the full
annotated chain and nine lose it. Of the changed sets, 212 match only
the first new action, 93 only the second, and 12 both with distinct
targets. A predicted-hop gate using half the planning calls yields
31.67% Complete@5. The 75% budget yields 32.18%. The chosen policy
calls the planner on all questions to retain more of both measured
retrieval gains.

## First full official replay

The 2,417-question development-only replay expands Complete Pool@60
from 66.65% to 70.91%. It then reaches 67.10% Recall@5 and 36.56%
Complete@5, compared with 65.41% and 34.08%. The paired changes are
+1.68 points ([+1.26, +2.18]) for Recall@5 and +2.48 ([+1.78, +3.25])
for Complete@5. Three-hop completeness rises from 16.89% to 18.42%,
and four-hop completeness from 1.32% to 2.30%.

With the same reader and clip, answer F1 reaches **48.48%** and exact
match reaches **37.94%**. The F1 change from 47.05% is +1.43 points
([+0.76, +2.17]). The point estimate is 0.59 above the published
47.89% for G-reasoner under the corresponding full-development
scope. The models and inference budgets differ.
[G-reasoner Tables 11–12](https://proceedings.iclr.cc/paper_files/paper/2026/file/67e2da8af2476c7441c881fc253042a6-Paper-Conference.pdf).

We regenerate 399 of the inputs. Of these, 71 gain the complete
annotated chain and eight lose it. At least one support formerly
absent from the 60-passage pool enters the selected five on 41
questions. A four-hop example asks for the child of John Cabot.
The extra search adds the Sebastian Cabot passage and the reader
moves from John Cabot to Sebastian Cabot.

## Wider-corpus replay

The original 101,958-passage index gives 61.30% Recall@5 and 30.44%
Complete@5. The paired changes are +1.84 [+1.30, +2.36] and
+2.33 [+1.47, +3.26] points. Answer F1 moves from 41.60% to
**43.53%** (+1.93 [+1.02, +2.87] points), with 32.81%
exact match. Of the 2,417 questions, 566 have a changed
five-passage input. Planning runs on 2,333 inputs and
uses 84 saved responses from inputs with identical
question text, search history, and passages.

Four-hop Complete@5 is 2.30% on development-only and 1.40% on the
wide index. On the development-only replay, two-hop F1 increases
from 54.19% to 56.51%. The paired three- and four-hop F1 intervals
include zero. The answer benchmark is the public development split
used in the earlier project stages.
