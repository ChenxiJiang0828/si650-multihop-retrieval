# Recovering evidence for four-hop questions

This Voyager experiment starts from the November 26 two-query repair.
It fits no new model weights. It reuses the 1,818 source-group
calibration questions, the three fitted retrieval ranks, and
the Qwen3.6-35B-A3B Q4_K_M checkpoint. The planned official replay
uses the same 2,417 public development questions on the 21,099-passage
and 101,958-passage indices. Each system retains 60 paragraphs for
set ranking and presents five to the reader. The reader uses the same
short answer prompt and 384-FLAN-token limit per paragraph.

## Baseline diagnosis

On 188 calibration questions with four annotated supports, the
incumbent pool misses one passage on 64 questions, two on 45, and
three on 16. All four appear in the pool on 63 questions. A complete
group is present among the 32 raw proposals on 28. The incumbent
returns a complete set on an average of eight questions across three
seeds. The annotated final-hop paragraph is missing on 70 questions
in the pool and on 107 in the selected five at seed 17.

## Tracing required relations

The additional planner sees the original question, the earlier search
hypotheses, the incumbent five paragraphs, and up to four other
paragraphs drawn from the previous search branches and alternate
ranker. It proposes up to four standalone fact questions. A trace can
include a relation already supported by the current context. Its
purpose is to cover the requirements of the original question. The
parser verifies that each copied anchor occurs in its cited passage or
in the original question and removes near-duplicate relations within
the trace.

BM25 and the existing Qwen embedding index retrieve eight nominations
per relation. The verifier also evaluates the five incumbent passages
and the anchor passage. The pinned Qwen3 reranker assigns a positive
pair score when a paragraph answers the relation-specific question.
Each relation can introduce up to three positively scored new
paragraphs. The merged pool retains the incumbent selections of all
three seeds and the source paragraphs of verified relations.

We build proposals by extending a beam of partial five-paragraph
sets. A relation adds its source and target, unless its source is
the question itself. A target can be assigned to one relation.
The ranker combines verified relation coverage with the existing
contextual, question-level Qwen, and learned outcome scores. We
compare independent relation credit, distinct-target joint credit,
a stronger joint reward, and a conservative setting that protects
the incumbent's strongest question-level paragraph.

The complexity route uses question embeddings and the earlier
supervised hop predictor. At inference the question identifier
serves only to join records. The label data enter the evaluation
of the saved selections. The calibration replay selects
a score and route using both evidence coverage and answers before
opening the official scores. The public development questions were
used in earlier project stages. The official results are paired
replays on a reused development benchmark.

The requirement trace is motivated by keeping unresolved facts
explicit during retrieval. The evidence-set beam retains several
partial solutions within the reading budget.
[ExecutionRAG](https://arxiv.org/abs/2610.21184).
[Hi-Q](https://arxiv.org/abs/2608.30468v2).
[Beam Retrieval](https://aclanthology.org/2024.naacl-long.96/).


## Title-link pilot

On calibration we compare forward title links with a search that
includes reverse links and a second traversal. Both configurations
can introduce at most eight passages. With forward links, four-hop
complete pool coverage rises from 33.51% to 34.57% and overall pool
coverage moves from 61.22% to 61.17%. With two-way expansion, these
metrics are 35.11% and 62.10%. The four-hop gain is three questions
out of 188. This comparison measures the 60-passage pool. The main
replay evaluates grounded relation search and joint set ranking.


## Citation correction and calibration

Strict validation accepts 2,319 relations and rejects 1,715 for
ungrounded citations. An audit finds that 1,613 of the rejected
entities occur literally in the question or planner passages.
Rebinding to the verified occurrence raises the retained count
to 3,922 after duplicate filtering. In the rebound run 1,605
accepted relations carry a corrected citation. The 102 entities
absent from visible text remain excluded. We reuse the same planner
generations and 26,097 identical relation scores out of 44,041.

The table holds the all-question policy and 1.65 joint score
constant. The retrieval numbers are three-seed means. The
reader runs at seed 17 with the same 384-token passage clip.

| Setting | Four-hop Recall@5 | Four-hop Complete@5 | Four-hop F1 | Overall F1 |
| --- | ---: | ---: | ---: | ---: |
| Two-query repair | 47.87% | 4.26% | 39.77% | 48.50% |
| Trace with strict citation | 53.72% | 7.09% | 39.59% | 49.24% |
| Trace with literal rebinding | 55.41% | 7.80% | 41.77% | 51.72% |

Literal rebinding also improves the four-hop raw-proposal ceiling
from 14.89% to 17.55%. This is distinct from the 7.80% achieved by
the ranker in its final selection. At the same weight of 1.15,
independent and distinct relation credit reach 51.56% and 51.54%
overall, respectively, and 40.71% four-hop answer F1. At weight
1.65 the joint scorer reaches 51.72% and 41.77%.

The selected setting calls the planner on every question. It has
a calibration F1 change of +3.23 points overall ([+1.79, +5.41])
and +2.00 on four hops ([+0.78, +6.90]). Only five source groups
contribute to the four-hop calibration interval. We lock the
citation policy, joint scorer, and routing before dev replay.


## Evidence lost before final selection

We count missing paragraph occurrences per question in the four-hop
development-only replay. The earlier 60-passage pools omit 495
annotated supports. Of those, relation search nominates 73, the
positive verifier admits 27, and the final five contain 14. All
27 positively scored supports enter a pool. On the improved
60-passage pool, 110 four-hop questions have all annotated supports.
The augmented proposal menu has one complete set on an average of
43 questions. The final five retain an average of about 13.
These stages show both the difficulty of nominating a missing
support and the losses from selecting a complete set.

A calibration pilot admits top-three nominations scoring between
a negative threshold and zero. It keeps 60 passages, protects the
current selected sets, and permits up to four additional paragraphs.
The thresholds −1, −2, and −4 add one, two, and three complete
four-hop pools out of 188, respectively. At −4, 6 out of 88
added paragraphs are annotated four-hop supports. This pilot measures
pool coverage. The official replay uses the locked positive verifier.


## Full official replay

The locked configuration uses literal rebinding, a 1.65 joint weight,
and one additional planning call per question. The full benchmark
contains 2,417 questions, including 405 four-hop questions. Retrieval
results average three seeds. The fixed reader uses the seed-17 sets.
All paired intervals resample source groups.

| Corpus | Four-hop Recall@5 | Four-hop Complete@5 | Four-hop answer F1 | All answer F1 |
| --- | ---: | ---: | ---: | ---: |
| Development only | 43.19% → 46.17% | 2.30% → 3.13% | 29.30% → 30.60% | 48.48% → 50.66% |
| Train and development | 37.00% → 40.43% | 1.40% → 2.55% | 21.99% → 22.70% | 43.53% → 45.83% |

| Corpus | Four-hop F1 change | Overall F1 change | Four-hop Complete@5 change |
| --- | ---: | ---: | ---: |
| Development only | +1.30 [-0.90, +3.41] | +2.19 [+1.46, +2.94] | +0.82 [+0.00, +1.99] |
| Train and development | +0.71 [-0.28, +1.94] | +2.31 [+1.53, +3.09] | +1.15 [+0.00, +3.06] |

Changes are in percentage points with paired 95% intervals.

**Development only.** The four-hop complete pool changes from 23.70% to 27.16%. At seed 17, 107 four-hop inputs change. Complete evidence is gained on 3 questions and lost on 1. In 14 cases a new selected support was absent from the earlier pool. The reader regenerates 353 of the full set of 2,417 inputs.

**Train and development.** The four-hop complete pool changes from 12.10% to 13.83%. At seed 17, 132 four-hop inputs change. Complete evidence is gained on 5 questions and lost on 0. In 18 cases a new selected support was absent from the earlier pool. The reader regenerates 470 of the full set of 2,417 inputs.

### Four-hop example

An Indy car race was held in the capital of the state where the performer of Mingus Plays Piano was born. Who won the race?

The earlier answer was “Logan Gomez”. The new answer is “Mario Andretti”, with 4 of the four annotated supports compared with 3 earlier.
