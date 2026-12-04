# Grounded evidence repair on MuSiQue

The run in ~/si650_evidence_sets_20261124_adaptive uses the existing
101,958-passage corpus. The 6,000 fitting queries and 1,818 calibration
queries retain their source-group separation. The internal assessment has
2,451 official-training questions held out of fitting. The second replay uses
all 2,417 public official development questions. Both evaluation cohorts were
used earlier in the project.

## Retrieval

The initial seed-17 answer context supplies five passages to pinned
Qwen3-4B-Instruct-2507. The planner can copy an intermediate entity and ask
one standalone question for the missing relationship. The entity must occur
both in a supplied passage and in the proposed question. The system fuses
BM25 and Qwen dense ranks for valid plans and adds up to eight previously
unseen pool passages. It protects the three initial seed winners as options
and introduces single replacements that retain the anchor. Each pass
uses 60 passages and considers 32 proposals. The reader receives five
passages from the selected pass.

On calibration, 1,223 queries pass the grounding checks. Pool Complete@60
rises from 50.77% to 57.59% and pre-slot Set Complete@32 from 41.86% to
47.58%. The locked 60:40 context-to-Qwen score reaches 28.88% Complete@5
after repair. An additive bonus of 0.20 divided by the square root of the
rank of the strongest sub-question match, conditional on retaining the
anchor, reaches 29.30%. Calibration selects that score by the mean across
2-, 3-, and 4-hop Complete@5 with an overall completeness guard. The
published approach that inspired the sub-question search generates
standalone links successively. [DeFT-RAG](https://arxiv.org/abs/2610.37826).

| Cohort on the wide corpus | Prior Complete@5 | Repair Complete@5 | Change and paired 95% interval, pp | Recall@5 before and after |
| --- | ---: | ---: | ---: | ---: |
| Calibration, 1,818 | 26.31% | 29.30% | +2.99 [1.45, 6.81] | 60.23% → 62.18% |
| Internal assessment, 2,451 | 27.54% | 32.78% | +5.24 [2.73, 8.74] | 59.64% → 62.74% |
| Official development, 2,417 | 23.13% | 26.82% | +3.70 [2.74, 4.84] | 56.57% → 58.85% |

The official replay gains 6.10 points on two-hop Complete@5 and 1.80
on three-hop. On four-hop questions, full pool coverage rises from 8.40% to
9.38% and final Complete@5 moves from 0.58% to 0.41%. At seed 17 the official
replay gains 88 complete two-hop chains and loses seven, and gains 18 complete
three-hop chains and loses six. The saved cases include a three-hop success
where the Frederick Jackson Turner search recovers a Great Plains paragraph.
In one failure, the model broadens the query from the relevant monetary
authority to the United States government and drops a needed dollar passage.

The official run uses one planning call per question and a targeted
search for 1,542 of them. Each scoring pass respects its own caps.
The initial starts come from three frozen heads. Repaired proposal lists
contain an average of 10.07 new set signatures per official question.
The additional inference makes this a quality comparison with extra compute.

## Reader fitting and paired replay

Rank-16 adapters modify the query and value projections of FLAN-T5-base.
Each fitting context contains annotated supports and high-ranked distractors
in five slots. Training uses a global batch of 16, a fixed seed of 650,
and 375 optimizer updates per epoch. The first mixed-precision attempt
produced non-finite training loss and was stopped. The recorded fit uses
FP32 and two RTX 2080 Ti GPUs. Inference uses the same input passages,
format, and short-answer generation cap for the adapted and original FLAN
readers. [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9).

The original, epoch-one, and epoch-two F1 scores on the full calibration
set are 25.76%, 27.44%, and 26.98%. We freeze epoch one. The official
wide-corpus fixed-evidence change is +1.63 points (95% interval
[-1.22, +4.19]). The corresponding development-only change is
26.56% to 29.11%, +2.55 points ([-0.27, +5.03]).
The latter leaves an 8.19-point gap to FACTA on the comparable question
and corpus scope. [FACTA Table 2](https://aclanthology.org/2026.findings-aacl.90.pdf).

| Wide-corpus replay | Prior pipeline F1 | Repair only | Adaptation only | Both | Joint change and paired 95% interval, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internal assessment | 28.92% | 30.40% | 29.50% | 30.63% | +1.72 [-0.76, +4.60] |
| Official development | 22.79% | 24.72% | 24.42% | 26.91% | +4.12 [+0.80, +6.94] |

Official exact match increases from 15.23% to 18.82%. The combined evaluation
reuses the prior answer when the selected evidence is identical, and calls
both readers for the 1,139 changed official prompts and 1,149 changed
assessment prompts. Retrieval outcomes average three seeds. The reader
replays use seed 17. Paired intervals resample shared source groups.

## Capacity screen

The 4B model was also tried as a reader, using a short rationale and final
answer marker with a 96-token cap. On the 360-question calibration sample,
F1 rises from 28.71% for the adapted FLAN reader to 32.11%, a change of
+3.40 points (paired interval [-4.60, +11.52]). This uses identical evidence
and a larger model and generation budget.

The full 1,818-query calibration gives 31.98% F1 for Qwen and 27.44%
for the adapted FLAN reader. The +4.54-point paired interval is
[-0.53, +11.33]. Exact match rises from 19.36% to 26.62%. The capacity
lock selects Qwen for a replay using exactly the joint study's repaired
official passage sets. There, the 4B model reaches 26.31% F1 compared with
26.91% for adapted FLAN. The difference is -0.60 points ([-3.09, +1.96]).
The 4B model emits a final-answer marker on 2,210 of 2,417 questions.
Its four-hop F1 is 9.63%, compared with 18.26% for adapted FLAN.

## Text-match fallback

After reviewing the 4B replay, we compare two output rules on the same
calibration split. The first uses a 4B answer if it has the expected
final-answer marker. The second also requires the normalized answer to
occur as a consecutive span in one of the five clipped passages. The
adapted reader supplies the answer when a check fails. We choose the
highest calibration F1. The marker and text-match rules reach 33.04% and
33.93%, respectively, compared with 31.98% for the 4B reader and 27.44%
for adapted FLAN. The selection precedes the official fallback replay.

The selected text-match rule uses the 4B answer on 1,144 official
questions and reaches 30.32% F1 and 21.97% exact match. Relative to
adapted FLAN with the same evidence, the F1 gain is +3.41 points
([+1.74, +5.14]). Relative to the earlier wide-corpus pipeline, the F1
gain is +7.53 points ([+4.28, +10.30]) and the exact-match gain is
+6.74 points ([+3.39, +9.67]). Its four-hop F1 is 16.14%, with a
same-evidence change of -2.12 points ([-5.90, +0.76]) relative to
adapted FLAN. The rule checks token overlap at the phrase level and
uses both generations on each question. This follow-up uses the
previously reviewed public development cohort.

The workspace summaries and selected adapter are archived in
artifacts/adaptive/. The Voyager run retains the per-question predictions,
plans, fit receipts, and logs for replays.
