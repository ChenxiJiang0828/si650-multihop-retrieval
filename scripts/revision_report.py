"""Populate the revised report from the two measured cohorts."""

import argparse
import json
from pathlib import Path

from report_tables import NAMES, ci, delta, pct, table


VARIANTS = {
    "hybrid2": "Two-round hybrid",
    "hybrid2-coverage": "Two-round hybrid + coverage",
    "paths": "Multi-path",
    "paths-coverage": "Multi-path + coverage",
}
SYSTEMS = ("BM25", "PoolRank", "Frozen", "A", "B", "C", "D")


def from_dir(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def metrics_row(names, rows, fields):
    return [[names[k], *(pct(rows[k]["all"].get(f)) for f in fields)] for k in rows]


def make(first, revision):
    old = from_dir(first, "results")
    new = from_dir(revision, "results")
    swap = from_dir(revision, "same_scorer")
    raw = from_dir(revision, "dev_coverage")
    reader = from_dir(revision, "reader_results")
    cues = from_dir(revision, "answer_cue_audit")
    timing = from_dir(revision, "revision_timing")
    split = from_dir(revision, "revision_split")
    cohorts = split["cohorts"]
    prior_split = from_dir(first, "manifest")
    assessment = set(split["holdout"])
    previous_fit = len(assessment.intersection(prior_split["train"]))
    previous_tune = len(assessment.intersection(prior_split["tune"]))
    pair_audit = from_dir(revision, "role_pair_audit")
    transition = from_dir(revision, "revision_candidate_audit")["transitions"]["all"]
    new_only = transition["revision_only_questions"]
    new_only_success = transition["revision_only_complete_revision_across_seeds"] / (3 * new_only)
    truncation = from_dir(revision, "token_audit")["dev"]
    cohort_n = sum(row["questions"] for row in cohorts["holdout"].values())
    four_n = cohorts["holdout"]["4"]["questions"]
    chosen = swap["trained_on"]
    old_proposals, new_proposals = swap["results"]["hybrid2"], swap["results"]["hybrid2-coverage"]
    coverage_effect = swap["contrasts"]["hybrid2-coverage vs hybrid2"]["all"]
    assembly_ci = coverage_effect["set_complete"]
    end_ci = coverage_effect["complete"]
    joint_effect = new["effects"]["D-B"]["all"]["complete"]
    middle_effect = new["effects"]["D-C"]["all"]["complete"]
    frozen_effect = new["effects"]["D-Frozen"]["all"]["complete"]
    max_four = swap["results"][chosen]["4"]["set_complete_count"]
    best_revision = max("ABCD", key=lambda cell: new["main"][cell]["all"]["complete"])

    summary = (
        f"On 2,417 official development questions, the original hybrid pool covers all supports for "
        f"{pct(old['ceilings']['all']['pool_complete'])}\\% of questions, and the joint mixed-negative "
        f"system covers {pct(old['main']['D']['all']['complete'])}\\% in its final five. "
        f"On a separate {cohort_n:,}-question source-disjoint assessment from official train, widening "
        f"the proposed sets' coverage at the same budget changes complete-set availability by "
        f"{delta(assembly_ci['delta'])} percentage points. Applying the same fitted scorer changes "
        f"final completeness by {delta(end_ci['delta'])} points. "
        f"The revised intermediate-removal training changes joint Complete@5 by "
        f"{delta(middle_effect['delta'])} points."
    )
    intro = (
        f"We first reproduce the earlier baseline and benchmark four matched rerankers. We then "
        f"lock a new source-disjoint assessment, test changes to retrieval and set coverage, and "
        f"evaluate an intermediate-removal training condition. The original best cell reaches "
        f"{pct(old['main']['D']['all']['complete'])}\\% Complete@5 compared with "
        f"{pct(old['main']['BM25']['all']['complete'])}\\% for BM25. The follow-up shows how a "
        f"candidate generator can expose more complete sets under the same budget, while also "
        f"quantifying how much of that opportunity the ranker uses."
    )
    data = [
        table(["Cohort", "2-hop", "3-hop", "4-hop", "Total", "4-hop groups"],
              [
                  ["Official train", "14,376", "4,387", "1,175", "19,938", 22],
                  ["Official development", "1,252", 760, 405, "2,417", 30],
                  *[[name, *(f"{cohorts[k][str(h)]['questions']:,}" for h in (2, 3, 4)),
                     f"{sum(v['questions'] for v in cohorts[k].values()):,}", cohorts[k]["4"]["groups"]]
                    for k, name in (("train", "Revision fitting"), ("tune", "Revision calibration"),
                                    ("holdout", "Revision assessment"))]
              ],
              "Data and source-component counts. The three revision cohorts are drawn from official train.",
              "tab:data"),
        "The progress-check replay uses the official dev set. The original training "
        "run reconstructed its 6,000 fitting and 2,029 calibration IDs at seed 650. "
        "The revision uses seed 1124 and places source components in separate fitting, calibration, "
        "and assessment groups. Group assignment uses question IDs, source IDs, and hop counts. "
        "The largest connected train component, with 504 four-hop questions, is assigned to fitting. "
        "The revision checkpoints are fit afresh on the revision cohort. The assessment "
        "was held out from revision fitting and selection. Its IDs include "
        f"{previous_fit:,} earlier fitting questions and {previous_tune:,} earlier calibration "
        "questions. The original fitted weights are outside the revision comparison. The "
        "full official dev corpus is indexable in both studies.",
    ]
    original = [
        table(["System", "Complete@5", "Recall@5", "Support F1"],
              metrics_row(NAMES, {k: old["main"][k] for k in SYSTEMS},
                          ("complete", "recall", "f1")),
              r"Original systems on the 2,417 official dev questions (\%).",
              "tab:original"),
        "The three-seed random corpus baseline rounds to 0.00\\% Complete@5. Randomly selecting "
        "within BM25's top 60 gives 0.15\\%. The BM25 pool ceiling is 23.71\\% and the two-round "
        "hybrid pool reaches 44.56\\%. Its final shared proposals reach 29.91\\%. The original "
        "D--B gain is +1.01 points (95\\% interval [+0.17, +1.87]) and D--C is +0.26 "
        "points (95\\% interval [-0.28, +0.80]). Only 3 of the 405 four-hop questions have "
        "a complete proposal. The read-only audit finds 354 questions with full pool evidence "
        "and incomplete proposals. For 247, at least one annotated paragraph appears in none of "
        "the 32 sets. In the other 107, the annotated paragraphs appear across sets.",
    ]
    locked = [
        f"Calibration selects {VARIANTS[chosen].lower()}. On assessment, the coverage generator "
        f"expands the median union of offered paragraphs from "
        f"{old_proposals['all']['median_offered_paragraphs']:.0f} to "
        f"{new_proposals['all']['median_offered_paragraphs']:.0f} on the same 60-passage pool. "
        f"Before the frozen top-five slot is added, its Set Complete@32 is "
        f"{pct(raw['hybrid2-coverage']['all']['set_complete'])}\\%, compared with "
        f"{pct(raw['hybrid2']['all']['set_complete'])}\\% for the original generator. "
        f"With the common slot, the change is {delta(assembly_ci['delta'])} points "
        f"(95\\% interval {ci(assembly_ci)}).",
        table(["Pool and proposal strategy", "Pool", "Set", "3-hop set", "4-hop set", "D Complete@5"],
              [[VARIANTS[k], pct(row["all"]["pool_complete"]), pct(row["all"]["set_complete"]),
                pct(row["3"]["set_complete"]), pct(row["4"]["set_complete"]), pct(row["all"]["complete"])]
               for k, row in swap["results"].items()],
              r"Fixed-budget assessment ablation (\%). The same three D checkpoints and frozen top-five slot "
              "rule apply to every row.",
              "tab:fixed-score"),
        f"The same-scorer Complete@5 difference for the coverage generator is {delta(end_ci['delta'])} "
        f"points (95\\% interval {ci(end_ci)}). On a 64-question single-query benchmark, the original "
        f"variant takes {timing['variants']['hybrid2']['p50']:.1f} ms median and "
        f"{timing['variants']['hybrid2']['p95']:.1f} ms at p95. The selected coverage variant takes "
        f"{timing['variants'][chosen]['p50']:.1f} and {timing['variants'][chosen]['p95']:.1f} ms "
        "on an RTX 2080 Ti, including retrieval, cross-encoding, and set scoring with warmed models.",
    ]
    ranking = [
        table(["System", "Complete@5", "Recall@5", "Conditional", "3-hop complete", "4-hop complete"],
              [[NAMES[k], *(pct(new["main"][k]["all"].get(f)) for f in ("complete", "recall", "conditional")),
                pct(new["main"][k]["3"]["complete"]), pct(new["main"][k]["4"]["complete"])]
               for k in SYSTEMS],
              r"Revised assessment on the locked proposal list (\%). Learned systems average three seeds.",
              "tab:ranking"),
        f"Cell {best_revision} has the highest observed mean learned Complete@5. "
        f"The D--B difference is {delta(joint_effect['delta'])} points (95\\% interval {ci(joint_effect)}). "
        f"For the missing-intermediate contrast D--C, the difference is {delta(middle_effect['delta'])} "
        f"points (95\\% interval {ci(middle_effect)}). D improves on the frozen scorer by "
        f"{delta(frozen_effect['delta'])} points (95\\% interval {ci(frozen_effect)}). "
        f"The revision mined {pair_audit['actual_positive_pairs']:,} fitting positive slots "
        f"from real proposals out of 24,000. Of {pair_audit['missing_pairs_in_mixture']:,} "
        f"assigned missing-link slots, {pair_audit['actual_missing_pairs_in_mixture']:,} are real "
        f"one-passage swaps in the proposal lists. The lexical cue remains in "
        f"{pair_audit['middle_cue_pairs_in_mixture']:,} of the assigned slots.",
    ]
    cue = cues["all"]
    transfer = new["transfer"]
    downstream = [
        f"On {cue['n']:,} assessment questions with an answer alias present before and after an "
        f"intermediate omission, C ranks the complete set higher on {pct(cue['C'])}\\% and "
        f"D on {pct(cue['D'])}\\%. The paired difference is {delta(cue['delta'])} points "
        f"(95\\% interval {ci(cue)}). This matches answer-string presence at the raw-passage level. "
        "Both models still receive the same token cap.",
        f"On {four_n} four-hop questions, the short-hop and size-matched all-hop fits reach "
        f"{pct(transfer['short']['complete'])}\\% and {pct(transfer['matched']['complete'])}\\% Complete@5. "
        f"Only {max_four} questions have a complete proposal. The upstream calibration uses four-hop "
        "data, so this comparison concerns reranker transfer.",
        table(["Reader evidence", "Answer EM", "Answer F1", "4-hop F1"],
              [[NAMES.get(k, "All gold supports + fillers"), pct(reader["systems"][k]["all"]["em"]),
                pct(reader["systems"][k]["all"]["f1"]), pct(reader["systems"][k]["4"]["f1"])]
               for k in ("BM25", "Frozen", "C", "D", "Gold")],
              r"Fixed FLAN-T5-base answer scores (\%). Evidence uses the seed-17 outputs. "
              "The gold reference retains the five-passage budget.",
              "tab:reader"),
        "The reader greedily decodes at most 16 new tokens and receives the same prompt and a "
        "148-token allowance for each passage. A stable passage order keeps input construction fixed. "
        "For the gold-evidence reference we use every annotated support and fill the remaining "
        "slots from the retrieved pool. EM and F1 take the best normalized match over answer aliases.",
    ]
    paths = swap["results"]["paths"]
    gold_f1 = reader["systems"]["Gold"]["all"]["f1"]
    actual_f1 = reader["systems"]["D"]["all"]["f1"]
    discussion = [
        f"The original error audit points to a design issue in proposal search. Increasing the "
        f"number of distinct offered paragraphs under the same list size gives a "
        f"{delta(assembly_ci['delta'])}-point change in feasibility. The revised generator gives "
        f"{new_only} questions a complete proposal and loses it for {transition['original_only_questions']} "
        f"others. On the newly feasible questions, D picks a complete set in "
        f"{pct(new_only_success)}\\% of question-seed pairs. The remaining choice errors explain "
        "why the aggregate improvement in final completeness is small.",
        f"Four-hop recall is still constrained upstream. The selected method has "
        f"{swap['results'][chosen]['4']['pool_complete_count']} complete pools and only {max_four} "
        f"complete proposal lists. A few query groups drive the feasible comparison. The "
        f"cross-encoder cap truncates {truncation['support_truncated']:,} of "
        f"{truncation['support_pairs']:,} assessment support encodings. The role-matched "
        "diagnostic isolates some effects of answer visibility, while the training mixture "
        "still includes many synthetic sets from questions with sparse proposals.",
        f"With the same five slots, FLAN-T5-base reaches {pct(gold_f1)}\\% Answer F1 from "
        f"complete annotated evidence and {pct(actual_f1)}\\% from D's retrieved evidence. "
        "The gold-reference gap highlights downstream room for better retrieval. The remaining "
        "errors with gold supports also expose the reader and its text budget as limits on answering.",
    ]
    attempts = [
        "In the original benchmark, the four-round hybrid variant reached 42.86\\% pool completeness, "
        "compared with 44.56\\% for two rounds. Additional lexical expansion can reinforce a prominent "
        "entity without bringing in the missing connection.",
        f"The revised multi-path retriever keeps more endpoints and weakens already-covered query words. "
        f"At the same budget its overall pool completeness is {pct(paths['all']['pool_complete'])}\\% and "
        f"its four-hop pool completeness is {pct(paths['4']['pool_complete'])}\\%, compared with "
        f"{pct(old_proposals['4']['pool_complete'])}\\% for the two-round pool. Under the common "
        f"scorer, multi-path retrieval reaches {pct(paths['all']['complete'])}\\% Complete@5 "
        "on assessment. The calibration criterion had already selected the two-round pool on "
        "the strength of its combined three-/four-hop pool coverage.",
    ]
    conclusion = (
        "A five-passage limit exposes failures in both retrieval and combination search. "
        f"We reproduce the benefit of hybrid expansion on the official dev cohort and measure "
        f"a {delta(assembly_ci['delta'])}-point change in complete-set availability under "
        f"the same 60-passage and 32-set limits on the new assessment. The matching final "
        f"Complete@5 difference is {delta(end_ci['delta'])} points. The largest remaining "
        "challenge is gathering enough intermediate links for longer questions."
    )
    return {
        "RunSummary": [summary], "IntroEvidence": [intro], "DataResults": data,
        "OriginalResults": original, "LockedResults": locked,
        "CoverageCaption": ["Pool availability, proposal availability, and final D selection for the "
                            "calibration-selected pipeline. Counts and percentages refer to the same assessment questions."],
        "RevisionRankResults": ranking, "DiagnosticAndReader": downstream,
        "DiscussionEvidence": discussion, "OtherTrials": attempts,
        "ConclusionEvidence": [conclusion],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("revision", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--team-tex", type=Path)
    args = parser.parse_args()
    macros = make(args.original, args.revision)
    if args.team_tex:
        macros["TeamEvidence"] = [args.team_tex.read_text(encoding="utf-8").strip()]
    else:
        macros["TeamEvidence"] = [
            "Tianyu Bai prepared the project progress check. Follow-up runs were conducted "
            "through Chenxi Jiang's Voyager workspace with generative-AI assistance. "
            "Individual attributions for research design, data preparation, implementation, "
            "and writing are pending team confirmation."
        ]
    chunks = ["\\newcommand{\\" + key + "}{%\n" + "\n\n".join(content) + "\n}" for key, content in macros.items()]
    args.output.write_text("% Generated from locked measured results.\n\n" + "\n\n".join(chunks) + "\n", encoding="utf-8")
