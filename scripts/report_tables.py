"""Generate the report's LaTeX from verified Voyager experiment summaries."""
import argparse
import json
from pathlib import Path
from statistics import mean
import unicodedata


CELLS = ("A", "B", "C", "D")
NAMES = {
    "bm25": "BM25", "dense": "Dense, one round", "hybrid": "Hybrid, one round",
    "sparse2": "Sparse, two rounds", "sparse4": "Sparse, four rounds",
    "hybrid2": "Hybrid, two rounds", "hybrid4": "Hybrid, four rounds",
    "BM25": "BM25", "PoolRank": "Selected pool rank", "Frozen": "Frozen passage scoring",
    "A": "A Independent, regular", "B": "B Independent, mixed",
    "C": "C Joint, regular", "D": "D Joint, mixed",
}
TEX = str.maketrans({"%": r"\%", "_": r"\_", "&": r"\&", "#": r"\#", "$": r"\$",
                     "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}",
                     "’": "'", "“": '"', "”": '"', "–": "--", "—": "---"})


def pct(value):
    return "--" if value is None else f"{100*value:.2f}"


def delta(value):
    return f"{100*value:+.2f}"


def ci(effect):
    return "[" + ", ".join(delta(v) for v in effect["ci95"]) + "]"


def table(headers, rows, caption, label):
    return "\n".join([
        r"\begin{table}[H]", r"\centering\small", r"\caption{" + caption + "}",
        r"\label{" + label + "}", r"\begin{tabular}{l" + "r"*(len(headers)-1) + "}", r"\toprule",
        " & ".join(headers) + r"\\", r"\midrule",
        *(" & ".join(map(str, row)) + r"\\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def report(folder):
    def load(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

    results, freeze = load("results"), load("frozen")
    pairs, token, encoding = load("pair_audit"), load("token_audit"), load("feature_profile")
    main, effects, profiles = (results[key] for key in ("main", "effects", "profiles"))
    ceilings = results["ceilings"]
    selected = freeze["variant"]
    c = ceilings["all"]
    method, rounds = NAMES[selected].partition(", ")[::2]
    description = f"{rounds.split()[0]}-round {method.lower()} retrieval" if rounds else "BM25"
    best = max(CELLS, key=lambda cell: main[cell]["all"]["complete"])
    architecture = effects["D-B"]["all"]["complete"]
    mixture = effects["D-C"]["all"]["complete"]
    frozen_effect = effects["D-Frozen"]["all"]["complete"]
    interaction = effects["interaction"]["all"]["complete"]
    abstract = (
        f"Voyager reproduces BM25 at {pct(main['BM25']['all']['complete'])}\\% Complete@5. "
        f"The selected pipeline provides complete pools for {pct(c['pool_complete'])}\\% of questions "
        f"and complete candidate sets for {pct(c['set_complete'])}\\%. Cell {best} reaches "
        f"{pct(main[best]['all']['complete'])}\\% Complete@5 across three seeds. In the mixed-negative "
        f"condition, the joint effect is {delta(architecture['delta'])} percentage points. The "
        f"mixed-negative effect within joint scoring is {delta(mixture['delta'])} points."
    )
    retrieval = [
        f"The tuning rule selects {description}. This variant proposes a complete set for "
        f"{freeze['complete_candidate_questions']:,} of {freeze['selection']['questions']:,} "
        f"eligible 2- and 3-hop tune questions. Table~\\ref{{tab:retrieval}} reports the full tune and "
        f"dev cohorts. On dev, the common list's frozen passage-scoring slot changes set coverage "
        f"from {pct(results['dev_retrieval'][selected]['all']['set_complete'])}\\% to "
        f"{pct(c['set_complete'])}\\%.",
        table(["Retriever", "Tune pool", "Tune set 16", "Tune set 32", "Dev pool", "Dev set 32"],
              [[NAMES[k], *(pct(v["all"][m]) for m in ("pool_complete", "set16_complete", "set_complete")),
                *(pct(results["dev_retrieval"][k]["all"][m]) for m in ("pool_complete", "set_complete"))]
               for k, v in freeze["pilot"].items()],
              r"Pilot and held-out candidate coverage (\%), before reserving the frozen passage-scoring slot.",
              "tab:retrieval"),
        f"The shared list contains at least one complete set for {c['set_complete_count']:,} questions. "
        f"The pool contains all supports for {c['pool_complete_count']:,}, leaving "
        f"{c['set_failure']:,} questions that the set generator could potentially recover.",
        table(["Hop", "Questions", r"Pool (\%)", r"Set (\%)", "Pool misses", "Set misses"],
              [[f"{h}-hop" if h != "all" else "All", row["questions"], pct(row["pool_complete"]),
                pct(row["set_complete"]), row["pool_failure"], row["set_failure"]]
               for h, row in ceilings.items()],
              "Final candidate ceilings and disjoint failure counts.", "tab:ceilings"),
    ]
    ranking = [
        table(["System", "Complete", "Recall", "Support F1", "Conditional", "Seed SD"],
              [[NAMES[k], *(pct(main[k]["all"].get(m)) for m in
                ("complete", "recall", "f1", "conditional", "complete_seed_sd"))]
               for k in ("BM25", "PoolRank", "Frozen", *CELLS)],
              r"Full-dev evidence results (\%). Conditional selection uses the shared set ceiling. Seed SD is in percentage points.",
              "tab:main"),
        f"Joint scoring changes Complete@5 by {delta(effects['C-A']['all']['complete']['delta'])} points "
        f"with regular negatives and {delta(architecture['delta'])} points with mixed negatives. "
        f"The interval for joint scoring with mixed negatives is {ci(architecture)} points. The "
        f"mixture changes the joint score by {delta(mixture['delta'])} points "
        f"(95\\% interval {ci(mixture)}). The interval for the factorial interaction "
        f"is {ci(interaction)} points. "
        f"D changes Complete@5 by {delta(frozen_effect['delta'])} points relative to frozen "
        f"passage scoring (95\\% interval {ci(frozen_effect)}).",
        table(["Contrast", "Complete", r"95\% interval", "Recall", r"95\% interval"],
              [[title, *[value for m in ("complete", "recall") for value in
                         (delta(effects[k]["all"][m]["delta"]), ci(effects[k]["all"][m]))]]
               for k, title in [("C-A", "C minus A"), ("B-A", "B minus A"), ("D-C", "D minus C"),
                                ("D-B", "D minus B"), ("interaction", "Interaction"),
                                ("D-Frozen", "D minus frozen"), ("D-BM25", "D minus BM25")]],
              "Paired source-component bootstrap differences in percentage points.", "tab:contrasts"),
        table(["System", "2-hop", "3-hop", "4-hop"],
              [[NAMES[k], *(" / ".join(pct(main[k][str(h)][m]) for m in ("complete", "recall")) for h in (2, 3, 4))]
               for k in ("BM25", "Frozen", *CELLS)],
              r"Complete@5 and Support Recall@5 by hop (\%).", "tab:hop"),
        f"Allowing A and B to choose any five passages in the same pool gives "
        f"{pct(main['A_Unconstrained']['all']['complete'])}\\% and "
        f"{pct(main['B_Unconstrained']['all']['complete'])}\\% Complete@5. "
        f"The frozen cross-encoder cached {sum(p['couples'] for p in encoding):,} query-passage pairs. "
        f"The token cap truncated {token['dev']['support_truncated']:,} of "
        f"{token['dev']['support_pairs']:,} encoded dev support pairs. Both ranking heads have "
        f"{profiles['A'][0]['param_count']:,} parameters. Regular replacements have a median absolute "
        f"log-length ratio of {pairs['train']['regular']['median_abs_log_length_ratio']:.3f}, "
        f"and one-support replacements have {pairs['train']['missing']['median_abs_log_length_ratio']:.3f}. "
        f"Local annotated non-supports supply {pct(pairs['train']['regular']['known_local_nonsupport_fraction'])}\\% "
        f"and {pct(pairs['train']['missing']['known_local_nonsupport_fraction'])}\\% of replacements, respectively.",
        table(["Cell", "Run wall s", "Peak train MiB", "Head ms/query"],
              [[k, f"{mean(p['wall_seconds'] for p in profiles[k]):.1f}",
                f"{max(p['peak_train_mib'] for p in profiles[k]):.0f}",
                f"{mean(p['dev_scoring_ms_per_query'] for p in profiles[k]):.3f}"] for k in CELLS],
              "Voyager RTX 2080 Ti cost. Head timing uses cached features and batched full-dev scoring.", "tab:cost"),
    ]
    if (folder / "end_to_end_timing.json").exists():
        timing = load("end_to_end_timing")
        ranking.append(
            f"On {timing['n']} sampled dev questions with warmed indexes and checkpoints, median "
            f"end-to-end latency is {timing['A_end_to_end']['p50']:.1f} ms for A and "
            f"{timing['D_end_to_end']['p50']:.1f} ms for D. Their 95th percentiles are "
            f"{timing['A_end_to_end']['p95']:.1f} and {timing['D_end_to_end']['p95']:.1f} ms. "
            f"Each question scores {timing['sets']['p50']:.0f} sets. The pair encoder sees a median of "
            f"{timing['encoded_tokens']['p50']:,.0f} input tokens across 60 question-passage pairs."
        )
    d, t = results["diagnostic"], results["transfer"]
    d_middle = results["diagnostic_effects"]["all"]["middle_accuracy"]
    d_terminal = results["diagnostic_effects"]["all"]["terminal_accuracy"]
    t_effect = t["short_minus_matched"]["complete"]
    diagnostics = [
        f"For controlled one-passage omissions, D changes paired preference accuracy over C by "
        f"{delta(d_middle['delta'])} points for intermediate supports (95\\% interval {ci(d_middle)}) "
        f"and {delta(d_terminal['delta'])} points for terminal supports (95\\% interval {ci(d_terminal)}). "
        "These pairs share four passages and begin from an annotated complete set, so the preference "
        "task isolates sensitivity to the substitution.",
        table(["Cell", "Middle", "Terminal", "4-hop middle", "4-hop terminal"],
              [[k, *(pct(d[k][h][m]) for h in ("all", "4") for m in ("middle_accuracy", "terminal_accuracy"))]
               for k in CELLS],
              r"Preference for the complete set over each matched omission (\%). Ties count as half.", "tab:diagnostic"),
        f"The 2- and 3-hop-only model differs from the size-matched all-hop model by "
        f"{delta(t_effect['delta'])} points on four-hop Complete@5 (95\\% interval {ci(t_effect)}). "
        f"Both face a four-hop set ceiling of {pct(ceilings['4']['set_complete'])}\\%, "
        f"or {ceilings['4']['set_complete_count']} questions. The low absolute success rate "
        "limits the resolution of this comparison.",
        table(["D fitting cohort", "Questions", "Complete", "Recall", "Conditional"],
              [[title, profiles[k][0]["fit_questions"], *(pct(t[k][m]) for m in ("complete", "recall", "conditional"))]
               for k, title in (("short", "2- and 3-hop only"), ("matched", "Size-matched all hops"))],
              r"Three-seed hop transfer on the 405 official four-hop questions (\%).", "tab:transfer"),
    ]
    reader = ["Voyager reader results are pending."]
    if (folder / "reader_results.json").exists():
        r = load("reader_results")
        systems = r["systems"]
        reader_effect = r["paired_effects"]["D-C"]["f1"]
        reader = [
            f"The frozen reader processes {r['unique_reader_inputs']:,} distinct question-set inputs in hash order, "
            f"using a 148-token cap per passage and greedy decoding with up to 16 new tokens. "
            f"D changes Answer F1 by {delta(systems['D']['all']['f1']-systems['C']['all']['f1'])} points "
            f"relative to C (95\\% interval {ci(reader_effect)}). The comparison uses a single retrieval seed.",
            table(["Evidence system", "EM", "Answer F1", "4-hop EM", "4-hop F1"],
                  [[NAMES[k], *(pct(row[h][m]) for h in ("all", "4") for m in ("em", "f1"))]
                   for k, row in systems.items()],
                  r"Fixed-reader answer scores (\%), using retrieval seed 17 on all official dev questions.", "tab:reader"),
        ]
    cases = []
    for kind, title in (("d_gain", "D recovers a support"), ("d_loss", "A recovers a support"),
                        ("set_miss", "Set generation leaves a gap")):
        row = results["cases"].get(kind)
        if row is None:
            continue
        question = unicodedata.normalize("NFKC", row["question"]).translate(TEX)
        paragraph = (f"\\textbf{{{title}.}} For the {row['hop']}-hop question "
                     f"\\lq\\lq {question}\\rq\\rq\\ the shared list contains {row['number_of_complete_sets']} complete sets.")
        for cell in ("A", "D"):
            selected_ids = {doc["id"] for doc in row[cell]}
            missing = [doc["title"] for doc in row["annotated"] if doc["id"] not in selected_ids]
            if missing:
                paragraph += f" Seed-17 {cell} omits evidence from {', '.join(missing).translate(TEX)}."
        cases.append(paragraph)

    conclusion = (
        f"The five-passage experiment identifies {c['pool_failure']:,} dev questions missing at least one support "
        f"from the pool and {c['set_failure']:,} more with coverage in the pool but no complete proposed set. "
        f"Within the fixed candidates, the mixed-negative joint model changes Complete@5 by "
        f"{delta(architecture['delta'])} points relative to its independent counterpart and "
        f"{delta(mixture['delta'])} points relative to regular joint training, with the latter interval spanning zero. "
        f"The controlled ablation and "
        f"reader outcomes give separate estimates of annotated support coverage and answer accuracy."
    )
    return {"ResultAbstract": [abstract], "RetrievalResults": retrieval, "RankingResults": ranking,
            "DiagnosticResults": diagnostics, "ReaderResults": reader, "CaseResults": cases,
            "ConclusionResults": [conclusion]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    macros = report(args.artifacts)
    chunks = ["\\renewcommand{\\" + name + "}{%\n" + "\n\n".join(parts) + "\n}" for name, parts in macros.items()]
    args.output.write_text("% Generated from the Voyager results.\n\n" + "\n\n".join(chunks) + "\n", encoding="utf-8")
