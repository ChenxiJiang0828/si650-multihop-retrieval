# Robust Evidence-Set Reranking for Multi-Hop Retrieval

Tianyu Bai and Chenxi Jiang

SI 650 / EECS 549, Fall 2026

We test whether evidence-set reranking can return all supporting passages for multi-hop questions within a five-passage budget on MuSiQue-Answerable.

## Submission files

- [Final project report](output/pdf/SI650_Final_Project_Report.pdf)
- [Code and interactive demo ZIP](output/SI650_Four_Hop_Code_and_Demo.zip)
- [Presentation deck](output/SI650_Project_Presentation.pptx)
- [Video narration transcript](output/SI650_Video_Transcript.txt)
- [Generative AI usage and prompts](output/SI650_AI_Usage_and_Prompts.md)

## Interactive search

Extract the course code ZIP and run the commands below from the folder containing this README, `si650/`, `scripts/`, and `demo/`. The package includes the trained retrieval adapter and rerankers used by the interactive demo.

### 1. Install the runtime

Use Linux, Python 3.11 or 3.12, and an NVIDIA CUDA GPU. This setup uses the same package versions as the Voyager demo. Choose a [PyTorch CUDA build](https://pytorch.org/get-started/previous-versions/#v280) supported by your driver if you use a different GPU environment.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 transformers==4.57.1
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
~~~

### 2. Download MuSiQue and build the indexes

Download the official MuSiQue v1.0 ZIP from the [dataset authors](https://github.com/StonyBrookNLP/musique#data) and save it as `data/musique_v1.0.zip`. The preparation script checks the release hash. The first run downloads the pinned MiniLM and Qwen encoders, builds the shared paragraph collection, and writes both indexes under `.runtime/`.

~~~bash
mkdir -p data
export HF_HOME="$PWD/.runtime/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
bash scripts/literature_demo_prepare.sh data/musique_v1.0.zip
~~~

### 3. Enter questions

From the same shell, start the system.

~~~bash
python3 -m si650.literature_search \
  .runtime/work .runtime/cache .runtime/literature demo/literature demo
~~~

At the `question>` prompt, enter a question such as `In which borough was Callum McManaman born?`. The system prints the title, passage ID, candidate-pool rank, and text of each of the five returned passages. Press Enter on an empty line to quit. A saved example is included at `artifacts/literature/demo.json`.

To run one query and exit, add `--query` to the same command.

~~~bash
python3 -m si650.literature_search \
  .runtime/work .runtime/cache .runtime/literature demo/literature demo \
  --query "In which borough was Callum McManaman born?"
~~~

To start again in a new shell, activate `.venv`, set `HF_HOME` and `HF_HUB_CACHE`, and run step 3. Reuse the indexes under `.runtime/`. The interactive system uses the calibration-selected listwise reranker. The final four-hop relation-tracing and answer-generation runs are batch experiments with separate [Voyager replay instructions](https://github.com/ChenxiJiang0828/si650-multihop-retrieval#four-hop-evidence-recovery).

### Voyager quick start

~~~bash
cd "$HOME/si650_evidence_sets_20261124_literature"
v1="$HOME/si650_evidence_sets_20261123"
v2="$HOME/si650_evidence_sets_20261124"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export HF_HOME="$v1/.runtime/hf"
CUDA_VISIBLE_DEVICES=0 python3 -m si650.literature_search \
  "$v2/.runtime/work" "$v1/.runtime/cache" "/tmp/$USER/si650_literature" artifacts "$v2/artifacts"
~~~

The literature query interface uses the same passage and proposal budgets as the report. The measured results and example outputs are in artifacts/literature in the course bundle.

## Latest Results

The relation-tracing replay uses 2,417 development questions, including 405 four-hop questions. Both systems use the same Qwen3.6-35B-A3B reader and five-passage limit.

| MuSiQue index | Overall answer F1 | Four-hop answer F1 | Four-hop Complete@5 |
| --- | ---: | ---: | ---: |
| Development only | 48.48% → 50.66% | 29.30% → 30.60% | 2.30% → 3.13% |
| Train and development | 43.53% → 45.83% | 21.99% → 22.70% | 1.40% → 2.55% |


The repository also includes [earlier reports](output/pdf), [experiment receipts](artifacts), [Voyager run archives](artifacts/voyager/README.md) and [four-hop per-question results](artifacts/four_hop/replay/), and [generative AI usage and relevant prompts](output/SI650_AI_Usage_and_Prompts.md).

MuSiQue was introduced by Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. The upstream data release is available under CC BY 4.0. This project uses its annotations to evaluate retrieval and generate derived experiment results. [Paper](https://aclanthology.org/2022.tacl-1.31/) · [Data release and license](https://github.com/StonyBrookNLP/musique#data)

The [four-hop experiment notes](report/four_hop_retrieval.md) describe the replay and error analysis. The [Overleaf source](output/SI650_Final_Project_Report_Overleaf.zip) contains the final report sources.

## Experiments and report

The original checkpoint directory on Voyager is ~/si650_evidence_sets_20261123. The follow-up directory is ~/si650_evidence_sets_20261124. The follow-up reuses the release and dense passage embeddings from the original run, freezes a group-disjoint split, and fits the revision checkpoint afresh.

Run the following from the revision project directory after the original run has built its corpus and dense index. Set SI650_V1_ROOT for a different original directory and SI650_RUNTIME for a separate package path.

~~~bash
bash scripts/revision_prepare.sh 0
bash scripts/revision_retrieval.sh
bash scripts/revision_rank.sh all 0,1,2,3

source_root="${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}"
export HF_HOME="$source_root/.runtime/hf"
SI650_GOLD_READER=1 bash scripts/reader_voyager.sh 4,5,6,7
~~~

The retrieval step compares two budgeted pools and two proposal generators, choosing the pool by 3/4-hop calibration coverage and the generator by mean per-hop calibration coverage. The rank step performs four matched three-seed fits, six transfer fits, and fixed-scorer comparisons across every proposal variant. The fixed-reader step adds the all-gold support reference. Saved files include revision_split.json, frozen.json, same_scorer.json, answer_cue_audit.json, reader_results.json, and main_metrics.csv.

The current Overleaf entry point is report/revision/main.tex. Its tables and vector plots come from the saved summaries. In the workspace, the original results are in artifacts/, the revised results are in artifacts/revision/, and the literature follow-up is in artifacts/literature/. The report records the cohort and candidate budgets for each comparison.

~~~bash
python3 scripts/revision_report.py artifacts artifacts/revision report/revision/measured.tex
python3 scripts/revision_figures.py report/revision/figures --metrics artifacts/revision/same_scorer.json
cd report/revision
tectonic main.tex
~~~

The plotting script uses ReportLab. The November 23 baseline commands and protocol are preserved below.


## Literature follow-up

The fixed-budget follow-up keeps the revision's source-disjoint fitting, calibration, and assessment groups. It compares the published draft system with Qwen3-Embedding-0.6B, an indexed title-link expansion inspired by IndexRAG, and a compact evidence-conditioned dense adapter motivated by GRITHopper. It also fits a listwise head on actual proposed sets and a context-aware variant with document support supervision. Every system offers 60 passages, scores at most 32 five-passage sets, and returns five passages.

The retrieval variant is selected by mean complete-set coverage across hop categories on calibration. A second lock chooses the pipeline by calibration Complete@5 and then Support Recall@5. The first assessment reuses the revision cohort. The official development replay applies the same weights to 2,417 separate questions previously used in the original benchmark.

On Voyager the follow-up is in ~/si650_evidence_sets_20261124_literature. The previous revision provides its corpus, fitted baseline checkpoints, and compatible MiniLM feature cache. The Qwen snapshot, embedding shards, and temporary arrays use /tmp/$USER/si650_literature. The script can regenerate them after a cache cleanup. The persistent project directory retains configs, checkpoints, predictions, and evaluation summaries.

~~~bash
bash scripts/literature_index.sh 0,1,2,3
bash scripts/literature_retrieval.sh 0
bash scripts/literature_rank.sh all 0,1,2,3
bash scripts/literature_reader.sh 4,5,6,7
bash scripts/literature_confirmation.sh 0,1,2,3
~~~

Section 5 of the report gives the ablations and paired intervals. The saved summaries are tune_results.json, dev_results.json, official/dev_results.json, reader/reader_results.json, and latency.json in artifacts/literature. Primary sources are [IndexRAG](https://aclanthology.org/2026.findings-aacl.175/), [GRITHopper](https://aclanthology.org/2026.eacl-long.5/), [Qwen3 Embedding](https://arxiv.org/abs/2506.05176), and the [ResRank preprint](https://arxiv.org/abs/2604.22180).

## Iterative follow-up

The run in ~/si650_evidence_sets_20261124_iterative compares longer retrieval paths, multiple learned query directions, and proposal generation guided by contextual passage scores. It tests matched retraining under the original listwise objective and a hop-weighted exact-match objective. The 60-passage pool, 32 proposals, and five returned passages apply throughout.

The decision record is report/iterative_decisions.md. The Voyager directory retains trained weights, per-question predictions, and logs. The workspace summaries and lock receipts are in artifacts/iterative/. From the iterative project root on Voyager, scripts/iterative_runs contains the original calibration launchers. Run the sets, history, refit, and multi launchers, then run scripts/iterative_assess.sh calibrate followed by scripts/iterative_assess.sh assess. The refit launcher needs the earlier literature features and the multi launcher uses the history run's routes. The reader launcher uses the locked assessment's predictions.

The additional Qwen scorer uses scripts/iterative_qwen.sh fetch, calibrate, and assess. The assess command takes a GPU list and an optional cohort name of assessment, official, or reserve. The reader and added scoring latency are measured by scripts/iterative_qwen_reader.sh after the assessment. The confidence-gate launcher in scripts/iterative_runs reads the same cached scores and freezes its margin threshold on calibration.

## Comparison with published MuSiQue systems

The benchmark report is report/sota_comparison.md. It records scoped FACTA and G-reasoner comparisons, a verified DeFT-RAG subset comparison, and the effect of changing the retrieval corpus with the model weights fixed.

The Voyager run is ~/si650_evidence_sets_20261124_sota and its summaries are archived in artifacts/sota/. From that Voyager directory, run scripts/sota_benchmark.sh with full or sampled and a comma-separated list of CUDA devices. The sampled run uses musique.json and musique_corpus.json from the pinned HippoRAG release listed in the benchmark report, placed in artifacts/benchmark_inputs/. The full run reads the official archive from the original project. Both reuse the earlier Qwen and MiniLM revisions and compatible pair scores.

Run scripts/sota_article.sh calibrate for the article access comparison. Its assess stage uses the calibration lock. Run scripts/sota_reader.sh all after the full benchmark to reproduce the original FLAN and direct Qwen comparisons on the two corpora. The qwen stage reuses any completed FLAN outputs. Then run scripts/sota_reader_format.sh calibrate and assess. The reader scripts fetch the pinned weights in the same job as inference and accept SI650_QWEN_READER_HOME for a different model cache.

After the sampled benchmark, save the pinned LogicRAG dataset URL cited in the report as a raw GitHub URL in artifacts/benchmark_inputs/logicrag_source.txt. Download that URL to artifacts/benchmark_inputs/logicrag_musique.json, then run scripts/sota_reader_format.sh sampled. It verifies the LogicRAG and HippoRAG questions and passage sets before scoring either reader. After reader format calibration, use scripts/sota_reader_format.sh order-calibrate to compare original and relevance-first FLAN inputs. The order-wide and order-dev stages replay the calibration selection on the two official corpora. Each stage accepts a comma-separated GPU list. For sampled, supply separate lists for FLAN and Qwen.


## Grounded follow-up search and reader adaptation

The Voyager directory is ~/si650_evidence_sets_20261124_adaptive. It reuses the
wide corpus and the frozen scoring checkpoints. The repair pass copies an
intermediate entity from the first evidence set, searches a sub-question, and
scores an updated pool. An additional pass has its own 60-passage and 32-proposal
limits. The final reader sees five passages.

~~~bash
bash scripts/adaptive_studies.sh reader-fit 6,7
bash scripts/adaptive_studies.sh reader-calibrate 4,5,6,7
bash scripts/adaptive_studies.sh reader-assess 4,5,6,7 all
bash scripts/adaptive_studies.sh retrieval-plan 0,1,2,3 calibration
bash scripts/adaptive_studies.sh retrieval-score 0,1,2,3 calibration

for cohort in assessment official; do
  bash scripts/adaptive_studies.sh retrieval-plan 0,1,2,3 "$cohort"
  bash scripts/adaptive_studies.sh retrieval-score 0,1,2,3 "$cohort"
  bash scripts/adaptive_studies.sh joint-reader 0,1,2,3 "$cohort"
done

bash scripts/adaptive_capacity.sh sample 0,1,2,3
bash scripts/adaptive_capacity.sh calibration 0,1,2,3
bash scripts/adaptive_capacity.sh official 0,1,2,3
~~~

The capacity screen uses the published Qwen3-4B-Instruct-2507 checkpoint and
the same evidence as the adapted FLAN reader. The official stage reads the
full-calibration selection. The text-match fallback uses the stored predictions
from both readers, so its comparison can run on CPU. From the Voyager run root
after the capacity and joint-reader replays, run the following.

~~~bash
source scripts/sota_common.sh
cap="$out/reader_capacity"
adapted=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
  "$out/reader_adaptation/reader_lock.json")
python3 -m si650.reader_fallback "$revision/.runtime/work" "$cap/calibration" \
  "$out/reader_adaptation/calibration/$adapted" "$cap/calibration/fallback_results.json" "$cap/fallback_lock.json"
python3 -m si650.reader_fallback "$literature/official/work" "$cap/official" \
  "$cap/official/reference" "$cap/official/fallback_results.json" "$cap/fallback_lock.json" --split dev
~~~

The decision record is report/adaptive_decisions.md. The Voyager directory
retains the fitted adapters, plans, logs, predictions, and configuration
locks. The paired summaries are archived in artifacts/adaptive/.

## Matched-corpus and larger-reader comparison

The run in ~/si650_evidence_sets_20261124_frontier reuses the previous
SOTA and adaptive artifacts. The two corpus settings and configuration
decisions are recorded in report/frontier_comparison.md. A replay from
the saved Voyager directory can use the following commands.

~~~bash
bash scripts/frontier_prepare.sh
bash scripts/frontier_retrieval.sh 0,1,2,3
bash scripts/frontier_run.sh sample
bash scripts/frontier_run.sh calibrate
bash scripts/frontier_run.sh length
bash scripts/frontier_relation.sh calibration
bash scripts/frontier_relation.sh matched
bash scripts/frontier_relation.sh wide
bash scripts/frontier_run.sh matched
bash scripts/frontier_run.sh wide
bash scripts/frontier_replay.sh matched
bash scripts/frontier_replay.sh wide
bash scripts/frontier_thinking.sh
bash scripts/frontier_ablation.sh
~~~

The matched reader panel has its own adapted FLAN control under
artifacts/reader/matched/adapted. The direct sub-question score is
calibrated by scripts/frontier_relation.sh calibration, followed by
the matched and wide stages. scripts/frontier_replay.sh consumes the
frozen reader choice and recomputes only changed prompts against each
saved scope. The model weights and runtime cache live on Voyager shared
memory. The artifacts directory retains the model revisions and checksums.
The final report uses report/revision/main.tex as its Overleaf entry point.
The selected outcomes and paired comparisons are archived in artifacts/frontier/.

## Second-search and reader controls

The follow-up uses the same Voyager run and records its results in
report/further_validation.md. The second search starts from the frozen
relation reranker and its saved per-query results. The planner snapshot
from the preceding adaptive run is fetched into
/dev/shm/$USER/si650_frontier/planner/hub using si650.paper_reader fetch.
The 35B and 27B readers use the pinned GGUF receipts and the same CUDA
backend. Their generation files remain on Voyager.

~~~bash
bash scripts/upgrade_retrieval.sh calibration plan 0,1,2,3
bash scripts/upgrade_retrieval.sh calibration rank 0,1,2,3
for cohort in matched wide; do
    bash scripts/upgrade_retrieval.sh "$cohort" plan 0,1,2,3
    bash scripts/upgrade_retrieval.sh "$cohort" rank 0,1,2,3
    bash scripts/upgrade_second_reader.sh "$cohort"
done
bash scripts/upgrade_reader_order.sh
bash scripts/upgrade_link_order.sh
bash scripts/upgrade_evidence_backoff.sh calibration
bash scripts/upgrade_citation_reader.sh
~~~

The replanning budget comparison uses si650.second_budget with the first
and second search artifacts. The 27B model uses the pinned
ggml-org/Qwen3.8-27B-GGUF Q4_K_M file listed in the follow-up receipts.

## Learned evidence chains and parallel bridge search

The November 26 work is in the Voyager directory
~/si650_evidence_sets_20261126_algorithm. It reuses the earlier corpus,
packed training data, scorer, and checkpoint receipts. The run keeps
temporary model and feature data in /dev/shm/$USER/si650_algorithm.
The study design and results are recorded in report/algorithmic_retrieval.md.
The updated report builds from report/revision/main.tex and is available in
output/pdf/SI650_Final_Report_Algorithm_Revision.pdf.

Run the following in the new Voyager directory.

~~~bash
bash scripts/algorithm_cache.sh
bash scripts/algorithm_calibrate.sh
bash scripts/chain_prep.sh matched 0,1,2,3
bash scripts/chain_prep.sh wide 0,1,2,3
bash scripts/outcome_official.sh
bash scripts/chain_reader.sh control
bash scripts/chain_reader.sh calibration
bash scripts/chain_reader.sh matched
bash scripts/chain_reader.sh wide
bash scripts/multibridge_plan.sh calibration
bash scripts/multibridge_rank.sh calibration
bash scripts/multibridge_official.sh
~~~

The fixed-pool reader runs and the added-search runs use the previous
two-search answers as paired references. The learned cascade uses
three seeds. The study summaries and compact trained parameters are
archived under artifacts/algorithmic_retrieval/.

## Four-hop evidence recovery

The December 2 runs use the independent Voyager directory
~/si650_evidence_sets_20261202_fourhop. The previous November 26
artifacts supply the three retrieval checkpoints, accepted search
actions and comparison predictions. The follow-up keeps the pinned
35B reader and prepares up to four grounded relation queries from
the previous retrieval state. The recorded protocol is in
report/four_hop_retrieval.md.

Use these commands in the December 2 Voyager directory. Set the GPU
lists to the devices available for the replay. The two-GPU pairs
serve the quantized reader. Put the pinned runtime in the same
scratch directory used by later scripts.

~~~bash
mkdir -p logs
SI650_ALGORITHM_CACHE="/dev/shm/$USER/si650_fourhop" bash scripts/algorithm_cache.sh
export SI650_TRACE_RETRIEVER_GPU=0
SI650_FOURHOP_CITATIONS=strict bash scripts/fourhop_trace.sh calibration 0,1:2,3:4,5:6,7
bash scripts/fourhop_rank.sh calibration 0,1,2,3,4,5,6,7
bash scripts/fourhop_answer.sh calibration 0,1:2,3:4,5:6,7
bash scripts/fourhop_rebind.sh 0,1,2,3,4,5,6,7 0,1:2,3:4,5:6,7
bash scripts/fourhop_official.sh 0,1:2,3:4,5:6,7
~~~



## Original Benchmark

This project tests whether cross-passage attention and one-support replacements improve five-passage evidence coverage on MuSiQue-Answerable v1.0. The main evaluation uses all 2,417 official dev questions and a corpus of 101,958 pooled train and dev paragraphs.

## Results and source

- The original benchmark report uses report/main.tex. The tables in report/results.tex come from the measured Voyager summaries.
- Voyager project directory is ~/si650_evidence_sets_20261123. Its artifacts directory contains corpus and data receipts, the frozen candidate settings and lists, pair audits, checkpoints, per-question outputs, and fit logs.
- The workspace artifacts directory holds copies of the decision and evaluation summaries. main_metrics.csv contains the main results overall and by hop. results.json also contains source-component bootstrap intervals, transfer, diagnostics, run profiles, and selected failure cases.

## Experiment design

The November 8 progress check establishes BM25 and the random baselines. The original split manifest was not available with the supplied materials. We generated a seed-650 split with 6,000 hop-stratified fitting questions and 2,029 whole-component tuning questions drawn from official train. The public release was verified at the paragraph, query, support, and source-component levels. The official dev queries are scored after freezing the upstream variant and fit protocol.

The candidate pilot compares seven upstream variants and set widths of 16 and 32. The chosen variant and all pilot measurements are in frozen.json. All controlled systems score the same 32 sets of five passages, with the independently scored frozen MiniLM top five included. Independent scoring and joint scoring are each trained with regular and mixed negatives at seeds 17, 29, and 43. A second size-matched comparison evaluates training on only 2- and 3-hop questions versus mixed hops on held-out 4-hop queries. The controlled diagnostic omits the last decomposition support or an intermediate support. Reader inference uses seed 17, a fixed prompt, and the same frozen FLAN-T5-base weights.

## Reproduce on Voyager

Run these commands from the project directory. The existing runtime uses Python 3.12, PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.1, and NumPy 1.26.4. Override SI650_RUNTIME to point to a package directory on a different setup. The checkpoint revisions are in si650/encode.py.

Place the official release archive at data/musique_v1.0.zip from the [authors' download page](https://github.com/StonyBrookNLP/musique#data). The archive SHA-256 verified in this run is 98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd. The code reads only the Answerable train and dev files from the release.

~~~bash
bash scripts/prepare_voyager.sh 0,1
bash scripts/experiment_voyager.sh all 0,1,2,3
bash scripts/reader_voyager.sh 4,5,6,7

export PYTHONPATH="${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}"
export HF_HOME="$PWD/.runtime/hf" HF_HUB_CACHE="$PWD/.runtime/hf/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m si650.aggregate .runtime/work artifacts
python3 -m si650.aggregate .runtime/work artifacts --token-audit
CUDA_VISIBLE_DEVICES=0 python3 -m si650.timing .runtime/work .runtime/cache artifacts
python3 scripts/report_tables.py artifacts report/results.tex
~~~

The GPU arguments are comma-separated CUDA device indices. The scripts default to the persistent .runtime directory after a shared-memory cleanup interrupted an earlier preparation attempt. The first command rebuilds the corpus and ranks and fetches the pinned models. The second command extracts the frozen pair features, checks one small independent and joint fit, and runs the 18 full fits. The reader command evaluates seven evidence systems on the complete dev cohort. Run tectonic main.tex from report/revision/ to build the final report.
