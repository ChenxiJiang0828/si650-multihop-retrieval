# Generative AI Usage and Relevant Prompts

Generative AI assisted with experimental planning, Python and shell implementation, the Voyager runs and checks, statistical summaries, figure and LaTeX drafting, and the interactive-search documentation. The numerical tables use metrics computed from saved Voyager runs.

## Report and experiment prompts

> 这是我们SI650准备做的project proposal，然后progress check是我队友搞的，你帮我基于他的report，继续工作，先完成一个我们最终report的draft吧，把所有设计的实验全部深化落实，都放在voyager上面跑

The assistant drafted the original report, ran the retrieval and reranking experiments, and summarized the results.

> 分析一下目前效果怎么样，思考如何进一步全方面提升整个报告的结果的质量

The assistant examined saved predictions, diagnosed the candidate-coverage bottlenecks, and proposed the group-disjoint follow-up.

> ok，继续工作，你可以参考"Final_Project_Report_and_Video_edited.pdf"这里最后报告的要求，继续推进任务

The assistant used the supplied rubric to revise the report and implemented the follow-up protocol, including the candidate ablation, missing-intermediate supervision, fixed-reader reference, and interactive CLI.

> 现在的结果可以符合提交的要求吗，现在质量怎么样？

The assistant compared the working draft and submission files with the local course rubric and identified the remaining team attribution and video work.

> 是不是结果还不咋样，你参考一些最新论文，能不能进一步提升？

The assistant reviewed recent retrieval and reranking papers, implemented Qwen3 retrieval, title linking, an evidence-conditioned dense adapter, and two list-supervised scoring heads. It ran and checked the fixed-budget experiments on Voyager, replayed frozen weights on the official development cohort, and revised the report and demo. The report cites work that motivated the methods and records the calibration choices separately from the strongest observed assessment result.

> 你自己不断跟进实验，看看能不能进一步提升

> 目前和论文里的sota方法差距多少，能不能进一步参考学习提升？

> 你自己不断跟进，提升我们的结果

> 继续推进，你自己调整不断提升，我需要至少和sota差不多

The assistant ran a grounded follow-up search and tested alternative readers. It checked published scopes in FACTA, G-reasoner, and DeFT-RAG, then ran both a development-only corpus replay and a train-plus-development replay on Voyager. It implemented the local 35B reader and the passage length and reranking ablations, computed paired source-group intervals, and updated the final report draft. The report gives the measured comparison and records the limited-thinking pilot that did not advance.

> 在这个基础上，进一步全方位提升

The assistant implemented and ran the second grounded retrieval search, compared two readers, passage arrangements, and evidence citations, and evaluated a selective reader fallback on the retained calibration questions. It resampled source groups for the paired comparisons and updated the final report with checked Voyager results.

> 你可以在现有的基础上，进一步做算法层面的提升，我希望进一步提升结果

The assistant fit evidence-chain and set-outcome scoring models, ran matched-pool retrieval and fixed-reader controls, and implemented two grounded follow-up queries with a guarded replacement policy. The report uses measurements and paired intervals computed from the saved Voyager replays.

## Earlier project history

The supplied SI650_Project_Chat_Full_QA (1).pdf contains the earlier proposal discussion. The excerpts above record the follow-up report requests. The current SI650 conversation contains the corresponding assistant responses and intermediate experiment updates.

## December 2 four-hop retrieval iteration

> 继续推进，你自己在 Voyager 上迭代算法，重点解决四跳题证据找不全的问题，看看能不能把四跳表现和整体 F1 都再往上提。

The assistant implemented relation tracing and verified entity citations, compared calibration variants, and ran the selected method on both development indexes on Voyager. It generated the four-hop evidence coverage figure and computed paired intervals from the saved results.

## Final report preparation

> 为啥这里还要reference自己的结果，这个不需要，最后就作为一个正式版提交就行了

The assistant removed the internal progress-check citation, updated the title page, compiled the final report, and checked the exported PDF and Overleaf source.
