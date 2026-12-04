# Short Video Recording Notes

Target length is 3 minutes 20 seconds. Present the project in English with audible narration. Use the methodology chart and evidence-coverage figure from the revised report as screens. The course accepts MOV or MPEG-4 and applies a four-minute limit.

## 0:00 to 0:30 Problem

A multi-hop question needs several complementary passages. A search result can recover some relevant facts and still omit the link that connects them. We measure evidence coverage and answer accuracy within a reading budget of five passages.

## 0:30 to 0:55 Data

We use MuSiQue-Answerable. The full development benchmark has 2,417 questions. We evaluate both a development-only index of 21,099 deduplicated paragraphs and the project's original 101,958-paragraph index.

## 0:55 to 1:40 Methods

Show the report's methodology figure. The system retrieves 60 paragraphs using lexical and dense search, proposes 32 groups, and returns five passages. A follow-up query uses a grounded intermediate entity. We score paragraphs for their relevance to that query, and the local Qwen3.6-35B reader produces a short answer. We test how much of each paragraph to preserve.

## 1:40 to 3:20 Result and interpretation

Show the four-hop evidence coverage figure. Explain how the planner traces individual relations and verifies the cited entity in the source text. The reader sees five passages in both conditions. On the development-only corpus, four-hop completeness moves from 2.30% to 3.13%. Four-hop answer F1 moves from 29.30% to 30.60%, and overall F1 from 48.48% to 50.66%. On the wider index the final overall F1 is 45.83%. Many four-hop questions still lack a required passage.

Conclude with what the five-passage constraint reveals about the evidence and reader bottlenecks. Export a narrated recording after rehearsing to stay within four minutes.
