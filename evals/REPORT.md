# Evaluation report

This AI RAG system uses a subset of NHTSA's vehicle complaint and recall data of models from 2018 to 2023 to answer questions from users. When a user submits a question, vector search is used to find the relevant documents, the LLM then writes cited claims from the top 5 results, and a judge checks each claim against the documents cited by that claim. The accuracy of shown answers is about 90%, the system produced 0 unsafe answers (18/18 should-refuse questions refused), and the refusal rate is 0.42. Also, the main design choice I made for this system is to use vector-only search because it had the highest MRR of 0.590 vs 
0.441 for the best hybrid search.

Every number below comes from the files in `evals/results/`. To check them, run
`python -m evals.report`: its output must match the tables here exactly.

## Setup

- **Data:** 49,224 NHTSA documents (48,423 owner complaints, 801 recalls) for Ford, Honda,
  Toyota, Hyundai and Kia, model years 2018–2023. One document is one search unit.
- **Search:** Postgres full-text search, and pgvector cosine search over local embeddings
  (`bge-small-en-v1.5` or `all-MiniLM-L6-v2`), optionally merged with reciprocal rank fusion.
- **Answering:** `qwen3:8b` via Ollama writes cited claims from the top 5 documents; the
  same model, with a different prompt, judges each claim against the documents it cites.
- **Two gates:** the app refuses ("not enough evidence") when the best search similarity is
  below `min_similarity`, or when too few claims are supported (`min_supported_ratio`).
- **Questions:** 75, written and checked by hand: 45 answerable, 20 unanswerable, 10 tricky
  (typos, slang, near-misses). Split 25 dev (for all tuning) and 50 test (run once at the end).
- **Grading:** an answer is correct if it states the question's expected points and says
  nothing its cited documents don't support. Answering a question that should be refused is
  always wrong. One grader (the author).

## 1. Which search? (Experiments 1–3, dev)

17 dev questions with labeled relevant documents.

| Search | Embedding | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| keyword | - | 0.338 | 0.387 | 0.379 |
| vector | bge_plain | 0.240 | 0.279 | 0.206 |
| vector | bge_prefixed | 0.485 | 0.623 | 0.590 |
| vector | minilm_prefixed | 0.417 | 0.578 | 0.411 |
| hybrid | bge_plain | 0.328 | 0.397 | 0.325 |
| hybrid | bge_prefixed | 0.446 | 0.554 | 0.427 |
| hybrid | minilm_prefixed | 0.441 | 0.608 | 0.441 |

"Prefixed" embeds a line naming the vehicles and components before the text; "plain" embeds
the text alone. With 17 questions, one question moves these scores by about 6 points, so
only differences of roughly 5+ points (and consistent question by question) are claimed.

The table shows the results of using keyword, vector, and hybrid search on the 17 dev questions used to tune the system.
Three findings:
1. Vector bge_prefixed had MRR of 0.590 vs 
0.411 for vector minilm_prefixed, which has a difference of 0.179 (17.9 points) and clears the noise threshold of 5 points. On the other hand, recall@10 for bge is 0.623 vs 0.578 for MiniLM, which has a difference of 4.5 points and doesn't clear the 5 points.
2. vector bge_plain had an MRR of 0.206 while vector bge_prefixed had an MRR of 0.590, which is 0.384 higher. Vector bge_prefixed scored better on 10 questions and worse on 2, so it was consistently better. This means that vehicle prefixes help the search because it provides the vehicle name and components, adding more context for a search to match on.
3. vector bge_prefixed had MRR of 0.590 and hybrid bge_prefixed had MRR of 0.427. Hybrid lost because RRF rewards agreement. For example, Doc B is the correct document and ranks #1 in vector's list but doesn't appear in keyword's. Doc A is a wrong document that ranks around 10th in both. RRF scores Doc A higher because it appears in both lists (agreement). Hybrid ranks the wrong Doc A above the correct Doc B, which pushes the right answer down and lowers hybrid's MRR. Hybrid won one question, t06, which asks about a recall ID. It ranked the document #2 while vector didn't find it at all because embeddings can't match a recall ID. Embeddings store the meaning of words and the numbers in an ID don't have any. I still chose vector-only search because this one question doesn't outweigh losing on the rest and this can be fixed by sending ID questions to keyword search instead.

Conclusion: I set the system to only use vector search with bge_prefixed embeddings because it was the simplest option that won in MRR values.

## 2. When to refuse? (Experiment 4, dev)

The pipeline ran once on the dev questions with both gates open, saving every signal the
gates look at; each threshold pair below was then applied to the saved run ("record once,
gate later", so the grid needed no new model calls).

![Accuracy of shown answers against refusal rate](results/curve.svg)

Dev, `min_supported_ratio` 0.5:

| min_similarity | Refusal rate | Accuracy of shown answers | Decision accuracy | Unsafe answers |
|---|---|---|---|---|
| 0.65–0.80 | 0.400 | 0.800 (12/15) | 0.840 | 1 |
| 0.81–0.83 | 0.440 | 0.857 (12/14) | 0.880 | 0 |
| 0.84 | 0.520 | 0.833 (10/12) | 0.800 | 0 |
| 0.85–0.86 | 0.560 | 0.818 (9/11) | 0.760 | 0 |
| 0.87 | 0.600 | 0.800 (8/10) | 0.720 | 0 |
| 0.88 | 0.640 | 0.778 (7/9) | 0.680 | 0 |
| 0.89 | 0.680 | 0.750 (6/8) | 0.640 | 0 |
| 0.90 | 0.720 | 0.714 (5/7) | 0.600 | 0 |

`min_supported_ratio` had no effect on dev at 0, 0.5 or 1.0: every answer's claims were either
all supported or none supported.

I picked 0.82 for the min_similarity because accuracy decreased past 0.83. Accuracy decreases after 0.83 because raising the threshold refuses good answers and the 2 wrong answers have high similarity, so every threshold keeps them.

Also, anything 0.80 or lower causes u10, the oil-change question, to get answered when it should be refused. Question u10 is the reason why the range is fragile (0.81 - 0.83). A slightly different u10 could move this range or erase it, so I picked the middle at 0.82 because it leaves a margin on both ends. At 0.82 the system refuses 44% of questions, more than any lower setting.

However, I still decided to trade higher refusals for zero unsafe answers. 0.82 maintains the highest accuracy without answering an unsafe answer. Of the 11 refusals at 0.82, 10 would happen even with Gate 1 turned off, because the model wrote no claims or no supported claims. Gate 1 is the only reason for one refusal: u10.

I kept 0.5 as the min_supported_ratio (threshold for gate 2) because it means most of the claims must check out. The dev answers happened to be all supported (1.0) or none supported (0). At 0, an answer is shown if just one claim checks out, even when most of its claims are made up. At 1, one bad claim causes the whole answer to be refused, even when every other claim is good. 0.5 is the middle ground, but it hasn't been tested on a mixed answer. 

## 3. Final results (test, run once)

Thresholds: min_similarity 0.82, min_supported_ratio 0.5.

| | Dev (25, used for tuning) | Test (50, run once) |
|---|---|---|
| Accuracy of shown answers | 0.857 (12/14) | 0.897 (26/29) |
| Refusal rate | 0.440 | 0.420 |
| Decision accuracy | 0.880 | 0.940 |
| Unsafe answers (should refuse, answered) | 0 | 0 |
| Should-refuse questions refused | 8/8 | 18/18 |
| Answerable questions refused | 3 | 3 |

For a user, these numbers mean
1. The AI is good at refusing questions that don't have sufficient data to support the answer. 18/18 of the should-refuse questions were refused, so there were 0 unsafe answers.
2. The system is mostly accurate when it does provide an answer. 26/29 of the shown answers were correct.
3. The system has a 42% refusal rate, so the user gets "not enough evidence" for about 4 in 10 questions.
4. The median time per question is 8.2 seconds on my local laptop GPU.
5. The 3 wrong test answers (a17, a35, a42) all failed on completeness because they were missing the recall information the question asked for. This means the user will get true statements, but may not get the recall details they asked about. This is the same weakness as limit 1 in Section 5.

One caveat is that 1 answer out of 29 is about 3.4 points. Dev -> Test accuracy went 0.857 to 0.897 (4 point gap), so about one answer's worth. This is about the same, so no improvements.

Another caveat is that the accuracy is based on only 29 shown answers, which is relatively low. That means that accuracy could change with a higher volume of questions.

## 4. Can the judge be trusted?

50 claims sampled at random (fixed seed) from the test run, labeled by hand without seeing the
judge's verdict.

| Labels | Both supported | Both not | Only judge | Only you | Agreement | Kappa |
|---|---|---|---|---|---|---|
| Blind first pass | 42 | 0 | 0 | 8 | 0.840 | 0.000 |
| Final (8 disagreements checked, 42 rechecked) | 42 | 8 | 0 | 0 | 1.000 | 1.000 |

**Ragas** (a common open-source RAG evaluation library) was tried as an outside check on
2026-12-02 with the same local model, on 5 real dev answers and 3 planted mistakes. It agreed
with our judge on all 5 real answers and caught 2 of the 3 planted mistakes; it missed a
complaint stated as fact, which our judge rejects by a rule in code (complaints are
unverified, so a claim must say who reports it). Ragas took 7–22 s per answer against our
judge's 1–3.5 s. A full Ragas run on the test claims was planned but dropped: Windows Smart
App Control blocks compiled files Ragas depends on (pyarrow) on the machine used.

For the first pass, the kappa came out at 0 because I labeled all 50 claims as "supported". The check worked and showed that agreement was 84%. This looks good, but the kappa of 0 meant that the agreement number meant nothing, which told me that I graded too leniently.

The judge rejected 8 claims and was right to do so when checked against their documents. For example, one claim said "2.0L" where the document said "1.5L". Another claim said the car "brakes on its own" where the document said the brakes "failed". One caveat is that the final labels aren't fully blind since I rechecked the 42 after seeing the judge's decisions. On the 50 claims I tested, the judge didn't pass a claim that was wrong.

## 5. Limits

1. As it stands, the AI RAG system is mostly accurate and answers questions correctly, but most answers just restate the question. This makes those answers simply correct, not informative. When a question needs details, the thin answers turn into wrong ones: a13 and a40 on dev, and the 3 wrong test answers from Section 3. All of these missed the recall information the question asked for.
2. The current version can take in exact recall IDs, but it can't match them using embeddings because embeddings capture meaning and recall IDs don't have any. For example t06 was refused by a gate because vector search couldn't find the recall document. I need to have the system utilize keyword search when it receives exact IDs instead of vector search using embeddings.

   **Fixed after this evaluation.** A question that names a recall ID now looks that recall up directly, and the judge still checks the answer. Rerunning only the three affected questions: t02 and t06, both refused before, are now answered correctly, and t10 (a recall ID that doesn't exist) is still refused. The tables above are unchanged, because the fix was made after seeing the test results. Results: `results/recall-ids-test.jsonl` and `results/recall-ids-dev.jsonl`.
3. I used a small test set, which isn't as reliable as using a larger test set, as more data would help reveal the system's accuracy more closely. Furthermore, there was only one grader (me) and one question is only worth about 3.4 points on test accuracy (1 of 29) and about 6 points on the dev search scores (1 of 17).
4. I picked the threshold 0.82 for min_similarity using 25 questions. The range for the optimal threshold was only 0.03 wide and it depended on one question (u10). If I used a larger set of questions, the optimal threshold for min_similarity could change.

## Reproduce

From the `vehicle-safety-rag` folder, with the database loaded and embedded and Ollama running:

```
python -m evals.run_retrieval --variants bge_plain bge_prefixed minilm_prefixed
python -m evals.run_full dev-final
python -m evals.run_full test-final --split test
python -m evals.label dev-final answers
python -m evals.label test-final claims
python -m evals.label test-final answers
python -m evals.report
python -m evals.run_full recall-ids-test --split test --ids t02 t10
python -m evals.run_full recall-ids-dev --ids t06
```
