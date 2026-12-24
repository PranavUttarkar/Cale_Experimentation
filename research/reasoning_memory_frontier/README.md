# Core + Memory · experiment tracker

**Start here on resume.** Work in the Cale fork on `codex/reasoning-memory-frontier`, inside `research/reasoning_memory_frontier`. Read this file and [the scientific protocol](PROTOCOL.md). Run `python check.py` before changing anything. Use the next unfinished row in dependency order. Update this table, the evidence links and the next action after each run. Push only to remote `fork`. The remote `origin` belongs to ParkingSoman.

## Objective

Find the cheapest combination of a physically smaller reader and searchable memory that can answer questions across records and switch its answer correctly when a record changes. Compare against the best native small reader with the same memory, standard pruning with the same memory and a quantized larger reader. Release a model only after showing a measured advantage on an independent niche. The [original proposal](PROTOCOL.md) describes the experiments, alternatives, literature and reporting requirements.

## Run order

Windows are estimates of active work after dependencies clear. The evidence gates decide when to advance. No external jobs are scheduled by this document.

| ID | Window | State | Task and exit criterion |
|---|---|---|---|
| P0 | Day 1 | DONE | Slice and reload Qwen2.5-0.5B. [48 prompts](pilot.json) verify two physical cuts. |
| S0 | Day 1 | DONE | [MuSiQue reranking](rerank.json) on SGF's archived candidates. Keep current graph classifier. |
| J0 | Day 1 | DONE | [Live SGF](combined.json) and [two-code control](conflict.json) on 192 documents. Same evidence across all readers. |
| S1 | Days 1–2 | DONE | Verified 120 development IDs × 2 methods. Ordered content SHA256 `2bd3e18d445d37b068df8e6f2a735be1197ccc051b5d89acfe55e35ca1711e09`. |
| P1 | Days 2–3 | PASS 3B | Version 2 Qwen2.5-3B scored 93/100 edit pairs, 193/200 stable and 194/200 missing answers using worked examples. |
| S2 | Days 2–4 | READY | Compare sequential acquisition and linked binary addresses against linked, BM25 and direct asymmetric fusion at fixed reads and final tokens. |
| P2 | Days 3–5 | REPLAY DONE | All saved cuts completed on matched IDs in 1470 seconds. Energy-1152 retained the task; higher cuts and the causal rankings did not. |
| J1 | Days 5–7 | PILOT DONE | Compared physically sliced energy-1152 against parent on 120 previously inspected SGF development questions, using identical linked and graph excerpts. |
| J2 | Week 2 | WAIT J1 | Replicate on 7–8B and independently test SQL. Freeze baselines, precision, runtime and held-out cohort. |
| F1 | Week 3+ | WAIT J2 | Run sealed evaluation once, report paired uncertainty, release recipes, example failures and measured frontier. |
| M1 | Optional | HOLD | 30B MoE or recovery training after dense evidence and a separate compute budget. |

## Decisions from the first runs

### Aggressive sweep handoff

**Matched-ID and SGF results.** The source masks were mounted as a Kaggle Notebook Output in the private [matched-ID replay](https://www.kaggle.com/code/pranavuttarkar/matched-id-pruning-replay?scriptVersionId=387657995). On 100 paired edits, the 3B parent got 86 and energy-1152 got 94. The parent/energy stable scores were 184/192 of 200, and missing scores were 183/191 of 200. At the same cut random got 72 pairs, protected-only got 15, and causal025 got 7. Energy-2816 got 12 pairs and energy-4352 got 2. The full replay completed in 1470.3 seconds. These are exploratory results on generated records, with no uncertainty estimate yet. The energy cut was then physically sliced to 2,831,134,720 parameters, reloaded, and compared with the masked checkpoint on three prompts. Maximum FP16 logit difference was 0.082. The [SGF evaluation](https://www.kaggle.com/code/pranavuttarkar/sgf-energy-cut-evaluation?scriptVersionId=387661142) used the same frozen 120-question development bundle and greedy 24-token answer cap for both readers.

| Retriever | Parent EM | Energy EM | Energy F1 | Parent F1 | Paired EM wins/losses | Paired difference, 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|
| Linked | 13/120 | 11/120 | 0.1616 | 0.1698 | 3/5 | −1.67 pp, [−6.67, +2.50] |
| Graph | 15/120 | 12/120 | 0.2056 | 0.2099 | 3/6 | −2.50 pp, [−7.50, +2.50] |

The [paired audit](https://www.kaggle.com/code/pranavuttarkar/sgf-paired-reader-audit?scriptVersionId=387662671) checks question and method alignment and bundle hash. Bootstrap intervals resample questions, conditional on this model, pruning seed, corpus and development cohort. The low answer rates and interval widths do not establish noninferiority or a frontier. The output files contain per-question answers and scores. The private evaluation notebook consumes the source masks as a notebook output and downloads the frozen public-data development archive `sgf-reader-input.zip` from this branch. The archive contains excerpts and scoring references from the 800–919 development cohort and exposes no sealed 1120+ rows. Reader generation and scoring are separate subprocesses. Do not train or tune on these reader scores. Next, investigate the large candidate-retrieval and reader accuracy gaps, compare a native model of the same physical size and matched quantized parent, and replicate the cut with independent calibration seeds before a sealed test.

Version 2 completed successfully after 3934.7 seconds. At the 1152-channel cut, parent/energy/protected/causal025/causal1 scored 93/97/21/6/0 edit pairs out of 100. At the 2816-channel cut, energy/protected/causal025/causal1 scored 22/1/0/0. These are same-cut results on the initial ID-confounded development set. Energy retained 197/200 stable and 198/200 missing answers at the first cut. The causal method has not shown an advantage. At higher cuts all methods collapsed on paired edits. Source artifact `study-Qwen2.5-3B-Instruct-541-format.json` is 14.87 MB in Kaggle version 2. Use the saved masks for the matched-ID replay before promoting a cut. Commit `82764591` fixes replay to run masks even if the matched-ID parent fails its competency gate.

[Kaggle version 2](https://www.kaggle.com/code/pranavuttarkar/memory-conditioned-pruning-sweep/log?scriptVersionId=387546513) passed the reader gate on 3B and started causal calibration. Layer 0 completed 86 tile tests. No pruning accuracy was available at this checkpoint. The 1.5B parent selected plain continuation and scored 14/100 edit pairs, 87/200 stable and 22/200 missing answers. On its format-selection cohort, worked examples got 24/24 edit pairs and 0/48 missing answers. For 3B, worked examples produced 22/24 edit pairs on format selection, then 93/100 on the fresh cohort. Stable and missing accuracies were 193/200 and 194/200. The three other 3B formats got 0/48 edit answers and 48/48 missing answers on format selection. This pattern identifies strong format sensitivity and abstention bias under the tested prompts. The stronger 7B fallback is unnecessary for this run.

Use `python study_summary.py REPORT.json` to inspect the 3B curves when the Kaggle output appears. Compare causal025 and causal1 against energy and protected-only at equal cuts. Version 2 used four-digit missing IDs and three-digit present IDs. This can cue abstention independently of lookup. Run `python causal.py --format-check --matched-ids --replay REPORT.json` on the 3B output before promoting a cut. This replays the same prompt and masks on fresh worlds with present and absent IDs from the same four-digit distribution. It does not repeat calibration. Then materialize candidates near the measured cliff and compare them on the frozen SGF development bundle.

[Kaggle version 1](https://www.kaggle.com/code/pranavuttarkar/memory-conditioned-pruning-sweep?scriptVersionId=387533901) completed in 139 seconds. Qwen2.5-1.5B-Instruct got 32/100 edit pairs, 121/200 stable answers and 1/200 missing answers correct. Qwen2.5-3B-Instruct got 0/100, 1/200 and 200/200 respectively. Both runs stopped at parent screening. The second response pattern was almost constant X. Preserve these as failed competency checks.

Kaggle version 2 was submitted to T4 x2 with `--format-check` at commit `eaf81b06`. It selects among legacy chat, plain answer continuation, chat with an answer prefix, and the same prefix with worked examples. It chooses by worst paired accuracy across edit, stable and missing cases on 24 separate worlds, breaking ties by edit accuracy then the sum of rates. It freezes that format for pruning and evaluates on 100 fresh worlds (seed 91278). The gates are 70% edit pairs and 80% each on stable and missing answers. All predictions use unrestricted next-token argmax, with surrounding whitespace removed. This is a development format check, with no MuSiQue inputs. Run `python study_summary.py REPORT.json` to audit the pair counts and compare matched cuts with the energy control.

SGF commit `2f53b71` shows that candidate discovery remains the bottleneck for four-hop queries, and graph walks complement the semantic pool. Use the existing linked and graph evidence for the first reader comparison. `reader_eval.py` verifies the frozen 800–919 bundle, freezes the excerpts and generates short answers. Its offline scoring path reads the references. Run both readers with the same precision, prompt and evidence hash. The last public evaluation split remains reserved from row 1120.

The [local reader smoke](reader-smoke-scores.json) generated both retrieval arms on four paired development IDs. Exact match was zero on both. Graph word F1 was 0.167 and linked word F1 was zero. The sample checks generation and offline scoring. It is too small to compare retrievers. After version 2 finishes, compare the intact 3B parent, matched energy cut and causal cut on the same saved reader inputs.

The [private Kaggle notebook](https://www.kaggle.com/code/pranavuttarkar/memory-conditioned-pruning-sweep/edit) submitted version 1 with T4 x2. It fetches `causal.py` from commit `156dfbfa0134c3bc677219a063a424850d737a57` and writes `study-Qwen2.5-*-541.json` under `/kaggle/working`. Check the version status and logs, then archive the JSON after verifying its model revision and arm coverage. The experiment uses synthetic data only. SGF coordination confirmed the existing 800–919 reader bundle and 1120+ holdout boundary. SGF's latent retrieval controls are in `1a1e09b`.

Compare 10/25/40/55/70/85% MLP width cuts rounded to 128-channel tiles. Each selector gives a nested ordering within a layer. The score uses the largest positive normalized damage to a protected family, minus the weighted amount of closed-book damage recoverable with supplied evidence. Compare weights 0, .25 and 1 to isolate the restoration term, with energy and random controls. Verify the full joint mask at every cut. The first run uses eight easy fact triples and a small protected calibration suite. Rankings from isolated interventions may degrade at large cuts through interactions. The reported parameter counts are arithmetic equivalents for physical slicing. Measure real size and latency after materializing shortlisted rungs.

To materialize a shortlisted point, run `python export_cut.py RUN.json causal025 REMOVED_CHANNELS OUTPUT_DIR --model Qwen/Qwen2.5-1.5B-Instruct` using the actual model and width from the report. Version 1 requires the explicit model ID. New reports store it. The exporter validates the channel order, constructs narrower dense projections, checks parameter count and mask equivalence, and reloads the checkpoint before publishing the local directory. Keep checkpoint files out of Git.

The [easy retrieval-control sweep](easy-sweep.json) kept all 12 pairs correct from 0 through 69.7% MLP width removal. The [refinement](easy-refine.json) found 1/12 at 73.7%, 0/12 at 77.6%, and 1/12 at 81.6%. At 85.5%, next-digit accuracy fell to 3/24 and paired accuracy was 0/12. The first observed cliff lies between 69.7% and 73.7% on this cohort. A physical 69.7% cut produced 275,208,064 parameters, down from 494,032,768 (44.3% total reduction). Its logits matched the masked model within 0.000171 on the 24 prompts. This is a narrow evidence-copying result with title-linked retrieval and a single possible answer visible. A separate 0.5B competency pilot got 0/24 edit pairs and 2/48 stable answers on the stricter task. Use the larger-model run to assess the reasoning cutoff.

Use the absolute parent competency gate before interpreting relative preservation. On competent parents, inspect where paired edit accuracy falls below 90% of the parent alongside stable accuracy and missing-evidence error. Report the first tested crossing and bracket it with adjacent rungs. If the curve recovers at higher cuts, report every crossing. Confirm promising cuts with independent calibration seeds and the frozen SGF reader bundle. If both parents fail the gate, keep their raw outcomes, develop a format check on a separate cohort, and rerun with a competent parent. A CPU baseline-only run on the 0.5B model deliberately probes below the gate as a diagnostic. The separate `easy_sweep.py` uses the archived single-candidate SGF evidence to measure an evidence-copying limit. Treat it separately from the paired reasoning limit.

**Next action** Run the verification commands below. Then implement P1 on Kaggle with Qwen2.5-1.5B-Instruct, escalating to 3B if needed. Keep both codes visible. Use 100 worlds per family, paired correct as the primary measure and original accuracy, edited accuracy and identical-answer rate as diagnostics. Fix one prompt on separate development examples. Generate new worlds with disjoint identifiers for calibration. Continue only after the competency gate. Test the chosen parent on the S1 evidence bundle with greedy short free answers and score offline. Do not repeat the 0.5B easy task as a quality benchmark.

| Both versions correct | Parent | Energy pruning | Random pruning |
|---|---:|---:|---:|
| Linked retrieval | 12/12 | 12/12 | 7/12 |
| BM25 | 0/12 | 0/12 | 0/12 |
| Oracle supplied records | 12/12 | 12/12 | 7/12 |
| Oracle with both alternatives visible | 0/12 | 3/12 | 0/12 |

Linked retrieval and oracle supplied the same two records here. The SGF title links effectively resolved the join. BM25 had zero complete evidence sets. With both codes present in fixed order, only the assignment changes. Three improved pairs are exploratory (two-sided exact paired sign test p=0.25). This is a single-seed next-digit pilot. Energy calibration used the independent box task. No causal selector or native-size comparison has run yet.

- P0 used CPU FP32, PyTorch 2.6.0 and Transformers 4.49.0. Removing 25% of intermediate channels reduced total parameters from 494,032,768 to 415,586,176 (15.9%). The parent got 25/48 next digits right and both sides of 4/24 pairs. Energy selected channels got 16/48, random got 5/48, both got zero complete pairs. Mask versus slice max logit error was below 0.00006 on two prompts, with zero reload difference. These probes test a selection change with two possible answers visible. The parent is too weak here to interpret failure as loss of reasoning. Checkpoints were temporary.
- S0 trained two alternative XGBoost objectives on questions 0–399 and compared on 400–799. At six passages, the existing classifier got 90/400 complete, pairwise 91 (2 wins, 1 loss, paired 95% interval −0.5 to +1.25 pp), NDCG 90 (3 wins, 3 losses). At four passages they got 75, 79 and 74. Stop tuning ranker objectives on these rows. Repeated inspection makes this development data.
- Existing SGF binary fusion recovered every support on 175/400 at 64 and 85/400 at six. The 3-hop subset fell from 48/134 to 10/134. The 4-hop subset had only 7/70 at 64 and zero at six. Prioritize selection for 3-hop and new candidate discovery for 4-hop. The 16× storage saving applies to embedding payload only. Count the text store, lexical index, encoder and reader separately.

## SGF coordination and next implementation

SGF source at first run was PranavUttarkar/SemanticGravityFieldsImplementation commit `dcdd5e4`. Coordination sent to the existing SGF research chat on Dec 23. Check its latest results before launching jobs. SGF owns planning, propagation and Kaggle jobs already queued there. This fork owns matched reader comparisons and integration. Use read-only SGF inputs and new output paths. Checkpoint code, environment, corpus and weight hashes per run.

1. S1 first inspects `git -C $sgf log -5 --oneline`, `MUSIQUE.md`, and `results/musique*`. The earlier plan assigned 800–919 to reader evaluation and 920–1119 to planning. Treat 0–1119 as development. Reconcile later usage before reserving anything. Collect fresh independent examples if fewer than 1,000 unused eligible cases remain. Never pool across different protocols to reach sample size.
2. SGF's SHARED_EVAL.md reserves 1120 onward until joint freeze. Its export_evidence.py produces 800–919 linked and graph excerpts (four passages capped at 180 Gemma tokens each). Use evidence.load_bundle for reader inputs and a separate scoring process for references. Keep question IDs, ordered hashes, timing and truncation metadata. Compare complete evidence before and after truncation. Preserve the 4,194,292-token mixed-corpus label. SGF jobs 52 and 53 finished. Learned planning improved complete support 42→50/200 but cost 667 vs 40 ms and gained one exact answer. Keep it as an ablation. Graph and asymmetric fusion each got 11/120 exact answers on Gemma. Check version 54 propagation status before launching another job.
3. S2 tests SGF's `musique_propagate.py` and `musique_plan.py` outputs. Tune on 0–399 only. Compare 3/6 passages under 512/1024-token caps and at most four searches. Include encoder, planner and intermediate reader costs. Use unmodified direct fusion and the trained graph as controls. Require a ≥3 pp development gain in complete support at six without a latency regression, or a measured cost reduction at equivalent quality. Otherwise retain the simplest competitive arm. Annotated planning and gold supports are diagnostic only. Pause wells, generic gates and synthetic length scaling.
4. P1 uses 100 new worlds per development family. Include changed bridge, irrelevant edit, absent support and shuffled order with both alternatives visible. Require ≥70% correct paired edits with oracle evidence and ≥80% unchanged-answer accuracy before attributing damage to pruning. If below threshold, check formatting and move up a model size. Never optimize on the final cohort.
5. P2 uses 64-channel tiles, same layer quotas, and 10/25/40% channel cuts initially. Screen on activation energy then intervene on shortlisted tiles and matched random tiles. Use separate calibration families for factual recall, original evidence, substituted evidence, novel rules and ordinary instructions. For each tile compute mean drop in gold versus foil margin per family divided by intact calibration margin standard deviation floored at 0.1. Start with max positive protected harm minus λ times positive closed-book damage restored by correct evidence. Restoration equals max(0, closed damage − supplied damage). Drop lowest scores. Sweep λ in {0, 0.25, 1} on development only. Check joint ablation every 5% and stop a cut on collapse. Include energy matched for calibration tokens. Preserve a zero-training track. A later equal-token recovery arm is a separate experiment.
6. J1 first compares parent, energy, proposed and two native peers with oracle, BM25 and best SGF evidence. Require improvement over energy on fresh development edits across three calibration seeds before scaling. If retrieval improves every reader equally, report a retrieval gain. If a native small model wins, keep it as the deployment baseline. Quantized parent and strong dense retrieval are mandatory before any public frontier claim.
7. J2 tests SQLite execution on unseen databases with identical schema/example budgets, multiple database instances where feasible and read-only execution. Follow official Spider or BIRD scoring for public claims. Keep code tracing, long-term memory and math as later independent replication niches. Promote only one preregistered primary claim. F1 applies the exact thresholds in PROTOCOL.md, logs all arms and publishes failures.

## Resource sweep

Cross actual retained parameter fractions near 100/85/70/55/40% with no retrieval and index caps of 10/100/1000 MB where feasible. Keep corpus and question distribution fixed. Record infeasible cells. Hardware-aligned MLP cuts cannot always hit target sizes. Start with three points around the best development configuration. Compare accuracy at equal total storage, peak VRAM, host RAM and p95 latency separately. Include ingestion amortization and active MoE compute. Prefer Kaggle for screening and TAMU for promotion. Measure 100 queries before projecting GPU-hours. Paid rental needs a cost decision.

## Reproduction from this directory

PowerShell, using the local sibling SGF checkout with its cached graph data and seed/linked weights. The pilot expects Transformers 4.49.0 and a local Qwen2.5-0.5B-Instruct checkpoint in the parent workspace. Use fresh filenames.

```powershell
$sgf = (Resolve-Path '../../../../IMplement Semantic gravity fields').Path
python check.py
python evidence.py $sgf
python reader_eval.py $sgf parent-answers.json --model Qwen/Qwen2.5-1.5B-Instruct
python reader_eval.py $sgf parent-scores.json --predictions parent-answers.json
python rerank.py $sgf --out repeat-rerank.json
python pilot.py --out repeat-pilot.json
python pilot.py --sgf $sgf --pairs 12 --out repeat-combined.json
python pilot.py --sgf $sgf --pairs 12 --conflict-only --out repeat-conflict.json
python easy_sweep.py --output repeat-easy-sweep.json
python easy_sweep.py --cuts .74 .78 .82 --output repeat-easy-refine.json
```

Use `--model` to point to another Qwen2 checkpoint. Local probes use a single next digit, no generation loop. The full evaluation requires free responses, correct evidence citations, response lengths, unanswerable cases and paired source-cluster intervals. Never use forced choices for headline accuracy.

