# Reasoning under replaceable memory

**Status:** Original protocol for the replaceable-memory study. Thresholds and sizes below are experiment targets. The [project objective and current snapshot](README.md#objective) track the public-benchmark pruning work, verified results, and when to revisit retrieval.

## Research question

Can a larger pretrained model be structurally compressed into a smaller reader that preserves transferable computation, follows changing external evidence, and outperforms both conventional pruning and native small models at the same system budget?

The distinction is behavioral and causal. A channel that contributes to recalling an encyclopedia answer may also contribute to syntax, inference, or binding the same entity to a newly supplied value. We should retire capacity only where external evidence can replace its contribution. The frequency of a fact is informative about deployment demand, but does not establish that any particular neuron is dispensable.

## Starting evidence and novelty

The linked Cale branch (`896370a30bb4111aea0c57e3449b20917deccc0e`) already investigates zero-SGD reasoning-core extraction. The [2B report](../reasoning_geometry/reasoning_core/REASONING-CORE-REPORT.md) describes removal of 15.8M of 1.882B total parameters (0.84%) and reports a strong-reasoning macro average of 35.83% against 35.67% for the parent and 36.33% for a size-matched control. TriviaQA dropped from 17.5% to 13.5%; SQuAD v2 also dropped from 46% to 40%. These are interesting dissociations at a small compression ratio. The [current 35B scorecard](../../CURRENT_FOCUS.md) shows much larger weight reductions but substantial loss of absolute arithmetic and tool-use capability in live tests. Compare both sides of that result.

Our other project, [SemanticGravityFieldsImplementation](https://github.com/PranavUttarkar/SemanticGravityFieldsImplementation), studies compact external evidence storage and retrieval. Its `MUSIQUE.md`, `BINDING.md` and `READOUT.md` motivate separating evidence availability from reader utilization. Its original KV-field ablation did not establish a broad gain over simpler retrieval. Start with the project's strongest verified compact retrieval policies, including a plain BM25 control; test field-based KV compression only as an additional arm after the reader study.

Related work establishes important precedents. [LLM-Pruner](https://arxiv.org/abs/2305.11627), [Minitron](https://arxiv.org/abs/2408.11796), [Sheared LLaMA](https://arxiv.org/abs/2310.06694), [D-Pruner](https://aclanthology.org/2024.findings-naacl.91/), [task-aware pruning](https://arxiv.org/abs/2510.22489), [reasoning-aware compression](https://openreview.net/pdf/fa7d9bd278a00e3b281567830445203221970fe7.pdf), and [KOFF](https://arxiv.org/abs/2605.29075) mean that domain-aware pruning, reasoning-aware calibration, structural slimming and memory separation are established research directions. The distinctive test here is whether **counterfactual evidence substitution and cross-task causal utility predict which physical channels can be removed, yielding better open-book reasoning at a fixed end-to-end memory and inference budget**. A second contribution would be a rigorous map showing where this breaks.

## Experiment 1 — Paired causal pruning

### Data construction

Generate independent calibration, development and sealed test sets. Each set has matched families and balanced answer labels. Separate by entity, relation, task template, source document and generator seed. Reserve whole task families and a second real corpus for out-of-distribution evaluation. Record source revisions, splits, seeds and hashes before scoring.

For each fact known by the parent under a fixed prompt, construct variants:

1. Closed-book fact question, including paraphrases and head/mid/tail frequency slices measured in an independent corpus where available.
2. Original fact supplied as evidence, with the same wording.
3. Counterfactual fact supplied as evidence, replacing the value while holding the question constant. The desired answer follows the instruction to use the supplied fictional record.
4. Novel entity and relation with equivalent evidence and matched surface form.
5. Missing evidence or wrong-entity evidence, requiring explicit abstention in the evidence-only protocol.
6. Multi-hop inference using supplied facts, plus a matched exposure control where the answer can be copied directly. Vary chains of two, three and four hops, conditions, arithmetic, joins, and exception rules. Provide difficult distractors and perturb evidence order.

Include self-contained procedural logic, execution tracing, mathematical problems and ordinary instruction-following in protected calibration. Balance token budgets, formatting, answer lengths, entity lengths and reasoning-trace sampling. Measure both prefills and generated/teacher-provided valid reasoning trajectories. Include matched no-reasoning text so longer traces do not automatically make a group appear important.

For deployment, the synthetic task families must be representative of the target workload. A small reader for operational manuals does not require the same protected calibration mix as a code tracer.

### Structural groups

First operate on dense SwiGLU intermediate channels. One channel consists of the corresponding rows in `gate_proj` and `up_proj` and the corresponding column in `down_proj`. Use uniform-width, hardware-aligned per-layer cuts for the first standard Transformers export. Protect the attention, residual width, token embeddings, output head, normalization and layer depth. These components may be studied as separate controlled axes later.

For MoE, extend grouping to expert tiles (and full experts separately), using routed activation times router weight and protecting the shared path. Measure dispatch/load imbalance and actual active parameters. Do not assume expert specialization means trivia specialization. Use the upstream physical carver for architecture-specific heads rather than treating state-space and attention heads as interchangeable.

### Scoring and interventions

For a group g, calculate its contribution in each family from the post-gate activation h_g and output projection column W_g. A cheap candidate-ranking signal is the example-wise mean of |h_g| squared times ||W_g|| squared, standardized within each layer/family using development calibration only. Average examples equally, with separate input and decode summaries. This serves as screening and as the reasoning-activation baseline.

The proposed selector adds causal verification. Mask a candidate channel/tile set on matched prompts and measure change in gold-versus-distractor answer margin (plus actual free-generation accuracy on a subset). Define cost E_g as the maximum normalized harm across protected reasoning, novel open-book, counterfactual, language and missing-evidence families. Define M_g as causal closed-book recall harm for parent-known facts. Define R_g as restoration by correct external evidence after masking, evaluated relative to the unmasked reader on those same facts. Require small open-book harm, including counterfactuals. Reward recall removal only when restoration is demonstrated. Avoid rewarding a generic reduction in answer confidence.

Rank eligible groups by protected-harm-adjusted replaceable recall contribution, with a prespecified sensitivity grid for the recall penalty and protected cost. Compute family-average and worst-family variants. Use a floor for high-utility channels and a minimum per-layer width. Hold the exact layer-wise count and physical parameter budget constant for baseline comparisons. Initial screening may use activations; estimate causal effects with tile and set interventions, then refresh scores on the reduced network as interactions accumulate. Record group size, individual and joint ablation effects, and selection stability across independent calibration splits.

Three mechanisms to distinguish:

- Targeted recall groups have high closed-book contribution and low protected harm when evidence is supplied.
- Transferable groups remain causally useful across novel symbols, relation changes and held-out reasoning families.
- Shared or interacting groups may score highly for both; preserve them. Effects may be distributed and nonlinear rather than neatly separable.

Start with actual slicing and no weight reconstruction, then compare with the upstream activation-energy selector and closed-form local output reconstruction at identical budgets. If allowed in a later regime, apply the same token-limited recovery training to every relevant pruned arm and a native small baseline. Keep zero-SGD and recovery comparisons distinct. Primary selection is task outcome and resource use.

### Pruning controls and budgets

| Arm | Selection | Matched condition |
|---|---|---|
| Parent | No cut | Same prompts, memory and decode settings |
| Random | Layer-matched, at least 3 seeds | Same physical widths |
| Magnitude | Weight norms | Same widths |
| General activation | Generic mixed calibration | Same tokens and widths |
| Reasoning activation | Protected reasoning calibration only | Same tokens and widths |
| Trivia contrast | Activation contrast without causal restoration | Same tokens and widths |
| Proposed | Causal protected harm plus replaceable recall | Same widths |
| Reverse | Drop top protected/transfer groups | Same widths, diagnostic only |
| Strong existing selector | Upstream energy/pullback on supported architecture or activation-aware structured baseline | Same widths |
| Native small | At least two competitive checkpoints near actual pruned size | Same evidence, tools, precision, token/time budget |

Sweep 0%, 10%, 25%, 40%, 55%, 70% retained-channel cuts (percentage is removed MLP channels, report actual total parameters and bytes separately). Do not claim 70% model compression when cutting 70% of the MLP. For a parent P with removable MLP total F, the rough remaining size is P - F * cut. Count tied weights once; use exact exported parameter census. At each rung retain all attention and embeddings initially. Compare matched BF16/FP16 first, then common production quantization if supported.

## Experiment 2 — The evidence utilization frontier

Freeze candidate readers chosen on development. Cross reader type (parent, proposed, strongest conventional pruning, native small) with evidence delivery (closed book, oracle supporting text, BM25, compact linked/graph retrieval from Semantic Gravity Fields, and optional larger dense/hybrid retrieval). Every reader sees the identical evidence for each controlled retrieval arm. The end-to-end adaptive retrieval arm may query the store using its own predicted subquestions, but receives identical tools, query caps and read-byte limits. Oracle evidence is a diagnostic arm separate from actual retrieval.

Use two independent tasks:

- **Changing manuals and structured worlds.** Generate novel product names, versioned specifications, exception rules, ledgers and dependency graphs. Include an edited document that reverses the answer, stale conflicting text, an unrelated edit and missing evidence. Fix a single acceptance test for grounded answers with evidence IDs. Include new documents submitted after reader extraction. Test clean and corrupted metadata.
- **Connected factual evidence.** Use MuSiQue 2–4 hop and HotpotQA as natural validation, reserving a genuinely independent answer-generation cohort and a new document split. Use the existing project's mixed-corpus protocol for retrieval benchmarking and report it as such; also use a standard dataset configuration for public comparability. Include single-hop control and adversarial distractors. Scale corpus size and passage budget independently (e.g. 8K, 128K, 1M, 4M tokens; 3, 6, 12 passages with matched token caps).

Readout measures include support recall/all-support rate, answer EM/F1, support citation correctness, intervention-pair accuracy (both original and edited answer correct), stale-answer rate, abstention on missing evidence, and accuracy conditional on complete support. This distinguishes retrieval failure from reasoning failure.

For a fixed base reader and memory arm, report the paired effect of pruning. For each reader, report the retrieval effect. The interaction, `(pruned_open - pruned_closed) - (parent_open - parent_closed)`, is descriptive of relative external-evidence benefit; the primary outcome is absolute grounded accuracy and edit consistency at matched budget. Also report the effect of memory method on actual serving cost and the reader-by-retriever interaction. Greater benefit from context due solely to lower closed-book scores does not establish better evidence utilization.

## Other regimes

| Priority | Regime | Tests | Target claim if successful |
|---|---|---|---|
| 1 | Evidence-grounded operating manuals, contracts or local records | Versioned rules, conflicts, multi-hop across documents, abstention, real MuSiQue/HotpotQA | Smaller specialist follows current records better than same-size models, with resource savings |
| 2 | Procedural code/data reasoning | CRUXEval, generated unseen execution traces, SQL over held-out schemas, transformations with supplied specs | Specialized model achieves superior accuracy or quality per joule/second on structural tasks |
| 3 | General reasoning core | GSM8K, independently generated math, ARC-Challenge, held-out formal logic, instruction-following | Cross-family transfer and high parent retention with less capacity; strongest and hardest outcome |
| 4 | Large MoE surgery | Public Qwen3-30B-A3B or exact upstream 35B if available, expert tiles and shared-path controls | Large stored-weight savings with comparable active compute and measured system/serving advantage |

Every regime includes the common calibration-independent tests. A regime qualifies independently; do not tune the methodology on the final test if an earlier target fails.

## Success criteria and Pareto analysis

Pre-register one primary niche and a final size before opening the sealed evaluation. Recommended primary niche: intervention-consistent, evidence-grounded multi-hop answers under bounded memory. Select the smallest development checkpoint whose absolute accuracy is near the parent and beats native same-size baselines. Choose a practical target of at least 25% total parameter reduction from a 7–8B parent, preferably 40–50% if the accuracy curve permits. A separate MoE target of ≥2x stored-parameter reduction is worthwhile, with active compute audited.

For a headline success, require all of the following on the sealed evaluation:

- Proposed arm beats the best conventional pruned arm and native-small baseline at the matched resource budget, with a positive lower bound on paired 95% confidence intervals for the preregistered primary task. Aim for at least +5 percentage points absolute for a meaningful advantage.
- At least 90% relative parent accuracy on the primary niche, with an absolute noninferiority margin of 5 percentage points tested explicitly if claiming retention.
- Demonstrate selective loss of parent-known closed-book facts, while retaining supplied-evidence function and reporting missing-evidence hallucination rates. Trivia loss alone is insufficient.
- Verify cold reloading of a physically smaller checkpoint. Compare masked and sliced logits on a smoke sample as an engineering equivalence check. Track actual model bytes, inference peak GPU and host RAM, active KV, index bytes and retriever model bytes, on-disk storage, ingestion time, per-query latency (including search), prefill/decode tokens, tokens/s and throughput. Report batch sizes, hardware, precision, warmed and cold paths, and amortized ingestion at a declared query count. Report active vs total parameters for MoE.
- Plot accuracy against actual total model bytes, GPU peak memory, and end-to-end p50/p95 latency separately. A model is Pareto-nondominated only within the stated workload and measured comparison set; competing precision, native models and retrieval systems must be included. An MoE with less stored weight but similar active inference need not be faster.

Use paired bootstrap over questions, clustered by source/template for synthetic siblings and connected documents. Use McNemar on paired binary outcomes and report wins/losses. Use at least 1,000 independent examples for the primary final comparison, with a larger sample if pilot discordance implies insufficient power to resolve 5 pp. Report calibration seeds, random-pruning seeds, task-specific scores, invalid-output rates, and all prespecified rungs. Use fixed max output tokens and a second matched latency or token-budget evaluation. Retain raw transcripts, including failures. Report confidence intervals and comparison scope.

## Compute tiers and decision gates

1. **Local CPU:** downloaded Qwen2.5-0.5B checkpoint, only verify pipeline, paired generator, physical slicing/reload and scoring. A tiny model may be below the useful capability floor; no headline claims follow. No new inference was performed before the protocol review.
2. **Kaggle:** 1.5–3B dense parent for screening, then a 7–8B parent using accelerator memory that accommodates the chosen precision (7B BF16 weights alone are about 14 GB); a 16GB T4 may require sequential layer statistics or smaller batch/model. Cache bounded activations or summary statistics, not full traces. Sweep several cuts on the development data, with a quick small eval before generation-heavy runs. Run the native-small and quantization controls serially on the same hardware.
3. **TAMU HPRC:** use Grace A100 40GB or ACES H100 if allotted, for the full dense study, parallel seeds and promotion of successful cuts. Check actual Slurm allocation and model access. [Grace hardware](https://hprc.tamu.edu/kb/User-Guides/Grace/Hardware/) · [ACES hardware](https://hprc.tamu.edu/kb/User-Guides/ACES/Hardware/). A 30.5B model requires about 61GB just for BF16 weights, before activations and temporary buffers; plan an 80GB device with tight streaming or multiple GPUs. [Qwen3-30B-A3B model card](https://huggingface.co/Qwen/Qwen3-30B-A3B).
4. **Vast.ai:** on-demand only if the dense pilot shows the selector beat matched pruning at useful cuts and campus compute cannot support the promotion. Benchmark a fixed sample for 100–200 examples first; estimate wall time from measured prefill, decode and reconstruction rates before booking a full run. No rental or spending is implied by this protocol.

Budget in generated tokens first. For example, 12 candidate arms × 3 rungs × 250 development examples × mean 256 output tokens is 2.3M output tokens, before calibration and prefill. Stage screening with short deterministic answers, then full generation only on promising rungs. Final 6 readers × 4 evidence arms × 1,000 items × mean 256 tokens is 6.1M output tokens. At measured 100 aggregate tokens/s this example costs roughly 17 GPU-hours of decode alone, before retrieval, prefill, calibration, repeats and slow cases. Log the pilot throughput and use it to size the real job array. These are planning estimates, not measured throughput or rentals.

## Publication deliverables

The strongest result is a portable smaller reader that handles new and changed facts via the same external store, with an independently benchmarked Pareto point. Release exact scripts, reproducible manifests, row-level evidence, exported weights or a deterministic extraction recipe where licenses permit, and a concise model card stating its supported niche and failure cases.

Figures: (1) counterfactual twins demonstrating selective retention, (2) pruning trajectories with trivia, novel reasoning and evidence intervention accuracy, (3) full-system accuracy/bytes/latency Pareto plots including native baselines, (4) controlled retrieval × reader interaction and error breakdown. A short demonstration changes a manual's rule and shows all models with the same retrieved passages. Report the actual result and scope, even if no new frontier point emerges.

