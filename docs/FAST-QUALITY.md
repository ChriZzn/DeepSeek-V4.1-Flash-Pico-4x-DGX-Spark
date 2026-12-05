# fast-quality: max-speed with its quality bugs fixed, at most of its speed

Work on 2026-12-05 on the four-box ring (dgx01–dgx04), following up `~/Desktop/ANALYSIS.md`.

- **Code:** branch `fast-quality` of the local repo, commits `449ede6` and later, on top of `main`, not pushed.
- **On dgx01:** the same changes are applied as an uncommitted diff in `~/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`, and the engine has been rebuilt from them.
- **To run it:** `~/ds4/ds4 restart fast-quality`, or `PROFILE=fast-quality` in `.env`.

## Result

`fast-quality` is the max-speed profile with four settings changed. Those settings are its only differences from max-speed (start.sh):

| Variable | max-speed | fast-quality |
|---|---|---|
| `DSGB10_RELAX` (relaxed draft acceptance, one user, T = 0) | any draft with 0.5% probability | draft logit at most 2 below the top token's |
| `DSGB10_FQ_RENORM` (kept routing weights after pruning) | renormalised to sum to the full top-6 | **0**: kept experts keep their own weights |
| `DSGB10_FQ_OEA_ADAPT` (experts that join a batch step's shared core) | each row's top 1 | each row's top 1, plus its second when that weighs at least half as much (`2,0.5`) |
| `DSGB10_CF_MLP` (the model that decides how many drafts a one-user step verifies) | `cfmlp_wave3.bin`, trained for max-speed's loose acceptance | `cfmlp_cml.bin`, the lossless profile's; a gate never picks a token |

The fixes in the engine apply to every profile, max-speed included: the guard fix and exact JSON routing (section 1), and the wide-router race (section 3).

### Speed

Same build, same benchmark (`tools/bench/bench.py`), T=0 unless marked. Each figure is the mean, across runs on the final build, of every run's median: 4 runs for max-speed, 4–7 for fast-quality. Lossless is from `.env`'s notes, except for thinking.

| tok/s | lossless | max-speed | fast-quality | fast-quality / max-speed |
|---|---|---|---|---|
| 1 user, chat | 83 | 138 | 123 | 89% |
| 1 user, code | 137 | 241 | 229 | 95% |
| 1 user, chat, T=1 | — | 94 | 107 | **115%** |
| 1 user, code, T=1 | — | 198 | 194 | 98% |
| 8 users | 288 | 505 | 495 | 98% |
| 16 users | 391 | 676 | 647 | 96% |
| Thinking, per stream, 8 at once | 31.7 | 51.6 | 52.6–53.0 | 100% |

How the T=1 and thinking rows were measured:

- **T=1** is the server's default when a client sends no temperature, which is what ANALYSIS.md found the production client does. T=1 never uses relaxed acceptance. Each run's figure is the median of 8 requests. The lossless gate model is why fast-quality is faster than max-speed here.
- **Thinking:** the median, across hard thinking tasks, of each task's own tok/s, with 8 tasks running at once.

**Where the speed is not fully kept: one user at T=0 (chat 89%, code 95%).** That cost comes from capping relaxed acceptance. The cap is exactly what stops long answers from looping, and every looser rule tried brought the loops back (section 4). That includes two structural rules built for this work: requiring a payoff, and staying loose only for an answer's start.

The gate model won most of the gap back (section 6): fast-quality's one-user chat went from 101–106 to 120–126 tok/s. Other levers that add no deviations were measured as well; none helps:

- **Tighter one-user pruning:** cuts the step by at most 2% (23.0 → 22.6 ms at 1 user × 8 rows).
- **Draft length** (`DRAFT_DYN` 2, 4 and 5 against 3): 100–107 chat and 209–239 code tok/s, within fast-quality's own spread.
- **Upstream Wave 12's gate**, its `cfmlp_wave12.bin` and its ratio gate: 116–123 chat tok/s, no better than the lossless gate model.

### Quality

Columns:

- **max-speed as shipped:** the build before this work.
- **max-speed, fixed build:** max-speed's settings on the final build. The guard and race fixes act on every profile, so they show up in this column as well.
- **fast-quality:** the three setting changes on top of the fixed build.

| Check | lossless | max-speed as shipped | max-speed, fixed build | fast-quality |
|---|---|---|---|---|
| Tool calls and JSON-mode answers, 16 clients, broken | — | 6 of 1,920 (and 1–4 per 960 in earlier runs) | **0 of 1,920** | **0 of 960**, twice (and 0 of 1,920 with `OEA=2`) |
| Thinking probe, failed tasks (runaways + wrong answers), same 256 tasks | 1 + 1 of 256 (0.8%) | 2.6% runaways (ANALYSIS.md) | 12 + 0 of 256 (4.7%) | **12 + 3 of 768 (2.0%)** in three runs; p = 0.02 against the fixed build's max-speed, p = 0.16 against lossless |
| Long answers, tuning set (7 × 3,000 tokens): looped texts / worst repeated 8-grams | 0 / 0.0% | same as the fixed build (the fixes don't touch one-user steps) | 3 / 18.7% | **0 / 1.1%** |
| Long answers, held-out set (8 × 3,000 tokens, never used for tuning): looped texts / worst | 0 / 0.6% | — | 2 / 37.0% (plus one at 7.6%) | **0 / 2.7%** |
| Perplexity of its own long answers (tuning set; held-out set) | 1.104; 1.103 | — | 1.537; 1.446 | 1.290; 1.236 |
| Output shift from pruning, teacher-forced, KL against unpruned (16 users; 8; 4; 1 user) | 0 | 0.242 at 16 users, and runs differed by 0.119 between repeats | 0.244; 0.287; 0.203; 0.054 | **0.118; 0.147; 0.119; 0.026** |

The thinking probe has 256 hard tasks a run (exact base64 decoding at low effort), 8 at once. A runaway is a task that thinks until the 8,000-token limit and never answers. It is a deliberately hard synthetic task: its rates are not production rates (ANALYSIS.md).

## What was wrong, and what changed

### 1. Tool calls and JSON broken under load: the guards lost track of their sessions (fixed; commit `449ede6`)

The DSML guard and the `<think>` guard route tool-call and thinking rows exactly. Each keeps a per-session (position, token) chain on the GPU, and every step's sampling moves the chain on.

When a batch run ends, its queued step is discarded. Runs end when a new request arrives, a time slice ends, or the copy loop switches. That discarded step had already moved the chain on.

The next run then started behind the chain, so the check no longer matched. The guard stayed off until a `｜DSML｜` or `<think>` token appeared again:

- Inside a tool call, rows were pruned again. Measured: `<｜DSML｜parameter name="` lost in a 96-row step.
- `<think>` sits in the prompt, so it never appears again. `THINK_EXACT` stopped guarding after a request's first pause. That is why ANALYSIS.md found that `THINK_EXACT=7` "did not help".

**Fix:** the host re-seeds the guard state at the start of every decode run (`Model::guard_seed`), from the tokens actually sent and the prompt's tail. `response_format: json_object` requests are also routed exactly, not only sampled exactly.

Measured, 1,920 requests each:

| Variant | Broken |
|---|---|
| With the fix | 0 |
| Fix without exact JSON routing (`EXACT_JSON=0`) | 9: 8 wrong JSON values, 1 tool call broken at its first token |

The fix does not change speed. Exact JSON routing costs about 5% of wall time when every request is a JSON-mode request.

JSON asked for only in the prompt (no `response_format`) was never broken in any profile: 0 wrong values of 504 on max-speed. Some answers put a sentence before the JSON.

### 2. Thinking failures: fewer with better pruning, with no extra rule for thinking

Failed tasks on the probe, as runaways + wrong answers:

| Setting | Failed tasks | Thinking tok/s per stream |
|---|---|---|
| lossless | 1 + 1 of 256 | 31.7 |
| max-speed, fixed build | 12 + 0 of 256 | 51.6 |
| `<think>` rows routed exactly (`THINK_EXACT=7 THINK_MINK=6`) | 0 + 1 of 256 | 32.7, lossless speed |
| `FQ_THINK_K0=3` (`<think>` rows keep their own top 3) with `FQ_RENORM=0` | 4 + 1 of 256 | 45.1 |
| the same with `OEA=2` as well | 2 + 1 of 256 | 44.2 |
| `FQ_RENORM=0 OEA=2` (two runs) | 6 + 4 of 512 | 51.6–51.8 |
| **fast-quality** (`FQ_RENORM=0 FQ_OEA_ADAPT=2,0.5`, three runs, the last with the lossless gate model) | **3 + 1, 5 + 2 and 4 + 0 of 256** | **52.6–53.0** |

Pooled over the five runs with `FQ_RENORM=0` and a larger core (`OEA=2` or the adaptive core), 25 of 1,280 tasks failed (2.0%):

- Against max-speed: fewer. Max-speed failed 4.7% on this build in one run, and 3.4% of runaways pooled over earlier builds (22 of 640). p ≈ 0.01 against the one run.
- Against lossless's 0.8%: higher, but not significantly so with these samples (p ≈ 0.15).

Task 186, the most frequent wrong answer, is wrong in lossless too. Only exact routing inside `<think>` reached zero runaways, at lossless thinking speed (see trade-offs).

### 3. Race in the wide router (fixed; commit `d34f742`)

`k_oea_pass2` is a programmatic dependent launch. It read the batch core that `k_oea_pass1` writes without `griddepcontrol.wait`. Every wide step above 32 rows (8 or 16 users with drafts) could see part of the core or none, and its rows then kept little more than their top 2 experts.

Two identical teacher-forced max-speed runs differed by KL 0.119; after the fix they are bit-identical. The average error against unpruned hardly changed (0.24), so the race made results random rather than worse on average.

### 4. Long answers loop: relaxed acceptance steers them into the drafter's style

Relaxed acceptance takes a draft token that is not the model's first choice. Greedy (T=0) one-user steps take any draft with 0.5% probability; sampled steps at T ≤ 0.25 already used a logit-gap rule.

In a looping max-speed essay, 175 of 1,089 tokens were such drafts. The median one had 0.2 of the top token's probability, and many replaced confident picks: `alphabet` at 1% over `language` at 99%. The text took on the small drafter's generic, repetitive style and then looped.

The anti-repetition guard (`RELAX_NOREP`) blocks relaxed tokens that complete a repeated trigram, so it cannot stop the model itself from looping once the style has drifted. Its history was also lost on run restarts; fixed behind `FQ_REP_KEEP=1`, but that changed nothing.

Tuning set, 7 long answers, one user:

| Acceptance rule | tok/s (T=0 mean) | Perplexity | Repeated 8-grams, mean / worst | Looped |
|---|---|---|---|---|
| lossless | 102.5 | 1.104 | 0.00 / 0.0% | 0 |
| max-speed: any draft ≥ 0.5% | 180.6 | 1.537 | 6.85 / 18.7% | 3 |
| no relaxed acceptance | 137.6 | 1.148 | 0.89 / 6.0% | 1 |
| draft ≥ 5% | 166.8 | 1.285 | 7.31 / 30.7% | 2 |
| p(top) − p(draft) ≤ 0.7 (TensorRT-LLM's rule) | 170.7 | 1.301 | 11.9 / 53% | 2 |
| p(top) − p(draft) ≤ 0.5 | 157.2 | 1.238 | 1.33 / 8.8% | 1 |
| p(top) − p(draft) ≤ 0.3 | 139.9 | 1.197 | 0.54 / 3.7% | 0 |
| logit gap ≤ 1 | 138.0 | 1.193 | 0.30 / 1.9% | 0 |
| **logit gap ≤ 2 (fast-quality)** | **147–149** | 1.25–1.30 | **0.16–0.32 / ≤ 1.5%** | **0** (5 runs) |
| logit gap ≤ 2.5 | 156.2 | 1.352 | 2.99 / 18.7% | 1 (the code) |
| max-speed's rule for an answer's first 512 tokens, then gap ≤ 2 (`FQ_RELAX_LOOSE_N=512`) | 180.0 | 1.306 | 9.79 / 44.7% | 2 (and 2 of 8 held-out, plus one at 6.2%) |

Two structural rules were built to break this trade-off:

- **A relaxed draft stands only if 2 more drafts are accepted after it** (`FQ_RELAX_RUN=2`, with max-speed's 0.5% floor). One-user chat ran at 98 tok/s, no faster than gap ≤ 2 (fast-quality's own runs: 100–108). So most of max-speed's relaxed accepts are not followed by further accepted drafts. Each is worth about one token, and the speed grows with the number of deviations. That reading is an inference: relaxed accepts were not counted directly.
- **Loose only at an answer's start** (`FQ_RELAX_LOOSE_N=512`): max-speed's chat speed (146 tok/s, 512-token answers). But the drift in the first 512 tokens is enough to make the rest loop under the strict rule (table above).
  - **The switch does hold:** in 4 texts of 3,000 tokens, logged per token, there were 20–61 deviations beyond the cap before token 512 and 1 after it, at token 512 itself. Fast-quality's own control run had 0 anywhere.
  - **The later text gets fast and repetitive on its own:** after the early drift, the model and the drafter agree more.

So at T=0 there is no relaxed-acceptance speed without its damage. Gap ≤ 2 is the loosest rule that stayed clean, on the held-out set as well.

### 5. Pruning error: renormalisation and the batch core

A new harness (below) teacher-forces real model text, 16 sessions of chat, code, long prose and thinking, through the engine in the batch shapes serving uses. It compares every position's top-20 distribution with the same build without pruning.

KL (nats) and harness step time (ms; the top-20 dump slows every run alike):

| Setting | 16 users × 6 rows | 8 × 6 | 4 × 4 | 1 × 8 |
|---|---|---|---|---|
| max-speed pruning | 0.244 / 103 | 0.287 / 67 | 0.203 / 36 | 0.054 / 23 |
| `FQ_RENORM=0` | 0.195 / 103 | 0.199 / 67 | 0.139 / 37 | 0.026 / 23 |
| + adaptive core, threshold 0.7 | 0.141 / 106.5 | — | — | — |
| **+ adaptive core, threshold 0.5 (fast-quality)** | **0.118 / 110** | **0.147 / 69** | **0.119 / 37** | **0.026 / 23** (one session has no batch core: the `FQ_RENORM=0` run) |
| + adaptive core, threshold 0.3 | 0.107 / 112 | 0.144 / 69 | — | — |
| + `OEA=2,24,9` (every row's top 2) | 0.116 / 113 | 0.142 / 69 | 0.121 / 37 | 0.026 / 23 |
| + adaptive core, ranks 2–3 at threshold 0.5 | 0.083 / 125 | — | — | — |
| + `OEA=2` + `FQ_ROW0_K0=3` | 0.104 / 117 | — | — | — |
| no pruning | 0 / 189 | 0 / 125 | 0 / 60 | 0 / 34 |

The adaptive core (`FQ_OEA_ADAPT=K,T`) was written for this work.

- **How it works:** a row's ranks below K join the batch's shared core only when their routing weight is at least T times its top expert's.
- **Against `OEA=2`:** at T = 0.5 it matches `OEA=2`'s quality, 2.5% faster in the harness and about 2% faster on the real API at 16 users (648 against 634 tok/s in same-session runs). At T = 0.3 it beats `OEA=2` on quality at the same speed.

Per kind at 16 users, max-speed → `FQ_RENORM=0 OEA=2`:

| Kind | max-speed | `FQ_RENORM=0 OEA=2` |
|---|---|---|
| chat | 0.374 | 0.161 |
| code | 0.068 | 0.022 |
| long prose | 0.621 | 0.356 |
| thinking | 0.111 | 0.058 |

Not worth it:

- Exact first and last layers: 0.231 at +9%.
- Rank cap 12: no gain, slower.
- Each row's own top 3 in wide steps: 0.164 at +15%.

`FQ_RENORM=0` follows the published evidence on expert skipping (CED-MoE, BASE): kept experts keep their original weights.

### 6. The draft gate: max-speed's gate model was trained for its loose acceptance

A one-user step verifies as many drafts as the gate predicts will survive.

- At T=0 the gate is a fixed survival threshold (`RELAX_THRESH=0.05`) applied to a confidence MLP's predictions.
- At T=1 it is a cost-model threshold on the same MLP.

Max-speed ships `cfmlp_wave3.bin`, trained for its loose relaxed acceptance. Once acceptance is capped, that MLP predicts too much survival, so steps verify drafts that are then rejected. The lossless profile's `cfmlp_cml.bin` was trained for exact acceptance.

| fast-quality with | one user T=0 chat / code tok/s | T=1 chat |
|---|---|---|
| `cfmlp_wave3.bin` (max-speed's) | 100–108 / 219–234 | 88–95 |
| `cfmlp_wave3.bin`, threshold 0.15 | 102–111 / 231 | — |
| **`cfmlp_cml.bin` (lossless profile's), threshold 0.05** | **120–126 / 223–236** | **103–109** |
| `cfmlp_cml.bin`, threshold 0.10 / 0.20 | 120–125 / 117–119 | — |
| `cfmlp_cml.bin`, cost-model gate at T=0 as well | 119–121 / 220–223 | — |
| `cfmlp_wave12.bin` (upstream Wave 12) | 118–123 / 224–232 | — |
| upstream's ratio gate (`--spec-gate ratio`, its row costs, `DRAFT_DYN=2`) with either MLP | 116–119 / 220–243 | — |

The gate never picks a token: verification is exact, and relaxed acceptance is still capped at a logit gap of 2. The long-answer sets stayed clean with the new gate (worst repeated 8-grams 1.1% and 2.7%), and JSON and tool calls under load stayed at 0 of 960.

Upstream's Wave 12 (`bonellisystems`, after this work started) moved its own max-speed the same way: no relaxed acceptance, no expert pruning, `OEA=2,24,9`, and a new gate. Its engine changes were not merged here. Only its gate model and ratio gate were tried, in the table above.

## Trade-offs and options

- **More 16-user throughput:** `MS_SET="FQ_OEA_ADAPT=2,0.7"` gives KL 0.141 at 16 users instead of 0.118, at about half the remaining step-time cost against max-speed.
- **Less pruning error:** `MS_SET="FQ_OEA_ADAPT=2,0.3"` gives 0.107 at about `OEA=2`'s speed. `FQ_OEA_ADAPT=3,0.5` gives 0.083, at about +13% step time at 16 users.
- **Fewer thinking failures still:** `MS_SET="THINK_EXACT=7 THINK_MINK=6 THINK_EXACT_WIDE_MAXR=0"` gave 0 runaways and 1 wrong answer of 256, at lossless thinking speed.
- **Max-speed's 1-user T=0 speed back:** use `PROFILE=max-speed`. The bug fixes stay, but the long-answer loops come back.

## New engine switches (default off unless stated)

| Switch | Effect |
|---|---|
| guard re-seed | always on (`DSGB10_GUARD_SEED=0`: old behaviour, A/B only) |
| exact routing for JSON-mode requests | always on (`DSGB10_EXACT_JSON=0`: old behaviour) |
| wide-router race fix | always on (`DSGB10_FQ_OEA_RACE=1`: old racy read, A/B only) |
| `FQ_RENORM=A` | kept routing weights scaled by (all/kept)^A after re-routing or pruning (1 is the old behaviour, 0 keeps the original weights) |
| `FQ_OEA_ADAPT=K,T` | ranks below K join the batch core when their weight is at least T of the row's top weight (narrow and wide paths) |
| `FQ_ROW0_K0=K` | a session's first row (committed whatever the drafts) keeps its top K, added to the batch core |
| `FQ_THINK_K0=K` | with `THINK_EXACT` bits 2 and 4: `<think>` rows keep their top K instead of being routed exactly |
| `FQ_SESS_ROW0=1` | every session's first row is spared the singleton prune (narrow path) |
| `FQ_EXACT_LAYERS=a,b,…` | listed layers route exactly |
| `FQ_RELAX_DELTA=d` | relaxed accept only if p(top) − p(draft) ≤ d |
| `FQ_RELAX_RUN=k` | a relaxed draft stands only when k more drafts are accepted after it in the same step |
| `FQ_RELAX_COPY=g` | no relaxed accept whose draft and the next g − 1 drafts already occur in the anti-repetition history |
| `FQ_RELAX_LOOSE_N=N` | no gap cap within an answer's first N tokens (with `FQ_REP_KEEP=1`) |
| `FQ_REP_KEEP=1` | the anti-repetition guard keeps its history across run restarts |

Measurement only:

- `EMIT_LOG`, `BSTEP_LOG`, `HIST_DUMP`.
- `TF_NTOP=N` with `TF_TOPDUMP=FILE`: top-N dumps in `--batch-tf`.
- `--batch C@O`: a session's context is golden positions [O, C) at positions 0…

## Test kit (dgx01, `~/ds4/fq/`; results in `~/ds4/logs/fq/<label>/` and `~/ds4/logs/fq-tf/`)

| Script | Purpose |
|---|---|
| `fqtest.sh <label> <profile> "<MS_DROP>" "<MS_SET>" tests…` | restart into a configuration, then run the tests: `speed`, `speedT1`, `t1x`, `c1`, `concjson:N` (tool calls and JSON mode, 16 clients), `nrfjson:N` (JSON asked in the prompt only), `decode:N` (thinking runaways), `degen` / `degen2` (long answers, tuning and held-out sets), `kl` |
| `fq_harness.sh PLAN` | teacher-forced KL sweep; plan lines `label np\|ms sessions rows steps [VAR=value…]`. Golden set: `golden1/` |
| `fq_kl.py REF CAND [META]` | KL, flips and bad tokens per kind |
| `fq_rescore.py FILE.jsonl` | re-score prompt-only JSON answers by their last top-level JSON value |

Label directories behind the tables:

| Profile | Labels |
|---|---|
| fast-quality, final (adaptive core, lossless gate model) | `fqg-final`, `fqg-sp2`, `fqg-ref3`, `fq-cml`, `g-cml-t05` |
| fast-quality, adaptive core with max-speed's gate model | `fq-ad-final`, `fqD`, `fqD-sp2` |
| gate experiments | `g-*`, `fq-cml-dd5` |
| fast-quality with `OEA=2` | `fq-final`, `fq-speed2`, `fq-sp3`, `fqC` |
| earlier candidates | `fqA`, `fqB` |
| max-speed | `ms-rf`, `ms-final`, `ms-sp3`, `ms-t1-3` (and `ms-t1-1`, `ms-t1-2`) |
| lossless | `ll-dec`, `ll-final`, `ll-ref`; and `~/ds4/logs/ab-1204` |
| relaxed-acceptance experiments | `rx-*`, `rr-inf2`, `lz512`, `lz512g`, `fq-gate`, `fq-g3c4`, `fq-g25c4` |
