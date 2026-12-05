# fast-quality: max-speed with its quality bugs fixed, at most of its speed

Work on 2026-12-05 on the four-box ring (dgx01–dgx04), following up `~/Desktop/ANALYSIS.md`.

- **Code:** branch `fast-quality` of the local repo, commits `449ede6` and later, on top of `main`, not pushed.
- **On dgx01:** the same changes are applied as an uncommitted diff in `~/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`, and the engine has been rebuilt from them.
- **To run it:** `~/ds4/ds4 restart fast-quality`, or `PROFILE=fast-quality` in `.env`.

## Result

`fast-quality` is the max-speed profile with three settings changed. Those settings are its only differences from max-speed (start.sh):

| Variable | max-speed | fast-quality |
|---|---|---|
| `DSGB10_RELAX` (relaxed draft acceptance, one user, T ≤ 0.25) | any draft with 0.5% probability | draft logit at most 2 below the top token's |
| `DSGB10_FQ_RENORM` (kept routing weights after pruning) | renormalised to sum to the full top-6 | **0**: kept experts keep their own weights |
| `DSGB10_OEA` (experts every row may use in a batch step) | `1,24,9`: the batch core is every row's top 1 | `2,24,9`: every row's top 2 |

The fixes in the engine apply to every profile, max-speed included: the guard fix and exact JSON routing (section 1), and the wide-router race (section 3).

### Speed

Same build, same benchmark (`tools/bench/bench.py`), T=0 unless marked. Each figure is the mean, across runs on the final build, of every run's median: 2 runs for max-speed, 3 for fast-quality. Lossless is from `.env`'s notes.

| tok/s | lossless | max-speed | fast-quality | fast-quality / max-speed |
|---|---|---|---|---|
| 1 user, chat | 83 | 139 | 103 | 74% |
| 1 user, code | 137 | 245 | 223 | 91% |
| 1 user, chat / code, T=1 (16 requests each) | — | 90 / 193 | 94 / 193 | ≈ 100% |
| 8 users | 288 | 504 | 489 | 97% |
| 16 users | 391 | 677 | 631 | 93% |
| Thinking, per stream, 8 at once | 27–32 | 51.6 | 51.6 | 100% |

**The one place the speed is not kept: one user at T ≤ 0.25, chat (74%) and code (91%).** That cost comes from capping relaxed acceptance. The cap is exactly what stops long answers from looping, and every looser rule tried brought the loops back (section 4).

T=1 is the server's default when a client sends no temperature. It never uses relaxed acceptance, and it measured the same on both profiles: medians of 16 requests from two alternating restarts each. The thinking row is the median, across hard thinking tasks, of each task's own tok/s, at 8 tasks running at once.

### Quality

Columns:

- **max-speed as shipped:** the build before this work.
- **max-speed, fixed build:** max-speed's settings on the final build. The guard and race fixes act on every profile, so they show up in this column as well.
- **fast-quality:** the three setting changes on top of the fixed build.

| Check | lossless | max-speed as shipped | max-speed, fixed build | fast-quality |
|---|---|---|---|---|
| Tool calls and JSON-mode answers, 16 clients, broken | — | 6 of 1,920 (and 1–4 per 960 in earlier runs) | **0 of 1,920** | **0 of 1,920** |
| Thinking probe, failed tasks (runaways + wrong answers) | 3 + 0 of 512 (0.6%) without pruning (lossless, or max-speed without pruning) | 2.6% runaways (ANALYSIS.md) | 12 + 0 of 256 (4.7%) | **6 + 4 of 512 (2.0%)**; p = 0.03 against the fixed build's max-speed |
| Long answers, tuning set (7 × 3,000 tokens): looped texts / worst repeated 8-grams | 0 / 0.0% | same as the fixed build (the fixes don't touch one-user steps) | 3 / 18.7% | **0 / 1.5%** |
| Long answers, held-out set (8 × 3,000 tokens, never used for tuning): looped texts / worst | 0 / 0.6% | — | 2 / 37.0% (plus one at 7.6%) | **0 / 3.1%** |
| Perplexity of its own long answers (tuning set; held-out set) | 1.104; 1.103 | — | 1.537; 1.446 | 1.256; 1.274 |
| Output shift from pruning, teacher-forced, KL against unpruned (16 users; 8; 4; 1 user) | 0 | 0.242 at 16 users, and runs differed by 0.119 between repeats | 0.244; 0.287; 0.203; 0.054 | **0.116; 0.142; 0.121; 0.026** |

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

### 2. Thinking failures: fewer with better pruning, not with the thinking guard

Failed tasks on the probe, as runaways + wrong answers:

| Setting | Failed tasks | Thinking tok/s per stream |
|---|---|---|
| max-speed, fixed build | 12 + 0 of 256 | 51.6 |
| `<think>` rows routed exactly (`THINK_EXACT=7 THINK_MINK=6`) | 0 + 1 of 256 | 32.7, lossless speed |
| `FQ_THINK_K0=3` (`<think>` rows keep their own top 3) with `FQ_RENORM=0` | 4 + 1 of 256 | 45.1 |
| the same with `OEA=2` as well | 2 + 1 of 256 | 44.2 |
| **fast-quality** (`FQ_RENORM=0 OEA=2`, two runs) | **6 + 4 of 512** | **51.6–51.8** |

Wrong answers are a separate count from runaways. Task 186 answers wrong in every one of these runs, with exact routing as well, and runs away on max-speed. Task 217 answers wrong once and runs away on max-speed. So at least 2 of the 4 wrong answers are tasks that max-speed never finishes.

Without pruning (lossless, or max-speed without pruning), the same probe failed 3 of 512, all runaways. fast-quality is between that and max-speed. Exact routing inside `<think>` closes most of the remaining gap, but at lossless thinking speed (see trade-offs).

### 3. Race in the wide router (fixed; commit `d34f742`)

`k_oea_pass2` is a programmatic dependent launch. It read the batch core that `k_oea_pass1` writes without `griddepcontrol.wait`. Every wide step above 32 rows (8 or 16 users with drafts) could see part of the core or none, and its rows then kept little more than their top 2 experts.

Two identical teacher-forced max-speed runs differed by KL 0.119; after the fix they are bit-identical. The average error against unpruned hardly changed (0.24), so the race made results random rather than worse on average.

### 4. Long answers loop: relaxed acceptance steers them into the drafter's style

Relaxed acceptance takes a draft token that is not the model's first choice. It acts on one-user steps at T ≤ 0.25.

In a looping max-speed essay, 175 of 1,089 tokens were such drafts. The median one had 0.2 of the top token's probability, and many replaced confident picks: `alphabet` at 1% over `language` at 99%. The text took on the small drafter's generic, repetitive style and then looped.

The anti-repetition guard (`RELAX_NOREP`) does not prevent this. Its history was also lost on run restarts; fixed behind `FQ_REP_KEEP=1`, but that changed nothing.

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
| **logit gap ≤ 2 (fast-quality)** | **147–149** | 1.25–1.30 | **0.16–0.32 / ≤ 1.5%** | **0** (4 runs) |
| logit gap ≤ 2.5 | 156.2 | 1.352 | 2.99 / 18.7% | 1 (the code) |

The speed of max-speed's rule comes from accepting low-probability drafts, and those are exactly what steer the text. Gap ≤ 2 is the loosest cap that stayed clean, and on the held-out set as well.

### 5. Pruning error: renormalisation and a too-small batch core

A new harness (below) teacher-forces real model text, 16 sessions of chat, code, long prose and thinking, through the engine in the batch shapes serving uses. It compares every position's top-20 distribution with the same build without pruning.

KL (nats) and harness step time (ms; the top-20 dump slows every run alike):

| Setting | 16 users × 6 rows | 8 × 6 | 4 × 4 | 1 × 8 |
|---|---|---|---|---|
| max-speed pruning | 0.244 / 103 | 0.287 / 67 | 0.203 / 36 | 0.054 / 23 |
| `FQ_RENORM=0` | 0.195 / 104 | 0.199 / 67 | 0.139 / 36 | 0.026 / 23 |
| `FQ_RENORM=0 OEA=2,24,9` (fast-quality) | **0.116 / 113** | **0.142 / 69** | **0.121 / 37** | **0.026 / 23** |
| + `FQ_ROW0_K0=3` | 0.104 / 117 | — | — | — |
| + `FQ_SESS_ROW0=1` | — | — | 0.102 / 40 | — |
| no singleton prune (`MOE_PRUNE=0.14,4`) | — | — | — | 0.012 / 29 |
| no pruning | 0 / 189 | 0 / 125 | 0 / 60 | 0 / 34 |

Per kind at 16 users (max-speed → fast-quality):

| Kind | max-speed | fast-quality |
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

## Trade-offs and options

- **More 16-user throughput:** `MS_SET="OEA=1,24,9"` returns to max-speed's batch core: about +5% at 16 users. It keeps `FQ_RENORM=0`, which accounts for about a third of the KL gain at 16 users.
- **Fewer thinking failures still:** `MS_SET="THINK_EXACT=7 THINK_MINK=6 THINK_EXACT_WIDE_MAXR=0"` gave 0 runaways and 1 wrong answer of 256, at lossless thinking speed.
- **Max-speed's 1-user T=0 speed back:** use `PROFILE=max-speed`. The bug fixes stay, but the long-answer loops come back.
- Untested idea: accept a relaxed draft only when it lets at least two more drafts be accepted exactly. This would keep the long runs that give relaxed acceptance its speed while dropping most relaxed tokens.

## New engine switches (default off unless stated)

| Switch | Effect |
|---|---|
| guard re-seed | always on (`DSGB10_GUARD_SEED=0`: old behaviour, A/B only) |
| exact routing for JSON-mode requests | always on (`DSGB10_EXACT_JSON=0`: old behaviour) |
| wide-router race fix | always on (`DSGB10_FQ_OEA_RACE=1`: old racy read, A/B only) |
| `FQ_RENORM=A` | kept routing weights scaled by (all/kept)^A after re-routing or pruning (1 is the old behaviour, 0 keeps the original weights) |
| `FQ_ROW0_K0=K` | a session's first row (committed whatever the drafts) keeps its top K, added to the batch core |
| `FQ_THINK_K0=K` | with `THINK_EXACT` bits 2 and 4: `<think>` rows keep their top K instead of being routed exactly |
| `FQ_SESS_ROW0=1` | every session's first row is spared the singleton prune (narrow path) |
| `FQ_EXACT_LAYERS=a,b,…` | listed layers route exactly |
| `FQ_RELAX_DELTA=d` | relaxed accept only if p(top) − p(draft) ≤ d |
| `FQ_REP_KEEP=1` | the anti-repetition guard keeps its history across run restarts |

Measurement only:

- `EMIT_LOG`, `BSTEP_LOG`, `HIST_DUMP`.
- `TF_NTOP=N` with `TF_TOPDUMP=FILE`: top-N dumps in `--batch-tf`.
- `--batch C@O`: a session's context is golden positions [O, C) at positions 0…

## Test kit (dgx01, `~/ds4/fq/`; results in `~/ds4/logs/fq/<label>/` and `~/ds4/logs/fq-tf/`)

| Script | Purpose |
|---|---|
| `fqtest.sh <label> <profile> "<MS_DROP>" "<MS_SET>" tests…` | restart into a configuration, then run the tests: `speed`, `speedT1`, `c1`, `concjson:N` (tool calls and JSON mode, 16 clients), `nrfjson:N` (JSON asked in the prompt only), `decode:N` (thinking runaways), `degen` / `degen2` (long answers, tuning and held-out sets), `kl` |
| `fq_harness.sh PLAN` | teacher-forced KL sweep; plan lines `label np\|ms sessions rows steps [VAR=value…]`. Golden set: `golden1/` |
| `fq_kl.py REF CAND [META]` | KL, flips and bad tokens per kind |
| `fq_rescore.py FILE.jsonl` | re-score prompt-only JSON answers by their last top-level JSON value |

Label directories behind the tables:

| Profile | Labels |
|---|---|
| fast-quality | `fq-final`, `fq-speed2`, `fqA`, `fqB`, `fqC` (the candidates) |
| max-speed | `ms-rf`, `ms-final` |
| lossless | `ll-final`, `ll-ref`; and `~/ds4/logs/ab-1204` |
