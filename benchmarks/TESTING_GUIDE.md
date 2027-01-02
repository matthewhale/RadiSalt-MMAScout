# Testing guide: what to record for every test

Every test machine reports in the same format, so results can be compared and shown on the
[public page](https://matthewhale.github.io/RadiSalt-MMAScout/).

## The dataset

Everything published goes into one running dataset, rebuilt each time the page is published:
[results.json](https://matthewhale.github.io/RadiSalt-MMAScout/data/results.json),
[results.csv](https://matthewhale.github.io/RadiSalt-MMAScout/data/results.csv) and the
[Hard Gauntlet questions](https://matthewhale.github.io/RadiSalt-MMAScout/data/hard_gauntlet_questions.txt). Each record
names its source file, when it was measured and when it was first published. Records are not deleted: a changed one
keeps its earlier values in `history`.

Frontier and other cloud models belong in it too. Use their published scores for the standard benchmarks rather than
paying to run long tests on them. Run them ourselves only on our own short tests (such as the Hard Gauntlet), and say in
`note` how the answers were collected. Graded answers on our fixed question sets go in
`results/<model>_reference.json` (see `grok5_reference.json`); the page ranks them beside local runs on the same
questions. Finished loop, recheck and helper runs go in `results/techniques/<machine>/`.

## Rules

1. **Measured only.** No mock, simulated, estimated or typed-from-memory numbers. If something was not measured, use
   `null`, never `0`. The one exception is scores published by others: they go only in
   [`results/published_scores.json`](results/published_scores.json), each with the link it was read from, who published
   it and the exact test name. They show as `published`, never as our measurements, and no Better or Worse is worked out
   against them.
2. **Thinking on.** Runs with thinking off or effort `none` are not published.
3. **One change per comparison.** A test and its baseline use the same machine, pack, engine build, questions, seeds and
   settings, except for the one thing being tested. If the pack changes, say exactly which layers differ.
4. **Record failures.** A crashed or unfinished run is a result: set `status` to `partial` or `failed` and explain in
   `note`.
5. **Nothing private.** This repository is public: no model replies, local paths, user names, IP addresses or tokens.

6. **Say what ran.** Every result names the engine, its version, for our own engines the exact build or commit that was
   serving, and whether the model is our own build or a stock one. Read these off the running server, not from memory.
   If it was not recorded, leave it `null`; the page says "not recorded".

## Where results go

One file per machine: `benchmarks/results/<MACHINE>_TESTING_DATA.md`. It may contain any notes you like, plus **one**
`json` block, which is what the page reads. Start from [`TEST_TEMPLATE.md`](TEST_TEMPLATE.md).

Before pushing, run `python tools/check_results.py` and fix every error it reports.

## Fields

### Top of the block

`schema` (2), `hw` (short id such as `strix-halo-128g`), `hwLabel` (GPU and memory as shown on the page), `engine`,
`engine_version` (version or commit), `snapshot_utc`, then three lists: `throughput`, `gauntlet`, `tests`.

### Every record, in all three lists

| Field | Meaning |
| --- | --- |
| `id` | Unique within its list, for example `strix-mmlu100-qwen4-df2-baseline-low` |
| `publish` | `true` only if it follows the rules above |
| `measured` | Date of the run, `YYYY-MM-DD` |
| `engine` | Only if it differs from the top of the block |
| `engine_version` | Upstream version, for example `2.10.1` (top of the block or per record) |
| `engine_build` | Our version and commit that served this run, for example `MMAScout-Strix-Halo v0.10.0 (abc1234)` |
| `origin` | `MMAScout build`, `stock quant in our pack format`, or `stock quant (publisher's file)`; say what we changed |
| `thinking` | `on` or `off` |
| `source` | Name of the result file the numbers came from |

### `throughput`: speed and memory

`label`, `family`, `pack_gib`, `context`, `tps1` and `tps4` (decode tokens per second with 1 and 4 requests),
`prefill_tps`, `load_s`, `vram_mib` (peak), `ram_mib` (peak), `watts`, `drive_read_gib`, `settings` (KV format, speculation, temperature,
anything else that affects speed).

### `gauntlet`: the 8-question Hard Gauntlet

`model`, `provider`, `stage`, `passed` (middle score of the attempts), `total` (8), `attempts` (every score), `checks`
(`q1`..`q8` for the middle attempt), `valid`, `completion_tokens`, `effort`, `temperature`, `max_tokens`.

### `tests`: one entry per individual test

| Field | Meaning |
| --- | --- |
| `stage` | `screen`, `settings` or `full` (see Order of testing) |
| `type` | `precision`, `engine method`, `reasoning effort`, `quality`, `speed`, `memory` or `agent` |
| `suite` | Exact test name, for example `MMLU-Pro fixed 100` |
| `model`, `pack`, `pack_gib` | Model name, pack file name (no folder), size |
| `change` | `baseline`, or what differs from the baseline in plain words |
| `baseline_id` | `id` of the run it is compared with; `null` for a baseline |
| `effort`, `temperature`, `max_tokens`, `seeds` | Run settings |
| `passed`, `n`, `score_pct` | Right answers, questions asked, percentage |
| `per_item` | One `1` or `0` per question, in question order. Needed to judge a difference |
| `by_seed` | Scores for each seed, when there is more than one |
| `tokens`, `seconds`, `tok_s` | Tokens written, time, speed |
| `status`, `note` | `complete`, `partial` or `failed`, and why |

Do not type in differences from the baseline. The page works them out from `baseline_id` and `per_item`: a change is
called **Better** or **Worse** only when the questions gained and lost are unlikely to be chance (sign test, 5%).

## Order of testing

Breadth first: more models and features tell us more than more decimals on one.

1. **Quick screen everything new** (new model, pack, engine or engine feature): under 5 minutes, see below.
2. **Sweep settings** for models that are fast and good enough: temperature and effort, then keep one or two.
3. **Test changes** (precision, engine features, linguistic and math methods) at those settings against the baseline.
4. **Full tests only for what survives:** Hard Gauntlet with three attempts, MMLU-Pro.
5. **Gaps and repeats last.** Do not repeat tests on a setup that was ruled out after its settings were checked.

A screen is one small sample. Use it to decide what to test next, not to rank close models.

## Quick screen (under 5 minutes)

[`quick_screen.py`](quick_screen.py) asks the same questions in the same order every time: the first 32 of
[`question_sets/quick_probe_v1.json`](question_sets/quick_probe_v1.json) (16 MMLU-Pro questions that earlier runs
disagreed on, 8 math and 8 language puzzles with computed answers; `--n 48` asks all of them). It works against any
OpenAI-compatible server and records score, tok/s, peak VRAM, added RAM and drive reads. Install `psutil` for the
memory and drive figures.

```bash
# 1. triage: one setting, every model
python benchmarks/quick_screen.py --machine MYPC --hw "GPU and RAM" --label qwen4-iq3 \
  --model Qwen4-35B-A3B --pack Qwen4-35B-A3B-UD-IQ3_XXS.gguf --pack-gib 26.7 --engine "llama.cpp b13468" \
  --url http://127.0.0.1:8080 --settings low:0.7
python benchmarks/pick_settings.py
# 2. only for setups marked KEEP: the same command again with these added, which appends to the same file
#    --append --settings low:0,low:0.3,low:1.0,medium:0.6,medium:0,high:0.6 --n 16 --time-limit 150
```

Add `--launch "<server command>"` to have the script start and stop the server, which also measures load time and drive
reads while loading.

- **Screen score (0-100):** percent right on the same first 32 questions at the reference setting, effort low and temperature 0.7, 4,096 answer tokens.
  A run stopped by the 5-minute limit is not scored as a percent of the questions it reached. It is marked **needs full 32-question screen** until it finishes those same 32.
  The page also shows **Score × tok/s**: each run's own percent times measured decode tok/s. Click a column to sort.
  Knowledge, math, and language are counted separately for each run. A 32-question screen reaches math-01 through math-08.
- **Pass:** the reference setting finishes the same 32 questions, runs at 40 tok/s or more, and scores within 12 points of the best finished model.
  Otherwise the setup is marked failed, and the page hides its runs by default. Setups never screened stay visible. The
  mark applies to the machine that ran the screen, since speed depends on hardware.
- **Check before failing a slow run:** if the time limit cut the run short and the score is below the line, run the
  reference setting again on all 32 (`--append --settings low:0.7 --time-limit 900`). The fullest run at that setting
  decides.
- **Settings to keep:** `pick_settings.py` names the best one or two. Sweep settings use 16 questions, so confirm a
  narrow winner on all 48 with another `--seed`.
- **Testing a change:** run the change with `--method "<what changed>" --baseline <baseline result file>`, one setting,
  same machine. So few questions only show large effects: `helps` or `hurts` needs a split such as 6 gained and 0 lost.
  `leans` means test it on MMLU-Pro. Check thinking stayed on and replies were not cut off before blaming the method.
- **Unclear result:** rerun the change and the baseline over several temperatures with `--n 16` to see whether it
  behaves differently anywhere, and record every try.

### Methods that can be screened now

| Method | How to switch it on | Notes |
|---|---|---|
| KV cache format | MMAScout engine config, `"kv": "int8"`, `"fp16"`, `"fp8"` or `"nvfp4"` (which ones depends on the model) | Also record context size if VRAM changes what fits. Flash-Next accepts nvfp4, int8, fp16, k8v4 and k8v5. Inkling MX8 accepts nvfp4, fp16, fp8 and int8. Mistral MXFP4 accepts fp8 and int8; bf16 is refused at startup. |
| Linguistic steering vectors | MMAScout engine config, per model: `"control-vector-scaled": "NAME.gguf:1"`, `"control-vector-layer-range": [14, 34]` | Works on models served by the `qwen4exp` code (Qwen4-35B-A3B). Run `:1` and `:-1` |
| Sampling methods | `quick_screen.py --extra '{...}'`, one per run: `min_p`, `top_k`, `typical`, `tfs`, `top_a`, `xtc_probability` + `xtc_threshold`, `dynatemp_min` + `dynatemp_max`, `smoothing_factor`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` | `typical`, `tfs`, `top_a`, `xtc`, dynamic temperature and smoothing need `"more-samplers": "on"` and `top_k` 1..64. Add `"top_k": 20` when the pack does not already sample inside that range, and say so in `--method`. Qwen4 and Flash-Next already sample at top_k 20. Inkling and Mistral MXFP4 do not. A refused request is not a score. |
| Thinking controls | `--extra '{"thinking_temperature": 0.3}'` or `'{"reasoning_budget": 1024}'` | Separate temperature for the thinking block; cap on thinking tokens |
| Script filter | `--extra '{"script_filter": "auto"}'`, `'{"script_filter": "ban-cjk"}'`, or `'{"script_filter": "ban-latin"}'` | Linguistic filter. The pack must contain `tokenizer/vocab.json`, or the filter stays off even if the request is accepted. **`auto`** soft-bans scripts not present in the user turn (CJK, Cyrillic, etc.; not Latin on English prompts). **`ban-cjk`** hard-bans CJK/Hangul. **`ban-latin`** blocks Latin tokens when the **last user turn is not Latin** (e.g. Cyrillic prompts); on **English** MCQ probes it stays **off**, so expect scores near baseline. Screen it anyway on Qwen4 NVFP4 packs for parity; do not expect gain on English-only probes. |
| Other sampling settings | `--extra '{"top_p": 0.8}'` or `'{"frequency_penalty": 0.3, "penalty_last_n": 4096}'` | Screens send `top_p` 0.95 unless `--extra` changes it. A penalty window applies only when a penalty is on. The serve default window is 64. |
| Direction removed (ablation) | Engine config: the steering keys plus `"cvec-mode": "project"` | One run per vector |
| Lossy routing and drafting | Engine config: `"route-prior": 1.5`, `"route-tail-skip": 7`, `"relaxed-drafting": 0.5` | Faster and, by the engine's own warning, less accurate; measure both. Read the server line: the flag name must appear. Flash-Next IQ1_S accepts the routing flags. Relaxed drafting does nothing there while the verify window is 0. Mistral MXFP4 and Inkling MX8 refuse all three flags, mmap-experts, and adapt-swaps at startup. |

- Make vectors with `--method mean`. The default (PCA) gives each layer a random sign, so `:1` and `:-1` mean nothing.
- Vectors come from llama.cpp's `tools/cvector-generator` (used only to make the file; the runs are on our engine),
  fed the sentence pairs of the four axes (formal/casual, direct/indirect, assertive/hedged, main point first/context
  first), each wrapped in the model's chat template. For Qwen4 the generator needs a change: the residual is `l_last`
  with several streams per layer, not `l_out`, so average the streams. Drop layers that come out as NaN.
- Repeat the baseline once on the same engine, so you know how much the score moves by itself.
- Methods that cannot change answers, such as which KV pages are evicted or which drafts are checked, are speed tests,
  not intelligence screens.

Not testable as an answer-quality screen, and why:

| Method | Why |
|---|---|
| Cohesion KV pinning (`feat/cohesion-kv-pinning`) | Chooses which cached pages to keep; not wired into serving and cannot change an answer |
| Linguistic steering bank `.bsteer` (`feat/linguistic-steering`) | Library not wired into serving; its directions are tested through the engine's own control-vector option, without the bank's size cap |
| Shared-KV radix cache and swarm hot-swap | Standalone speed benchmarks; answers do not depend on them |
| Exact speculative decoding (MTP, DSpark) | Same answer distribution by design; a speed test |
| Choice-Point | Tested on three models with no gain beyond noise; dropped |
| Flash-Next IQ1_S speculation | This pack has no draft layer. The server starts with verify window 0, and a window of 4 fails to load |
| Flash-Next steering vectors | The saved vectors are for Qwen4-35B. The Flash-Next GGUF is about 62 GiB on this 64 GB machine, so vectors were not generated |
| Flash-Next lookup drafting | The server accepts `suffix-draft` 0, but this IQ1_S pack starts with verify window 0, so no drafts are checked |
| Flash-Next CPU-resident experts | The engine refuses the load: the resident complement plus its 8 GiB headroom does not fit in free RAM |
| Mistral MXFP4 engine flags | `route-prior`, `route-tail-skip`, `relaxed-drafting`, `mmap-experts`, `adapt-swaps`, `suffix-draft`, and `kv` bf16 are refused at startup |
| Inkling MX8 engine flags | `route-prior`, `route-tail-skip`, `relaxed-drafting`, `mmap-experts`, and `adapt-swaps` are refused at startup. `spec` 0 and `suffix-draft` 0 are accepted |
| Basalt `mmap-experts` on 5060 Ti build | Server line shows `unknown argument: --mmap-experts` for Flash-Next, Mistral MXFP4 and Inkling MX8; record in `engine_gaps.json`, not as a score |
| Looped depth (Dory 2.0, Qwen4 loop adapters) | Dory 2.0 can run its middle block 1 to 4 times. This machine has no Dory file, and MMAScout-Nvidia has no Dory path. A Qwen4 loop adapter is a separate trained file. Inkling 2 Mini on MMAScout-Nvidia was screened with `--loop-count` 1 to 4 and speculation off. Loop 3 scored 14/21 at 73.2 tok/s and finished its answers. Loops 1, 2, and 4 scored 0, and every reached answer hit the 4,096-token cap: loop 1 0/11 at 139.3 tok/s, loop 2 0/8 at 98.5 tok/s, loop 4 0/5 at 62.0 tok/s. A count other than the pack's 3 turns the drafter off, because the drafter reads visits 5, 23, and 41. Loop 3 with the drafter on is not screened yet. |
| Skip attention layers | MMAScout-Nvidia has no switch that turns attention off. Inkling has 20 sliding-window layers and 4 full-attention layers. Muse Glimmer has 39 sliding-window layers and 13 global layers. A screen needs a flag that skips window layers, long-range layers, or both, and leaves the MLP in place. |
| Muse Glimmer 1.5 NVFP4 on this 5060 Ti | The 17.98 GiB pack does not fit. With the drafter off, context 1024 and no VRAM reserve, the planner counted 17,160 MiB of weights and 15,172 MiB free. A shorter context cannot load it. The model guide says this pack wants two 16 GB cards. |

On RTX 5060 Ti, treat **QFN IQ1_S 1L** the same as **2L** for method screens: `low:0.7`, **300 s** time limit, **`--load-timeout 900`**, paired against `qfn-iq1s-1l.json`. In the serve config set **`resident-budget-gib`: 19** on Flash-Next labels so expert pinning does not OOM on 64 GiB RAM (the engine suggests this when load fails). Expect about **7–9 probe questions** per 300 s screen at **~45–55 tok/s** and **tens of GiB NVMe read** (many experts stream from SSD). The **2L** bookend without that cap reached **~11 questions** at **~62 tok/s** in the same wall time. For **Inkling** and **Muse** UD-Q4_K_XL via **llama.cpp**, run the core sampling list (`min_p`, presence, `top_k`, tail-free, frequency, script auto) with a **360 s** limit; skip engine-only flags. Pass tail-free / XTC / dynatemp in the request `--extra` JSON only — `math_queue.samplers_on` must not patch a missing Basalt `screen_*.json` (llama serves without one). Call `release_port()` before each screen when the **launch command** changes; do not restart llama between methods on the same GGUF. Run one `method_queue_llama_chain.py` at a time on **18086**. Engine-only methods (thinking budget, steering, KV flags) are not screened on llama packs; use `method_queue_llama_basics.py` and `method_queue_llama_extended.py`. Do not start another large Basalt load while a Flash screen is running. **Mistral IQ2 2L** packs (~36–38 GiB) use **`--load-timeout 2400`** on first baseline; if the server never becomes ready, record why in `engine_gaps.json` instead of scoring.

Result files go in `benchmarks/results/quick_screen/<MACHINE>/`; commit them with your testing file. Replies stay in
your temp folder and are not published.

## Standard tests

Run these for every model and pack, so machines can be compared.

### 1. Speed

Decode speed with 1 and 4 requests, prefill speed, load time and peak memory. Put them in `throughput`.

### 2. Hard Gauntlet

Prompt and grader: [`run_frontier_gauntlet.py`](run_frontier_gauntlet.py). Effort high, temperature 0.6, up to 48,000
answer tokens, three attempts with seeds 42, 43 and 44. Grade the first complete JSON object in the reply. A reply cut
off by the token limit with no answer is unscored, not zero.

### 3. MMLU-Pro fixed 100

The first 100 ids in [`question_sets/mmlu_pro_fixed_300.json`](question_sets/mmlu_pro_fixed_300.json), from the
`TIGER-Lab/MMLU-Pro` test split, in that order. Use all 300 when a small difference matters.

- Prompt: the question, a blank line, the options as `A) ...` one per line, a blank line, then
  `Think it through, then end with one line: ANSWER: <letter>`
- Effort low, temperature 0.7, 8,192 answer tokens (16,384 above low), seed `900 + index` (index starts at 0).
- Count the last `ANSWER: <letter>` or `\boxed{<letter>}` in the reply. No letter counts as wrong.

### 4. Testing a change

For a new engine method or a precision change, run a baseline and the change with standard test 3, and add test 2 if
there is time. Both go in `tests`, the change pointing at the baseline through `baseline_id`.

## How big a difference is real

Run the baseline a second time with nothing changed (`--method "Repeat of the baseline (run-to-run noise)"`). On Qwen4
(RTX 5060 Ti, temperature 0.7) the repeat flipped 7 of 32 answers (+4 / -3) and its tok/s differed by 9%. Treat
differences of that size as nothing. To claim a speed gain under about 15%, run both arms again.

With the engine's reproducible mode on (`"reproducible": true` in the model config), two identical Qwen4 screens matched on all 32 answers (23/32 both times), against 26/32 for the ordinary baseline. Use that mode when a paired screen has to tell a real change from those flips.

Some runs also stall: several requests fall under 150 tok/s on Qwen4, which normally decodes near 250 tok/s, and the average speed drops even though draft acceptance stays near 69%. If a speed figure disagrees with a rerun by more than 15%, check the per-request speeds in the server log before trusting either number.

## Ideas, new features and new architectures

Every idea for making a model smarter, faster or smaller goes in the log: one file each,
`benchmarks/ideas/<id>.json`, read as [`docs/IDEA_LOG.md`](../docs/IDEA_LOG.md). Its fields are `title`, `goal`
(`smarter`, `faster`, `smaller`), `kind`, `what`, `state`, `where` (chips and models measured), `outcome` (measured
numbers only), `evidence`, and when they apply `branch`, `next` and `match` (pattern for its quick-screen `--method`
names). Set `checked` to `false` when a figure has no saved result file. `state` is `idea`, `built, not measured`, `testing`, `works`, `mixed`, `ruled out`, `not testable` or
`mainlined`.

1. **Look before you try.** Do not re-run an idea that is ruled out on the same chip and model unless something material
   changed; write what changed in its file.
2. **Log the idea when you have it**, as `idea`, even if nobody will try it soon.
3. **One branch per code change:** `feat/<id>` from the latest `main` of this repository. If another machine already
   pushed that branch, pull it and build on it. Never force-push.
4. **Off by default.** Put the change behind a flag or request setting, so one build measures with and without it.
5. **Measure it** the same way as everything else: against the same build with it off,
   `quick_screen.py ... --idea <id> --method "<what changed>" --baseline <result with it off>`, then the settings check
   and longer tests before judging it.
6. **Write down what happened** in the idea's file, including failures, and keep the branch. A quick screen alone does
   not rule anything out.
7. **Push the branch.** Push result and idea files to `main`. Never merge engine code into `main`.

**A new architecture or model family follows the same protocol.** Start with the ideas marked `works`, then `mixed` and
untried ones. An idea ruled out elsewhere is tried last, and only with a reason it could differ here.

**A result holds only for the chip, model and engine it was measured on.** NVIDIA and AMD chips, and different
generations of each, differ in which math is fast and exact, and models react differently. Never copy a verdict across.

### Mainlining (RTX 5060 Ti machine only)

Only the 5060 Ti machine merges features into `main`, and only after the owner says yes. For each candidate it shows
the chips and models where it helped and where it did not, then: run the longer tests there, merge
`feat/<short-name>`, keep it off by default, turn it on only for the chips and models where it was measured to help,
and set its `state` to `mainlined` (or `ruled out`, with the reason in `outcome`).

## Copy and paste to a testing agent

### Strix Halo

```text
Pull the latest main of github.com/matthewhale/RadiSalt-MMAScout and read benchmarks/TESTING_GUIDE.md.
Use our own engine (MMAScout-Strix-Halo on Radiance) for every run, not llama.cpp or a stock server.
First, for every result already in benchmarks/results/STRIX_HALO_TESTING_DATA.md, add engine_build (our version and
commit hash that served it, from your logs) and origin (our build or stock, and what we changed). Where you cannot tell,
use null. Do not guess from the newest version.
Then run benchmarks/quick_screen.py on every pack and every switchable method, against your running server:
  python benchmarks/quick_screen.py --machine STRIXHALO --hw "AMD Strix Halo 128 GB" --label <name> --model <family>
    --pack <pack file name> --pack-gib <size> --engine "Radiance HIP" --engine-version "2.10.1, MMAScout-Strix-Halo <version> (<commit>)"
    --origin mmascout|stock-converted|stock --url http://127.0.0.1:<port> --settings low:0.7
Thinking on: thought_on in each result should equal n. If it does not, add
--extra with chat_template_kwargs enable_thinking true. Record speed with thinking on, so it can be published.
Run benchmarks/pick_settings.py, sweep settings only for setups marked KEEP, then the longer tests for those.
Test a method with --method "<what changed>" --baseline <its baseline result file>.
Only measured numbers; keep failed runs, marked as failed. Run python tools/check_results.py, fix every error,
commit only your result files and push to main.
```

### GTX 1080 Ti

```text
Pull the latest main of github.com/matthewhale/RadiSalt-MMAScout and read benchmarks/TESTING_GUIDE.md.
Use our own engine, MMAScout-Nvidia-Pascal (mmascout_pascal_serve.exe, branch pascal-sm61-serve). Do not use
llama.cpp in its place. If our engine cannot run something, record that and why.
Build it:
  git fetch origin pascal-sm61-serve
  git worktree add --detach ../RadiSalt-pascal-build origin/pascal-sm61-serve
  powershell -ExecutionPolicy Bypass -File ../RadiSalt-pascal-build/packages/pascal-1080ti/build_and_test_1080ti.ps1
It reads Qwen4-35B-A3B NVFP4 packs without MXFP8 layers. Screen it (one command, use full paths in --launch):
  python benchmarks/quick_screen.py --machine PASCAL1080TI --hw "GTX 1080 Ti 11 GB" --label qwen4-nvfp4
    --model Qwen4-35B-A3B --pack Qwen4-35B-A3B-NVFP4-MMAScout.basalt --pack-gib 32.0
    --engine "MMAScout-Nvidia-Pascal" --engine-version "pascal-sm61-serve <commit hash you built>" --origin mmascout
    --launch "<exe> --model <pack> --port 8097 --kv-pages 1024 --vram-reserve 512" --url http://127.0.0.1:8097
    --settings default:0.7 --time-limit 3600
This takes far longer than 5 minutes on this card (about 18 tok/s). The server has no effort setting and no seed,
so effort is "default". Then, with the same command:
  1. temperatures: --append --settings default:0,default:0.3,default:1.0 --n 16
  2. MTP off: --label qwen4-nvfp4-nomtp --method "MTP off" --baseline <the qwen4-nvfp4.json result>, and add
     --no-mtp inside --launch
  3. python benchmarks/pick_settings.py --machine PASCAL1080TI --min-tps 10
Longer tests only for setups marked KEEP. Only measured numbers; keep failed runs, marked as failed.
Before trying anything, read docs/IDEA_LOG.md. Log new ideas in benchmarks/ideas/, put code changes on feat/<id>
branches, pass --idea <id>, write down what happened, and never merge engine code into main.
Run python tools/check_results.py, fix every error, commit only your result files and push to main.
```
