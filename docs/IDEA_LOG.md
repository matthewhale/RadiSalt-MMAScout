# Idea log: what has been tried to make models smarter, faster or smaller

Written by `tools/idea_log.py` from `benchmarks/ideas/` and the saved quick screens; do not edit. Check here before trying something. A result holds only for the chip, model and engine it names.

The screen tables are built from saved runs. The result text of each idea was compiled from project notes and published upstream documents and has not all been audited; † marks entries whose figures could not be matched to a saved result. Re-measure those before relying on them.

[Works](#works): 23 · [Being tested](#being-tested): 6 · [Mixed](#mixed): 27 · [Not tried yet](#not-tried-yet): 21 · [Built but not measured](#built-but-not-measured): 14 · [Ruled out](#ruled-out): 9 · [Cannot be tested](#cannot-be-tested): 1

## Candidates for mainline

From quick screens: clearly better answers, or 15% faster without losing more than one question. The same settings run twice on Qwen4 differed by 9% in speed and 7 of 32 answers. Each still needs the longer tests and the owner's go-ahead.

None yet.

## Works

Measured gain, on the chip and model named. Test it first on a new architecture.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Swap experts by observed use** (`adaptive-expert-swaps`) | faster | Move frequently routed experts into VRAM while serving. | Published upstream: RTX 5080 16 GB, EXL3 pack | Hit rate 83.3% gave 161 tok/s; default 96 swaps 92.7% and 200; 256 swaps 93.1% and 208. |
| **CPU computes the cold experts** (`cpu-tail-experts`) | faster | Run host-resident experts on the CPU in parallel with the GPU instead of copying them over. | Published upstream: two Radeon R9700 + Ryzen 9950X, Flash-Next int8 | Mean decode 99.9 to 125.1 tok/s over 9 runs; prefill unchanged. Expected to hurt on unified memory (not measured). |
| **Block drafter with verify (DFlash2 / MTP)** (`draft-and-verify`) | faster | A small drafter proposes a block of tokens and the full model checks them in one pass. | Published upstream: RTX 5090, Qwen4-35B-A3B; RTX 5090 + 5060 Ti, Qwen Flash-Next | Qwen4: 313 tok/s without drafter; 369 prose, 445 conversation, 1,080 structured with it. Flash-Next IQ3_XXS: 183.9 to 319.8 tok/s with bit-identical greedy output. |
| **Speculative decoding for sampled requests** (`exact-sampled-speculation`) | faster | Verify drafts under sampling so replies still follow the model's own distribution. | Published upstream: Qwen3.8-27B | Total-variation distance 0.001 to 0.003 from the true distribution, which is at sampling-noise level. |
| **Put the shared instructions first** (`identical-charter-first`) | faster | Order prompts so every agent starts with byte-identical text and unique text comes last. | RTX 5060 Ti, Qwen4-35B-A3B | 9,931 of 9,957 tokens were reused; 1.23 s vs 1.6 s cold. |
| **Int8 activations into projections and experts** (`int8-activations`) | faster | Feed int8 activations to the matrix kernels instead of higher precision. | Published upstream: RTX 5090 + 5060 Ti, Flash-Next (quality only) | KLD change within noise for experts, shared expert and attention projections; the head change adds 0.1% of KLD. |
| **Parallel slots with prefix reuse** (`parallel-slots-prefix-reuse`) † | faster | Serve several agents at once while reusing their common prompt prefix. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 KV | 4/8/16/32 slots: aggregate decode 340/343/433/493 tok/s, per agent 109.5 down to 15.5, prefix hit 99.5-99.6%, TTFT 0.97 to 5.22 s. |
| **Keep every expert in VRAM** (`resident-experts`) † | faster | Choose a pack small enough that no expert streams from RAM. | RTX 5060 Ti, Inkling-2-Mini | Fully resident GSQ packs ran 93.4 and 84.4 tok/s; packs with experts in RAM ran 79.3, 68.0 and 51.9 tok/s. The packs also differ in format. |
| **Tune the number of drafted tokens** (`short-draft-depth`) | faster | Set the MTP draft depth per model instead of leaving it on auto. | Published upstream: one Radeon R9700, Qwen4-35B-A3B IQ4R-V4 | Depth 0/2/3/4/5 gave 138/215/204/192/173 tok/s; depth 2 was best. |
| **Two-stage output head during verify** (`two-stage-verify-head`) | faster | Screen the output head with a few bits and score only rows that could reach the top candidates exactly. | Published upstream: Flash-Next NVFP4 (RTX 5090 + 5060 Ti setup) | 350 us vs 439 us per verify window with provably identical results; the approximate variant for another head format adds 0.0022 KLD. |
| **Tensor parallel across three or four cards** (`multi-gpu-tensor-parallel`) | faster, smaller | Split attention heads across cards even when the counts do not divide evenly. | Published upstream: Radeon R9700 x3, Flash-Next | 1/4/8 streams: 191/309/353 tok/s on three ranks vs 177/308/377 on two; long-context per stream 42.7 vs 33.8. |
| **6-bit dense projections** (`six-bit-dense`) | faster, smaller | Store attention and shared-expert weights at 6 bits instead of 8. | Published upstream: RTX 5090 + 5060 Ti, Flash-Next | Decode +5.6% to +10.2% and prefill about +1%, at about 0.0059 higher KLD. |
| **Bring the engine ideas to Strix Halo** (`strix-halo-port`) | faster, smaller | Run quantized MoE models in the HIP engine on unified memory. | Strix Halo, Qwen4-35B-A3B | W4NL-I8 ran 39.95/131.36 tok/s without a draft head and passed 8/8 on the gauntlet; a drafted BF16 build ran 184.33/443.4 tok/s with 6/8. |
| **Keep the model's n-gram table off the GPU** (`disk-ngram-table`) | smaller | Hold Flash-Next's large n-gram memory table in RAM or on disk. | Strix Halo, Qwen Flash-Next I4I8 | Loads with a 47.68 GiB table on disk; 23.74 tok/s on one slot and 77.89 on four. No in-memory comparison. |
| **Stream KV from host RAM** (`kv-streaming-ring`) | smaller | Keep only a ring of recent KV blocks in VRAM and fetch selected older blocks from RAM. | Published upstream: Radeon (HIP engine) | At 64k history a 24,576-cell ring ran 37.9 tok/s and an 8,192 ring 37.1 with 75% more misses; below about 24,576 the misses cost more than the VRAM saved. |
| **4-bit (NVFP4) KV cache** (`nvfp4-kv-cache`) | smaller | Store attention keys and values in NVFP4. | RTX 5060 Ti, Qwen4-35B-A3B | At 262k context: 145.6k tokens per GiB of KV vs 87.4k for the int8 layout, decoding 98-215 tok/s on 3 items. |
| **k8v5 KV (5-bit values)** (`rotated-8x5-kv`) | smaller | Rotated 8-bit keys with 5-bit values. | Published upstream: RTX 5090, Flash-Next NVFP4; local screen queued | 928 vs 1,056 bytes per cell with quality equal to int8 (KLD +0.0007, within noise); structured decode 457 vs 484 tok/s. |
| **Stream experts from RAM and NVMe** (`three-tier-expert-streaming`) | smaller | Hold hot experts in VRAM and fetch the rest from RAM or disk so oversized models run. | RTX 5060 Ti + 64 GB, DeepSeek V4.1 Flash 552B; Strix Halo, 422B | Runs but slowly: 475.67 GiB pack 1.5/0.93/0.63 tok/s (3/3 correct), 256.74 GiB pack 2.1 tok/s (GSM 15/16, HE 16/16), Strix 422B 0.073 tok/s. |
| **GPTQ 4-bit experts with int8 trunk** (`trained-4bit-expert-container`) | smaller, faster | Build 4-bit non-linear expert weights with GPTQ, int8 trunk and head, and finer activation scales. | Published upstream: two Radeon R9700, Qwen Flash-Next | Mean KL fell step by step from 0.1357 (round-to-nearest int4) to 0.0789; decode cost +0.3% and prefill -1.5% against the earlier 4-bit build. |
| **Extend context past one million tokens** (`context-extension-yarn`) | smarter | Use native long context and static YaRN scaling to reach megacontext. | RTX 5060 Ti, Qwen4-35B-A3B | Needle tests passed from 256K to 980K natively and at 1.10M and 1.25M with YaRN (about 14.6 GiB, 28-137 tok/s); 1.5M was rejected. Needle recall only. |
| **Think longer** (`reasoning-effort`) | smarter | Raise the reasoning effort level. | RTX 5060 Ti; Inkling-2-Mini, Qwen4 | Inkling MMLU-Pro 100: low 77%, medium 81%, high 82%, max 82% (711 to 4,088 tokens per question). Qwen4 xhigh gave no gain over high (98.2 vs 99.0) at twice the time. |
| **Per-tensor bit allocation (GSQ-RCO)** (`per-tensor-bit-allocation`) † | smarter, smaller | Give each tensor its own low-bit type under one size budget. | Published upstream: Flash-Next; local RTX 5060 Ti, Inkling-2-Mini (speed only) | At 39.97 GiB of experts, KLD 0.2405 for GSQ-RCO vs 0.4560 for a matched-allocation imatrix encode. Locally GSQ IQ3_XXS ran 93.4 tok/s vs 79.3 for the other IQ3_XXS pack, and fit fully in VRAM. |
| **Rotated grid quantization (IQR)** (`rotated-grid-quantization`) | smarter, smaller | Quantize rotated weights onto grids calibrated with GPTQ. | Published upstream: Radeon R9700, Qwen3.8-27B | Lower KL than same-size GGUF packs (e.g. 0.00092 vs 0.00129 near 7 bits); IQ8R KL 0.00039 vs block fp8 0.00363 at 47.9 vs 48.7 ms per step. |

## Being tested

Screens running or queued.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Int8 KV instead of fp8 for Mistral** (`int8-kv-over-fp8`) | faster | Use int8 KV in place of the model's fp8 KV. | RTX 5060 Ti, Mistral-5-Nano (32-question screen) | One partial screen: 16/19 (+2/-1) and about 12% faster, which is close to run-to-run noise; not confirmed. Quick screens: 1, listed below. Next: repeat both arms before believing the speed gain. |
| **Bias or skip routing to cold experts** (`lossy-expert-routing`) † | faster | Favour experts already in VRAM or drop low-weight ones that would need copying. | Published upstream: Flash-Next (RTX 5090 + 5060 Ti) and EXL3 (RTX 5080); local screen queued | EXL3 conv/struct/prose: 108/172/109 tok/s off, 118/191/118 tail-skip, 136/392/138 route-prior. Flash-Next NVFP4: 281.6 to 289 tok/s with KLD 0.061 to 0.224; on IQ3_S it got slower (341 to 314). |
| **Remove a steering direction** (`direction-ablation`) | smarter | Project a direction out of the hidden state instead of adding it. | RTX 5060 Ti, Qwen4 (queued) | No recorded measurement. |
| **Dynamic temperature and quadratic smoothing** (`dynamic-temperature-smoothing`) | smarter | Vary temperature with model uncertainty or reshape the probability curve. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32) | Dynamic temperature 0.3-1.1: 25/32 (+2/-3, 13% slower). Quadratic smoothing 0.25: 28/32 (+4/-2, 11% slower). Neither is beyond noise. Quick screens: 2, listed below. Next: confirm smoothing on 48 questions with a new seed. |
| **Repetition, presence and frequency penalties** (`repetition-penalties`) | smarter | Penalise tokens already used, which may stop reasoning loops. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32); GTX 1080 Ti, Ornith-9B on llama.cpp | Frequency 0.3: 30/32 (+5/-1, 37% slower). Presence 0.5: 27/32 (+3/-2). Repetition 1.05: 21/32 (+2/-7, leans worse). On the 1080 Ti, one 8-question run: 4/8 with presence penalty vs 2/8 without. Quick screens: 3, listed below. Next: confirm frequency 0.3 on 48 questions with a new seed, find why it decodes slower, and keep repetition (multiplicative) penalties off or narrow: they hit digits and repeated answer words. |
| **Steering vectors for tone and certainty** (`steering-vectors`), branch `feat/linguistic-steering` | smarter | Add difference-of-means vectors (formality, directness, certainty, focus) to middle layers. | RTX 5060 Ti, Qwen4-35B-A3B | Formal direction, layers 14-34: strength 1 and 0.5 break the model (looping legal prose); 0.25 gave 4/8 (+1/-3); 0.12 gave 5/8 (+0/-1). All four directions are being screened at 0.12. Earlier runs with the generator's default method were discarded: each layer had a random sign. Quick screens: 5, listed below. Next: use strength 0.12 or less; a cap relative to the hidden state's size (see steering-size-cap) would let strength be set safely per layer. |

## Mixed

Helps in one way and costs in another, or the gain is within noise.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Narrower drafter candidate shortlist** (`draft-shortlist-width`) | faster | Change how many top candidates the block drafter considers (4, 8 or 16). | RTX 5060 Ti, Qwen4-35B-A3B, 1M context | All widths scored 4/4; one width run logged 350 tok/s with 90% of drafts kept over 714 tokens. No clear gain; width 8 was kept. |
| **Run 4-bit MoE on GTX 10-series** (`pascal-port`) †, branch `pascal-sm61-serve` | faster | Port the engine to Pascal GPUs with kernels that need no tensor cores. | GTX 1080 Ti, Qwen4-35B-A3B NVFP4 | 18.27 tok/s at 128K vs 60-66 for llama.cpp with drafting; 15/16 local tasks but 1/8 on the hard set with thinking off. A kernel-only bench on a 5060 Ti showed 0.588 to 0.404 ms. Next: quick screen on the 1080 Ti with thinking on. |
| **Keep likely drafts under sampling** (`relaxed-drafting`) | faster | Under sampling, accept a draft whose target probability is above a threshold even if the model's own draw differs (lossy). | Published upstream: RTX 5090 + 5060 Ti, Flash-Next; local screen queued | IQ3_XXS at temperature 1.0: 332.5 tok/s exact vs 366.9 at P=0.5 (+10.3%). IQ3_S GSM8K was 0.947 exact vs 0.973 relaxed; output distribution changes. Next: local screen for speed and answers. |
| **Drafter chooses which experts to fetch** (`scout-expert-selection`) † | faster | The low-bit draft pass records which MoE experts are needed so only those are read from slow storage. | RTX 5060 Ti; OLMoE-1B-7B, Granite-1B-A400M, Qwen4 geometry | OLMoE: 356 vs 12,885 MB read per token (36.2x less); GSM8K-8 was 4/8 BF16, 2/8 drafter alone, 4/8 verified. Throughput (0.6 to 247 tok/s by VRAM share) is from a synthetic component bench with random routing and zero inputs. |
| **Stride and exponential draft jumps** (`stride-draft-jump`) | faster | Draft every Nth or exponentially spaced position first, then fill the gaps ('lightning' drafting). | RTX 5060 Ti, Qwen4-35B-A3B | Math set 252 tok/s contiguous vs 268-269 with stride, but knowledge fell from 9/10 to 8/10; a later comparison showed 198-200 vs 200 tok/s. An earlier '80% faster' figure was one short sample and was retracted. |
| **Cap thinking or output tokens** (`thinking-token-budget`) | faster | Limit how long the model may reason. | RTX 5060 Ti, Qwen4; GTX 1080 Ti, Ornith-9B and Qwen4 on llama.cpp | AIME 2026: 11/30 with a 4,096 cap vs 29/30 with 131,072 (temperature also changed). On 1080 Ti, Ornith scored 2/8 at a 3k budget vs 4/8 at 10k; a Qwen4 bookend pack scored 2/8 at both. Quick screens: 1, listed below. Next: a 1,024-token budget changed little at low effort (26/32, +2/-2); test it at high effort, where thinking is long enough to be cut. |
| **One binary for all GPU generations** (`universal-single-binary`) | faster | A single build with runtime kernel dispatch and a native GGUF loader. | RTX 5060 Ti, Mistral-5-Nano IQ2_XS | Built and working, but 72.2/154.0 tok/s vs 95.0/204.0 for the dedicated build. |
| **Native 4-bit float vs 2-bit GGUF weights** (`native-fp4-vs-low-bit`) | faster, smaller | Compare the model's native 4-bit format with a much smaller 2-bit pack plus bookends. | RTX 5060 Ti, Mistral-5-Nano | MXFP4 55.15 GiB, 29.3/100.9 tok/s, GSM 49/50, HE 50/50; IQ2_XXS with 2 layers 35.83 GiB, 86.9/206.3 tok/s, 48/50 and 49/50. The 2-bit pack was faster and smaller for one item lost on each set. |
| **Low-bit drafter checked by full precision** (`scout-lookup-verify`) † | faster, smaller | A 3-4 bit copy in VRAM drafts tokens and exact BF16 weights held in RAM or NVMe verify them. | RTX 5060 Ti; SmolLM2-135M, Qwen2.5-0.5B, Granite-1B-A400M, OLMoE-1B-7B (few prompts) | Draft acceptance with FP4/INT4 was 65.1% to 89.4% (3.4 to 6.4 tokens per pass). Speed figures come from component benchmarks with assumed draft rates; no end-to-end engine exists. Closely overlaps published work (QuantSpec, SubSpec). |
| **k8v4 KV (8-bit keys, 4-bit values)** (`rotated-8x4-kv`) | smaller | Rotate and store keys at 8 bits and values at 4 bits. | Published upstream: RTX 5090, Flash-Next; local screen queued | 816 vs 1,056 bytes per cell for int8, but measurably worse (KLD +0.0056, top-1 -0.20 points). One Strix Halo model rejected the format for its head shape. |
| **Read experts bypassing the file cache** (`unbuffered-expert-refill`) † | smaller | Use unbuffered disk reads so the operating system does not cache expert data. | RTX 5060 Ti, Mistral-5-Nano | File cache fell from 5.6 to 0.1 GiB but decode fell from 50.9 to 42.2 tok/s on the first item; opt-in only. |
| **Custom 4-bit KV attention kernel** (`nvfp4-kv-gemv-hybrid`) † | smaller, faster | Hybrid attention reading NVFP4 KV with a custom matrix-vector kernel. | RTX 5060 Ti, Muse-Glimmer-1.5-30B | Same quality as BF16 KV (GSM 8/8, HE 8/8); TTFT 521 to 500 ms, decode 15.8 to 14.5 tok/s, same 14.44 GiB peak. |
| **1-3 bit weights to fit memory** (`very-low-bit-weights`) | smaller, faster | Shrink weights far below 4 bits so more of the model fits in VRAM. | RTX 5060 Ti, Qwen4-35B-A3B | Smaller but weaker: hard 8-item set 8/8 NVFP4, 7/8 IQ3_XXS, 2/8 IQ1_S; grader scores 99.0/99.6/97.5 (35.19 GiB) vs 88.8/93.3/77.4 for IQ1_S (24.21 GiB), both with bookends. |
| **Retry loops around a small model** (`agent-loops`) | smarter | Let the model iterate with tools and tests instead of answering once. | RTX 5060 Ti, custom coding-agent harness | 0 of 113 tasks passed at 40-80 steps, none at 250 steps (best 10/14 tests), 0/90 one-shot. Harness is custom and not comparable to published scores. |
| **Run several bots and pick the best** (`best-of-n-bots`) | smarter | Generate the same task with multiple parallel agents sharing a prefix. | RTX 5060 Ti, Qwen4 | Peak 672.6 tok/s aggregate; 1 vs 4 bots over 6 prompts went both ways (one prompt 36 to 100, another 95 to 57). |
| **High-precision first and last layers** (`bookend-layers`) | smarter | Store a few layers at each end of a low-bit model in a higher precision. | RTX 5060 Ti; Qwen4-35B-A3B, Qwen Flash-Next, NemoChonk | Qwen4 IQ1_S with 0 to 4 layers per end: GSM 47-49/50 and HumanEval 46-49/50 with no trend; NemoChonk went 40 to 39/50 GSM and 30 to 33/50 HumanEval. No clear gain, and the pack compared also changed calibration. |
| **Calibrated 4-bit weights with error feedback** (`calibrated-nvfp4`) | smarter | Re-quantize NVFP4 weights using calibration and error feedback instead of plain rounding. | Published upstream: RTX 5090, Qwen4; local RTX 5060 Ti, Qwen4 | Upstream KLD fell by 0.0225 and top-1 rose 0.99 points. Locally, calibrated NVFP4 with MXFP8 scored 84.7% vs 83.7% on 300 MMLU-Pro items at 212.9 vs 219.6 tok/s. |
| **Quantization-aware distilled checkpoint** (`distilled-quant-checkpoint`) | smarter | Use a checkpoint distilled with quantization in mind instead of converting the original. | Published upstream: Flash-Next | Perplexity improved (3.1516 vs 3.3076) but KLD to the BF16 model was worse (0.0833 vs 0.0628) and top-1 90.49% vs 91.55%. |
| **5-bit expert down projections** (`five-bit-down-projections`) | smarter | Give only the expert down projections one extra bit. | Published upstream: two Radeon R9700, Qwen Flash-Next | Mean KL improved 0.0789 to 0.0717 but decode cost +4% and prefill -19%, so it is not served. |
| **Find one best temperature** (`global-temperature-tuning`) | smarter | Sweep temperature from 0.5 to 1.25. | RTX 5060 Ti, Qwen4 and Flash-Next | Qwen4 AIME25 without thinking ranged 5-13/30 with no clear trend; grid totals 29-32/36 (best at 1.0), speed unaffected; Flash-Next 47/64 across 16 settings. |
| **Higher-precision KV for quality** (`higher-precision-kv`) | smarter | Raise KV precision to int8, fp8 or fp16 to improve answers. | RTX 5060 Ti; Qwen4-35B-A3B, Inkling-2-Mini (32 questions, low effort) | No gain beyond noise: Qwen4 int8 27/32 (+3/-2, 4% slower), fp16 24/32 (+2/-4, 9% slower) vs NVFP4; Inkling fp8 24/32, int8 23/32, fp16 22/32 vs NVFP4. Quick screens: 5, listed below. |
| **Min-p and tight top-k** (`min-p-top-k`) | smarter | Cut unlikely tokens with min-p 0.05 or top-k 8. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32) | min-p 0.05: 26/32 (+3/-3). top-k 8: 26/32 (+3/-3, 13% slower). No gain. Quick screens: 2, listed below. Next: only worth retrying where sampling noise causes errors, for example at high temperature. |
| **Typical, tail-free and top-a sampling** (`tail-trimming-samplers`) | smarter | Alternative rules for trimming the token distribution. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32) | Typical 0.9: 24/32 (+2/-4, 40% slower). Tail-free 0.95: 25/32 (+2/-3). top-a 0.2: 24/32 (+3/-5, 35% slower). No gain. Quick screens: 3, listed below. Next: find out why typical and top-a slow decoding before any retry. |
| **Separate temperature for thinking** (`thinking-only-temperature`) | smarter | Use a different temperature (0.3 or 1.0) inside the reasoning block. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32) | 0.3: 24/32 (+3/-5). 1.0: 22/32 (+2/-6, 26% slower, longer thinking). Neither is better. Quick screens: 2, listed below. Next: try 0.5 for thinking; do not raise it above the answer temperature. |
| **XTC sampling** (`xtc-sampling`) | smarter | Sometimes remove the most likely choices to force variety. | RTX 5060 Ti, Qwen4-35B-A3B NVFP4 (32-question screen, low effort; baseline 26/32, its repeat 27/32) | 23/32 (+4/-7, 14% slower), leaning worse. It removes the most likely token on purpose. Quick screens: 1, listed below. Next: if wanted for prose variety, apply it to answers only, never to thinking or code. |
| **GPTQ pass for 2-bit experts** (`gptq-2bit-experts`) † | smarter, smaller | Run a GPTQ update before imatrix encoding of low-bit experts. | Published upstream: Flash-Next | The cheap version with a stand-in encoder was worse than imatrix alone (KLD 0.393 vs 0.344); faithful GPTQ was not tested. |
| **Different precision for attention and experts** (`precision-by-part`) | smarter, smaller | Keep attention at higher precision while experts use 4-bit. | RTX 5060 Ti, OLMoE-1B-7B (8 questions per set) | GSM8K/HumanEval: BF16 4/8 and 2/8; all NVFP4 2/8 and 2/8; INT8 attention 4/8 and 2/8; BF16 attention with NVFP4 experts 5/8 and 2/8. |

## Not tried yet

Ideas waiting for a build or a test.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Prefetch experts at topic shifts** (`discourse-expert-prefetch`) | faster | Treat words like 'however' and paragraph breaks as signals to fetch new experts. |  | No recorded measurement. |
| **Several forks per draft leader** (`draft-fork-width`) | faster | Each jump landing opens several candidate forks and only the surviving skeleton is filled in. |  | No recorded measurement. |
| **Port the Magnitude engine to Windows** (`rust-mac-engine-port`) | faster | Reuse a Rust engine written for Macs on Windows hardware. |  | No recorded measurement; only an unmodified copy exists. |
| **Cheap used datacenter cards** (`used-datacenter-gpus`) | faster | Build around P100 or P40 class cards in workstations with full PCIe slots. |  | No recorded measurement of this stack; chat speeds are estimates. |
| **Calibrated 2:4 sparsity** (`calibrated-sparsity`) | faster, smaller | Recover accuracy with per-expert Wanda masks, SparseGPT refit, experts-only pruning and mask-locked block distillation. |  | No recorded measurement. |
| **Intel Arc Pro port** (`intel-arc-port`) | faster, smaller | Port to Arc Pro cards for more VRAM using INT8 matrix units. |  | No recorded measurement; chat speeds are estimates. |
| **Keep only every other token in memory** (`skip-stored-tokens`) | faster, smaller | Original proposal to store every other seen token and fetch the missing ones only for likely candidates. |  | No recorded measurement; the discussion turned into stride drafting and this form was never built. |
| **Cluster of cheap console-class boards** (`bc250-cluster`) | smaller | Join 8-16 BC-250 boards over a network with NVMe expert streaming. |  | No recorded measurement; no hardware tested. |
| **DGX Spark style cluster** (`small-workstation-cluster`) | smaller | Spread a large model over several unified-memory machines. |  | No recorded measurement. |
| **VRAM, RAM and NVMe KV tiers** (`three-tier-kv`) | smaller | Keep recent and sink tokens in VRAM, older KV in RAM or NVMe, found through a 4-bit index. |  | No recorded measurement. |
| **Lossless in-memory weight compression** (`lossless-weight-compression`) | smaller, faster | Keep cold weights losslessly compressed and decompress them on use. |  | No recorded measurement. |
| **Prune unused vocabulary** (`vocabulary-pruning`) | smaller, faster | Remove tokens a specialised use never needs. |  | No recorded measurement. |
| **Separate politeness hedging from real doubt** (`hedging-vs-uncertainty`) | smarter | Represent social hedging apart from the model's actual uncertainty. |  | No recorded measurement. |
| **Held slots for references and omissions** (`held-reference-slots`) | smarter | Keep explicit open slots for forward references and left-out words. |  | No recorded measurement. |
| **Precision chosen layer by layer** (`per-layer-precision-map`) | smarter | Measure which layers gain from higher precision and give only those more bits. |  | No recorded measurement. |
| **Higher precision for router and Q/K** (`protect-router-and-qk`) | smarter | Protect routing and query/key weights more than values and expert weights. |  | No recorded measurement. |
| **Keep punctuation as its own tokens** (`punctuation-aware-tokenizer`) | smarter | Stop the tokenizer merging punctuation into words so structure stays visible. |  | No recorded measurement. |
| **Plan the sentence before writing it** (`sentence-level-planning`) | smarter | Let the model settle emphasis and clause order before emitting the first word. |  | No recorded measurement. |
| **Separate stream for intent and register** (`separate-discourse-stream`) | smarter | Give slow-moving discourse state its own residual lane, apart from local syntax. |  | No recorded measurement. |
| **More compute on pivotal tokens** (`compute-by-token-importance`) | smarter, faster | Use more experts on decision words and fewer on predictable filler. |  | No recorded measurement. |
| **Higher precision for key tokens' KV** (`cohesion-mixed-precision-kv`) | smarter, smaller | Keep about 5-10% of tokens (modals, negations, entities, discourse words) in int8 or fp16 KV and the rest in 4-bit. |  | No recorded measurement. |

## Built but not measured

Code exists; there is no result to judge it by.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **RTX 30-series package** (`ampere-port`) | faster | Standalone kernels and benchmarks for Ampere cards. |  | No recorded measurement of this package; third-party llama.cpp speeds are not results for it. |
| **Separate prefill and decode engines** (`disaggregated-prefill`) | faster | Process long prompts on some cards while others keep generating. |  | No recorded measurement; documented trade-off is that a lone request is slower. |
| **Restrict the drafter vocabulary** (`draft-vocabulary-limit`) | faster | Let the drafter predict only a subset of the vocabulary. |  | No recorded measurement was gathered. |
| **Exact-match request cache** (`exact-query-cache`) | faster | Return a stored answer when an identical request arrives again. |  | No recorded measurement. |
| **Suffix / n-gram lookup drafts** (`lookup-drafting`) | faster | Draft by copying continuations already seen in the context, also as a fallback for a low-bit drafter. |  | Present upstream; no recorded speed measurement. The fallback for the Scout drafter is only an idea. |
| **2:4 and 4:8 sparse tensor-core kernels** (`sparse-24-48-kernels`) † | faster | Use hardware structured sparsity to double matrix math throughput. | RTX 5060 Ti, synthetic kernel microbenchmark | Microbenchmark only: FP16 50.69 to 101.37 TFLOPS, INT8 193.08 to 390.64 TOPS, NVFP4 4:8 369.67 to 739.55 TFLOPS. Not used by the serving engine. |
| **Second card as expert tier or layer split** (`two-card-peer-split`) | faster | Use a second GPU to hold experts or part of each mixer, or to run the drafter. | Published upstream: two-card CUDA rig (quality only) | Quality unchanged within noise against one card; no isolated speed gain recorded. A drafter-on-one, verifier-on-other split is only an idea. |
| **4-8 bit formats vs BF16 on unified memory** (`four-bit-vs-bf16-strix`) | faster, smaller | Trade BF16 for quantized packs where memory bandwidth limits decode. |  | Figures were pasted from the Strix Halo in a discussion with no saved result file, so they are not counted. Next: a saved run on the Strix Halo. |
| **Shared prefix KV for agent swarms** (`shared-radix-kv`) † | faster, smaller | A radix tree lets many agents share identical KV pages. | RTX 5060 Ti, standalone benchmark | Standalone bench: 288 vs 4,128 pages for 16 agents (14.33x); a '468x' speed figure relied on an assumed prefill rate. Not wired into the server. |
| **Indexed sparse attention (QSA)** (`sparse-attention-indexer`) | faster, smaller | A small indexer picks the best history blocks so attention reads a fixed amount. |  | Shipped as part of the model; no before/after measurement was recorded here. |
| **Swap swarm KV between VRAM and RAM** (`swarm-kv-hot-swap`) † | faster, smaller | Park idle agents' KV in pinned RAM and copy it back on demand. | RTX 5060 Ti | Component bench 26.96 GB/s and 4.38 ms to restore 16k; server TTFT 634-1,481 ms with no baseline arm, so no gain is established. |
| **Uneven bookends (1 first, 3 last)** (`asymmetric-bookends`) | smarter | Spend more high-precision layers at the output end than at the input end. | Strix Halo, NemoChonk Nano IQ1_S | Speed only: 10.7 / 31.68 tok/s vs 11.45 / 31.15 for two layers per end; the quality run hit its token cap and is unscored. |
| **Cap how hard steering pushes** (`steering-size-cap`), branch `feat/linguistic-steering` | smarter | Limit the added vector to a set share of the hidden state's size on each layer. |  | The cap is in the steering library on its branch; the serving path does not apply it. |
| **Keep linguistically important tokens longer** (`cohesion-kv-pinning`) †, branch `feat/cohesion-kv-pinning` | smarter, faster | Pin KV pages holding discourse markers, references and similar words instead of evicting by age. | Simulation, no model | Synthetic trace only: protected pages kept hot 25.0% to 91.1% at a 25% budget and 50% to 100% at 50%, with 1.71% more KV memory. No model quality or speed measured; not in serving. Next: wire it into serving, then measure speed under a tight KV budget. |

## Ruled out

Do not retry on the chip and model named unless something material has changed, and say what changed. On other chips or models, retry only for a stated reason.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Shorten drafts at decision words** (`choice-point-draft-gate`) | faster | Draft long bursts inside predictable phrases and verify early at discourse pivots. | RTX 5060 Ti, Qwen4 and Inkling-2-Mini | First version was 11.35% slower on 5 tasks, a later one +4.06%; in the valid retest the sample-plus-draft mode showed no quality gain (81.3% vs 82.7%) and the feature was dropped. |
| **INT8 matrix path for prefill** (`int8-prefill-instead-of-fp4`) † | faster | Run prefill through an INT8 matrix-multiply path instead of FP4 tensor cores. | Published upstream: RTX 5090 + 5060 Ti, Flash-Next NVFP4 | 17% to 19% slower (16K: 6,456 vs 7,807 tok/s) with 0.0018 higher KLD. A local Mistral run at 776-845 tok/s has no comparison arm. |
| **2:4 sparse drafter** (`sparse-scout-drafter`) † | faster, smaller | Prune the Scout drafter to 2:4 sparsity without retraining. | RTX 5060 Ti; SmolLM2-135M, Qwen2.5-0.5B, Granite-1B-A400M (few prompts) | Acceptance fell from 65.1% to 25.0% or lower, 74.8% to 23.6%, and 89.4% to 19.1% compared with dense 4-bit drafters. |
| **Magnitude-pruned or 3-bit drafter** (`ultra-coarse-scout-drafter`) † | faster, smaller | Make the drafter even cheaper with magnitude pruning or INT3 weights. | RTX 5060 Ti, SmolLM2-135M | Acceptance was 4.5% with magnitude pruning and 3.8% with INT3. |
| **Sparsify a trained model without retraining** (`zero-shot-pruning`) | faster, smaller | Force 2:4 or 4:8 patterns onto existing attention or expert weights with no calibration. | RTX 5060 Ti, OLMoE-1B-7B | 2:4 pruned attention scored 0/4 on GSM8K with repetition loops. A 4:8 pruned-expert failure was claimed with no saved result. |
| **Penalise second-guessing words** (`phase-aware-no-wait`) | faster, smarter | Bias against words like 'wait' and 'actually', including a phase-aware variant, to curb overthinking. | RTX 5060 Ti, Inkling-2-Mini | MMLU-Pro 300: baseline 82.7%, no-wait 82.0%, phase-aware 80.7%. Mistral and Qwen4 runs also showed no Choice-Point-family gain. |
| **Temperature by token type** (`choice-point-temperature`), branch `feat/choice-point-decoding` | smarter, faster | Lower temperature inside fixed phrases and raise it at decision words, optionally gating draft length. | RTX 5060 Ti; Inkling-2-Mini, Mistral-5-Nano, Qwen4 | No gain with the hook working: Inkling 81.3-82.0% vs 82.7% baseline; Mistral 83 vs 84; Qwen4 Hard-14 across three seeds 94.4/91.9/89.5%. Earlier +28% speed and +6 point claims were invalid because the temperature hook never ran on the server path. |
| **MXFP8 experts instead of Q8** (`mxfp8-experts`) | smarter, faster | Store experts in the hardware 8-bit float format rather than Q8_0. | Published upstream: RTX 5090, Qwen4 (quality only) | MXFP8 experts were worse than Q8_0 by 0.0046 KLD. |
| **High-precision end layers in the drafter** (`scout-bookend-layers`) | smarter, faster | Keep the drafter's first and last layers in BF16. | RTX 5060 Ti, OLMoE-1B-7B | Acceptance 85.2% vs 86.6% without, standalone GSM 1/8 vs 2/8, at 784.4 MB extra. |

## Cannot be tested

Why is given in the result column.

| Idea | Goal | What it is | Where measured | Result |
|---|---|---|---|---|
| **Link boards through the display port** (`display-port-interconnect`) | faster | Use DisplayPort or adapters as a fast board-to-board link. |  | No recorded measurement; analysis says the main lanes only transmit, so two boards cannot receive from each other. |

## Every change screened

| Change | Chip | Model | Engine | Right | Gained / lost | Answers | Speed |
|---|---|---|---|---|---|---|---|
| Dynamic temperature 0.3 to 1.1 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 25/32 | +2 / -3 | no difference seen | -13% |
| Frequency penalty 0.3 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 30/32 | +5 / -1 | leans better, test more | -37% |
| KV cache fp16 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 22/32 | +0 / -3 | leans worse, test more | -3% |
| KV cache fp16 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 24/32 | +2 / -4 | no difference seen | -9% |
| KV cache fp8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 24/32 | +3 / -4 | no difference seen | -1% |
| KV cache int8 instead of fp8 | RTX 5060 Ti 16G + 64G RAM | Mistral-5-Nano | MMAScout-Nvidia | 16/19 | +2 / -1 | no difference seen | +12% |
| KV cache int8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 23/32 | +1 / -3 | no difference seen | -5% |
| KV cache int8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 27/32 | +3 / -2 | no difference seen | -4% |
| Presence penalty 0.5 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 27/32 | +3 / -2 | no difference seen | -9% |
| Quadratic smoothing 0.25 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 28/32 | +4 / -2 | no difference seen | -11% |
| Repetition penalty 1.05 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 21/32 | +2 / -7 | leans worse, test more | -14% |
| Separate thinking temperature 0.3 (answer stays 0.7) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 24/32 | +3 / -5 | no difference seen | -3% |
| Separate thinking temperature 1.0 (answer stays 0.7) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 22/32 | +2 / -6 | leans worse, test more | -26% |
| Steering vector calibration: toward formal, strength +0.12, layers 14-34 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 5/8 | +0 / -1 | no difference seen | +3% |
| Steering vector calibration: toward formal, strength +0.25, layers 14-34 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 4/8 | +1 / -3 | no difference seen | -34% |
| Steering vector calibration: toward formal, strength +0.5, layers 14-34 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 0/8 | +0 / -6 | hurts | -1% |
| Steering vector toward direct (strength +1, layers 14-34) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 0/14 | +0 / -10 | hurts | -32% |
| Steering vector toward formal (strength +1, layers 14-34) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 0/17 | +0 / -13 | hurts | -21% |
| Tail-free sampling 0.95 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 25/32 | +2 / -3 | no difference seen | -2% |
| Thinking budget 1024 tokens | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 26/32 | +2 / -2 | no difference seen | -4% |
| Typical sampling 0.9 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 24/32 | +2 / -4 | no difference seen | -40% |
| XTC (probability 0.5, threshold 0.1) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 23/32 | +4 / -7 | leans worse, test more | -14% |
| min-p 0.05 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 26/32 | +3 / -3 | no difference seen | -4% |
| top-a 0.2 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 24/32 | +3 / -5 | no difference seen | -35% |
| top-k 8 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 26/32 | +3 / -3 | no difference seen | -13% |
