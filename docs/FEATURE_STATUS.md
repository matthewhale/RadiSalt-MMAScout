# What has been tried, and where it works

Written by `tools/feature_status.py` from the saved quick screens; do not edit. A verdict holds only for the chip, model and engine in its row.

## Features on branches

| Feature | Branch | State | What it is | Screened on |
|---|---|---|---|---|
| choice-point-decoding | `feat/choice-point-decoding (MMAScout repo)` | rejected | Re-picks tokens at branching points; no gain beyond noise on Inkling, Mistral and Qwen4 | no quick screen |
| cohesion-kv-pinning | `feat/cohesion-kv-pinning (MMAScout repo)` | speed only, not wired into serving | Chooses which KV pages stay cached | no quick screen |
| linguistic-steering | `feat/linguistic-steering (MMAScout repo)` | testing | Contrastive steering directions; screened through the engine's control-vector option | RTX 5060 Ti 16G + 64G RAM + Qwen4-35B-A3B |
| pascal-sm61-serve | `pascal-sm61-serve` | testing | MMAScout serving engine for the GTX 1080 Ti (Qwen4 NVFP4) | no quick screen |

## Candidates for mainline

Clearly better answers, or 10% faster without losing more than one question. Each still needs the longer tests and the owner's go-ahead.

| Change | Chip | Model | Engine | Right | Gained / lost | Answers | Speed |
|---|---|---|---|---|---|---|---|
| KV cache int8 instead of fp8 | RTX 5060 Ti 16G + 64G RAM | Mistral-5-Nano | MMAScout-Nvidia | 16/19 | +2 / -1 | no difference seen | +12% |

## Every change screened

| Change | Chip | Model | Engine | Right | Gained / lost | Answers | Speed |
|---|---|---|---|---|---|---|---|
| KV cache fp16 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 22/32 | +0 / -3 | leans worse, test more | -3% |
| KV cache fp16 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 24/32 | +2 / -4 | no difference seen | -9% |
| KV cache fp8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 24/32 | +3 / -4 | no difference seen | -1% |
| KV cache int8 instead of fp8 | RTX 5060 Ti 16G + 64G RAM | Mistral-5-Nano | MMAScout-Nvidia | 16/19 | +2 / -1 | no difference seen | +12% |
| KV cache int8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Inkling-2-Mini | MMAScout-Nvidia | 23/32 | +1 / -3 | no difference seen | -5% |
| KV cache int8 instead of nvfp4 | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 27/32 | +3 / -2 | no difference seen | -4% |
| Steering vector toward assertive (strength +1, layers 14-34) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 21/32 | +3 / -8 | leans worse, test more | -4% |
| Steering vector toward direct (strength +1, layers 14-34, not 27, 30, 31) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 1/32 | +0 / -25 | hurts | +43% |
| Steering vector toward direct (strength +1, layers 14-34, not 27, 30, 31) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | llama.cpp b13468 | 0/8 | +0 / -4 | leans worse, test more | +4% |
| Steering vector toward formal (strength +1, layers 14-34) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | MMAScout-Nvidia | 15/32 | +3 / -14 | hurts | -17% |
| Steering vector toward formal (strength +1, layers 14-34) | RTX 5060 Ti 16G + 64G RAM | Qwen4-35B-A3B | llama.cpp b13468 | 7/13 | +2 / -2 | no difference seen | +1% |
