# Swarm KV cache — MMAScout-Strix-Halo 0.10.0

Shared prefix KV lets several bots reuse one identical charter, extend it, and have a later bot resume from the added tokens. On this Strix Halo machine the drafter window is 2048 tokens and linear-state checkpoints are every 2048 tokens. A prefix hit also stops 2048 tokens before the prompt end so the drafter window can be recomputed. Every bot prompt in a swarm therefore has to be longer than 8192 tokens, and the identical charter has to cover the checkpoint the hit resumes from.

## Server settings

Radiance reads these from the model block of the YAML file. Extra command-line flags are rejected when `--config` is used.

```yaml
models:
  mmascout-qwen4-k8v4-k7:
    prefix-resume: nearest
    prefix-cache-mib: 8192
    prefix-cache-ttl: 0
    prefix-cache-save: C:/Projects/MMAScout-Strix-Halo/cache/swarm-prefix.kv
    max-num-seqs: 8
    max-model-len: 262144
    kv-cache-dtype: k8v4
```

`prefix-resume: nearest` resumes at the deepest checkpoint. `prefix-cache-ttl: 0` keeps a finished swarm until memory is wanted or the swarm is released. On this unified-memory machine the host copy used by `--prefix-cache-save` stays off unless a save file is also set.

## Prompt rules

1. Put the swarm charter first, and keep those bytes identical for every bot. A changed space, timestamp, bot name, or tool list inside the charter breaks the match.
2. Put the bot name, role, and task after the charter.
3. Send `session_id` as `<swarm-id>/<bot-name>` so garbage collection can name that bot.
4. Do not put a unique id, clock, or random nonce in the shared charter.
5. When one bot learns a fact the others must share, append that fact to the charter and send the longer charter on the next turn. A later bot that starts with the same longer charter resumes from the added tokens.
6. Read `timings.cache_n` on the response. A swarm hit is a `cache_n` greater than 0. `usage.prompt_tokens` is the full prompt length.

## Orchestrator prompt

Use this text as the system prompt of the process that launches the bots:

```
You are coordinating a swarm against one local model server.
The swarm charter is the first message text and must be copied byte for byte into every bot request.
Never edit, summarize, or timestamp the charter.
Each bot request uses session_id "<swarm-id>/<bot-name>".
Each bot task comes after the charter.
When a bot produces a fact the other bots must share, append that fact to the charter and use the longer charter for every later request.
After the swarm finishes, release every session whose label starts with "<swarm-id>/" .
If a later swarm must reuse this charter, keep the shared charter tokens and save the prefix cache before release.
A cache hit is timings.cache_n greater than 0. If cache_n is 0, the charter was not identical or the prompt was shorter than 8192 tokens.
```

## Harness calls

Warm the charter once, then start the bots:

```http
POST /v1/chat/completions
{"model":"mmascout-qwen4-k8v4-k7","session_id":"swarm-080/bot-0","messages":[{"role":"user","content":"<charter>\nBot 0: ..."}],"temperature":0,"max_tokens":64}
```

List stored sessions:

```http
GET /sessions
```

Release one bot and keep the shared charter:

```http
DELETE /sessions?label=swarm-080/bot-0&keep_tokens=8000
```

Release one bot completely:

```http
DELETE /sessions?label=swarm-080/bot-0&keep_tokens=0
```

A release with `keep_tokens` set to the charter length drops each bot tail and leaves the shared charter cached, even after those session labels are gone. That kept charter is the in-memory cache of the finished swarm.

Save the prefix cache to the configured file:

```http
POST /admin/prefix-cache/save
{}
```

The save file is loaded once at the next server start and then deleted. Copy it to `cache/swarms/<swarm-id>.kv` before that restart if the swarm must be kept.

Drop every cached prefix, including other swarms:

```http
POST /reset_prefix_cache
```

## What the 0.10.0 probe checks

`scripts/swarm_kv_eval.py` warms a charter longer than 8192 tokens, runs four bots on that charter, extends the charter far enough that the next checkpoint sits under the drafter refill cap, and matches that extension from another session. It then saves the prefix cache, releases the swarm while keeping the charter, checks that the charter still hits, resets the prefix cache, and checks that the charter misses. A second server start loads the saved file and checks that the charter hits again.

Launch:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Projects\MMAScout-Strix-Halo\scripts\launch-swarm-window.ps1
```
