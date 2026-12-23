# MACHINE testing data

Copy this file to `benchmarks/results/<MACHINE>_TESTING_DATA.md` and replace every value. Field meanings are in
[`TESTING_GUIDE.md`](TESTING_GUIDE.md). Use `null` for anything you did not measure.

```json
{
  "schema": 2,
  "hw": "short-machine-id",
  "hwLabel": "GPU name and memory",
  "engine": "engine name",
  "engine_version": "version or commit",
  "snapshot_utc": "2026-01-01T00:00:00Z",
  "throughput": [
    {
      "id": "machine-speed-model-pack",
      "publish": false,
      "measured": "2026-01-01",
      "label": "Machine Model Pack",
      "family": "model-family",
      "pack_gib": null,
      "context": null,
      "tps1": null,
      "tps4": null,
      "prefill_tps": null,
      "load_s": null,
      "vram_mib": null,
      "ram_mib": null,
      "watts": null,
      "thinking": "on",
      "settings": "KV format, speculation, temperature",
      "source": "result_file.json"
    }
  ],
  "gauntlet": [
    {
      "id": "machine-gauntlet-model-pack",
      "publish": false,
      "measured": "2026-01-01",
      "model": "Machine Model Pack",
      "provider": "Local (Machine)",
      "passed": null,
      "total": 8,
      "attempts": [],
      "checks": {},
      "valid": false,
      "thinking": "on",
      "completion_tokens": null,
      "effort": "high",
      "temperature": 0.6,
      "max_tokens": 48000,
      "source": "result_file.json"
    }
  ],
  "tests": [
    {
      "id": "machine-mmlu100-model-baseline-low",
      "publish": false,
      "measured": "2026-01-01",
      "type": "engine method",
      "suite": "MMLU-Pro fixed 100",
      "model": "Model",
      "pack": "pack-file-name",
      "pack_gib": null,
      "change": "baseline",
      "baseline_id": null,
      "effort": "low",
      "thinking": "on",
      "temperature": 0.7,
      "max_tokens": 8192,
      "seeds": 1,
      "passed": null,
      "n": 100,
      "score_pct": null,
      "per_item": "",
      "by_seed": [],
      "tokens": null,
      "seconds": null,
      "tok_s": null,
      "status": "complete",
      "note": "",
      "source": "result_file.json"
    }
  ]
}
```
