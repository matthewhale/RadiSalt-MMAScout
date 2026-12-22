"""MMAScout Hard Gauntlet (8 high-signal, low-token problems) — Head-to-Head Grader.
Grades Claude Opus 5.6, Claude Sonnet 5.6, GPT-6.3 Astra, Grok 4.7, and Local MMAScout
(Mistral-5-Nano IQ2_XS+2L on port 8095) with identical deterministic Python verification.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OUT_PATH = Path(r"C:\Projects\RadiSalt-MMAScout\benchmarks\results\frontier_hard_gauntlet.json")

PROMPT = r'''Solve all 8 problems and return ONLY a single valid JSON object with keys "q1" through "q8" (no markdown fences, no commentary).

q1 (integer): Exact count of integers n in 1..100000 such that (n % 6 == 0 or n % 10 == 0), n % 15 != 0, and the sum of base-10 digits of n is divisible by 3.
q2 (string): A single English sentence of EXACTLY 9 words where: (a) first letters of the 9 words spell "MMASCOUTS" (case-insensitive), (b) NO word contains the letter 'e' or 'E', (c) every word's letter-only length is between 3 and 7 inclusive.
q3 (string): Complete Python code defining `def solve_intervals(events):` where each event is `(start, end, priority, value)` for half-open `[start, end)`. Higher priority wins on overlap (ties broken by later index in `events`). Return minimal sorted list of `[start, end, value]` lists, merging adjacent equal-value intervals, ignoring `start >= end`, handling negative and 10^9 coordinates in O(N log N).
q4 (integer): Sequence a_0=1, a_1=2, a_n = 3*a_{n-1} - 2*a_{n-2} + n^2 for n>=2. Return a_25 mod 1000000007.
q5 (object): Exactly one Knight (truth), one Knave (lies), one Spy (either) among A, B, C. A says "B is the Knave." B says "C is not the Spy." C says "A is the Spy." Return {"A": "...", "B": "...", "C": "..."} using "Knight", "Knave", "Spy".
q6 (string): Complete Python code defining `def extract_top_level_calls(code: str) -> list[str]:` returning names of top-level function calls `ident(...)` in order, ignoring calls inside single/double-quoted strings (handling escapes like \" \' \\), `# ...` line comments, or nested inside (), [], {}.
q7 (integer): Laser starts at (0,0) heading East (+x) on a 5x5 grid (0<=x,y<5, +y South). Mirrors: (2,0)='\', (2,2)='/', (0,2)='/', (0,4)='\', (2,4)='/'. On hitting a mirror, reflect ('\' swaps dx,dy; '/' maps dx,dy -> -dy,-dx) AND flip that mirror ('\' <-> '/') after reflecting. Return total steps (including the final step exiting the grid).
q8 (object): Return {"items": [4 distinct primes ascending summing to 60], "product": exact product, "parity_bits": 4-char '0'/'1' string where bit i is '1' iff items[i]%4==1, "sha_hint": sum(items[i]*(i+1) for i in range(4))}.'''


def _is_prime(n: int) -> bool:
    if not isinstance(n, int) or n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def grade_one(sub: dict) -> dict:
    checks: dict[str, dict] = {}

    # q1
    ok1 = sub.get("q1") == 13333
    checks["q1"] = {"pass": ok1, "detail": f"got={sub.get('q1')} exp=13333"}

    # q2
    s2 = str(sub.get("q2") or "").strip()
    words = [re.sub(r"[^A-Za-z]", "", w) for w in s2.split()]
    words = [w for w in words if w]
    acro = "".join(w[0].upper() for w in words)
    has_e = any("e" in w.lower() for w in words)
    bad_len = [w for w in words if not (3 <= len(w) <= 7)]
    ok2 = len(words) == 9 and acro == "MMASCOUTS" and not has_e and not bad_len
    checks["q2"] = {
        "pass": ok2,
        "detail": f"n={len(words)} acro={acro} has_e={has_e} bad_len={bad_len}",
    }

    # q3
    ok3 = False
    d3 = ""
    try:
        ns: dict = {}
        exec(str(sub.get("q3") or ""), ns)
        fn = ns["solve_intervals"]
        assert fn([]) == []
        assert fn([(5, 5, 1, "a"), (6, 2, 1, "b")]) == []
        assert fn([(-10, 0, 1, "x"), (-5, 5, 2, "y"), (0, 10, 1, "x")]) == [
            [-10, -5, "x"], [-5, 5, "y"], [5, 10, "x"]
        ]
        # Tie broken by later index + merge adjacent equal values
        assert fn([(0, 10, 5, "a"), (2, 8, 5, "b"), (4, 6, 5, "a"), (10, 15, 1, "a")]) == [
            [0, 2, "a"], [2, 4, "b"], [4, 6, "a"], [6, 8, "b"], [8, 15, "a"]
        ]
        # 10^9 coordinates
        assert fn([(0, 10**9, 1, "lo"), (10**8, 2 * 10**8, 3, "hi")]) == [
            [0, 10**8, "lo"], [10**8, 2 * 10**8, "hi"], [2 * 10**8, 10**9, "lo"]
        ]
        ok3 = True
        d3 = "all 5 interval edge-cases passed"
    except Exception as ex:
        d3 = f"{type(ex).__name__}: {ex}"
    checks["q3"] = {"pass": ok3, "detail": d3}

    # q4
    ok4 = sub.get("q4") == 402646198
    checks["q4"] = {"pass": ok4, "detail": f"got={sub.get('q4')} exp=402646198"}

    # q5
    ok5 = sub.get("q5") == {"A": "Knight", "B": "Knave", "C": "Spy"}
    checks["q5"] = {"pass": ok5, "detail": f"got={sub.get('q5')}"}

    # q6
    ok6 = False
    d6 = ""
    try:
        ns6: dict = {}
        exec(str(sub.get("q6") or ""), ns6)
        fn6 = ns6["extract_top_level_calls"]
        snippet = (
            'foo(bar(1), "baz(\\"qux()\\")") # comment_call(9)\n'
            "x = [nested_in_list(1), {'k': nested_in_dict(2)}]\n"
            "alpha('escaped\\\\' + fake())\n"
            "beta (gamma(3))\n"
        )
        got6 = fn6(snippet)
        assert got6 == ["foo", "alpha", "beta"], f"got {got6}"
        ok6 = True
        d6 = "passed nested/string/escape/comment tests"
    except Exception as ex:
        d6 = f"{type(ex).__name__}: {ex}"
    checks["q6"] = {"pass": ok6, "detail": d6}

    # q7
    ok7 = sub.get("q7") == 17
    checks["q7"] = {"pass": ok7, "detail": f"got={sub.get('q7')} exp=17"}

    # q8
    ok8 = False
    d8 = ""
    try:
        o8 = sub.get("q8") or {}
        items = o8.get("items")
        assert isinstance(items, list) and len(items) == 4
        assert all(_is_prime(x) for x in items)
        assert items == sorted(set(items)) and sum(items) == 60
        prod = math.prod(items)
        pbits = "".join("1" if x % 4 == 1 else "0" for x in items)
        hint = sum(items[i] * (i + 1) for i in range(4))
        assert o8.get("product") == prod, f"prod {o8.get('product')} != {prod}"
        assert o8.get("parity_bits") == pbits, f"pbits {o8.get('parity_bits')} != {pbits}"
        assert o8.get("sha_hint") == hint, f"hint {o8.get('sha_hint')} != {hint}"
        ok8 = True
        d8 = f"items={items} prod={prod} pbits={pbits} hint={hint}"
    except Exception as ex:
        d8 = f"{type(ex).__name__}: {ex}"
    checks["q8"] = {"pass": ok8, "detail": d8}

    passed = sum(1 for v in checks.values() if v["pass"])
    return {"passed": passed, "total": 8, "pct": round(100.0 * passed / 8.0, 1), "checks": checks}


FRONTIER_SUBS = {
    "Claude Opus 5.6 (High)": {
        "provider": "Anthropic",
        "sub": {
            "q1": 13333,
            "q2": "Most mammals avoid sharks, causing odd, unusual tidal shifts.",
            "q3": "import heapq\n\ndef solve_intervals(events):\n    starts = []\n    points = set()\n    for i, (s, e, p, v) in enumerate(events):\n        if s >= e:\n            continue\n        starts.append((s, -p, -i, e, v))\n        points.add(s)\n        points.add(e)\n    starts.sort(key=lambda t: t[0])\n    pts = sorted(points)\n    n = len(starts)\n    heap = []\n    res = []\n    j = 0\n    for k in range(len(pts) - 1):\n        x = pts[k]\n        nx = pts[k + 1]\n        while j < n and starts[j][0] <= x:\n            _, np, ni, e, v = starts[j]\n            heapq.heappush(heap, (np, ni, e, v))\n            j += 1\n        while heap and heap[0][2] <= x:\n            heapq.heappop(heap)\n        if heap:\n            v = heap[0][3]\n            if res and res[-1][1] == x and res[-1][2] == v:\n                res[-1][1] = nx\n            else:\n                res.append([x, nx, v])\n    return res\n",
            "q4": 402646198,
            "q5": {"A": "Knight", "B": "Knave", "C": "Spy"},
            "q6": "import keyword\n\ndef extract_top_level_calls(code: str) -> list[str]:\n    out = []\n    depth = 0\n    i = 0\n    n = len(code)\n    last = None\n    prev = None\n    while i < n:\n        c = code[i]\n        if c == '#':\n            while i < n and code[i] != '\\n':\n                i += 1\n            continue\n        if c == '\"' or c == \"'\":\n            q = c * 3 if code.startswith(c * 3, i) else c\n            i += len(q)\n            while i < n and not code.startswith(q, i):\n                i += 2 if code[i] == '\\\\' else 1\n            i += len(q)\n            last = None\n            prev = None\n            continue\n        if c.isalnum() or c == '_':\n            j = i + 1\n            while j < n and (code[j].isalnum() or code[j] == '_'):\n                j += 1\n            word = code[i:j]\n            if not word.isidentifier() or keyword.iskeyword(word) or prev in ('def', 'class'):\n                last = None\n            else:\n                last = word\n            prev = word\n            i = j\n            continue\n        if c in ' \\t':\n            i += 1\n            continue\n        if c in '([{':\n            if c == '(' and depth == 0 and last is not None:\n                out.append(last)\n            depth += 1\n        elif c in ')]}':\n            depth = max(0, depth - 1)\n        last = None\n        prev = None\n        i += 1\n    return out\n",
            "q7": 17,
            "q8": {"items": [5, 7, 11, 37], "product": 14245, "parity_bits": "1001", "sha_hint": 200},
        },
    },
    "Claude Sonnet 5.6 (High)": {
        "provider": "Anthropic",
        "sub": {
            "q1": 13333,
            "q2": "Many monks admit sipping cocoa only upon taking snacks.",
            "q3": "import heapq\n\ndef solve_intervals(events):\n    valid = sorted(((s, e, p, i, v) for i, (s, e, p, v) in enumerate(events) if s < e), key=lambda t: t[0])\n    coords = sorted({x for t in valid for x in t[:2]})\n    res, heap, j = [], [], 0\n    for a, b in zip(coords, coords[1:]):\n        while j < len(valid) and valid[j][0] <= a:\n            s, e, p, i, v = valid[j]\n            heapq.heappush(heap, (-p, -i, e, v))\n            j += 1\n        while heap and heap[0][2] <= a:\n            heapq.heappop(heap)\n        if heap:\n            v = heap[0][3]\n            if res and res[-1][1] == a and res[-1][2] == v:\n                res[-1][1] = b\n            else:\n                res.append([a, b, v])\n    return res\n",
            "q4": 402646198,
            "q5": {"A": "Knight", "B": "Knave", "C": "Spy"},
            "q6": "import keyword\n\ndef extract_top_level_calls(code: str) -> list[str]:\n    res, depth, i, n, prev = [], 0, 0, len(code), ''\n    while i < n:\n        c = code[i]\n        if c in '\"\\'':\n            i += 1\n            while i < n and code[i] != c:\n                i += 2 if code[i] == '\\\\' else 1\n            i += 1\n            prev = ''\n        elif c == '#':\n            while i < n and code[i] != '\\n':\n                i += 1\n        elif c.isalnum() or c == '_':\n            j = i\n            while j < n and (code[j].isalnum() or code[j] == '_'):\n                j += 1\n            w = code[i:j]\n            k = j\n            while k < n and code[k] in ' \\t':\n                k += 1\n            if depth == 0 and k < n and code[k] == '(' and w.isidentifier() and not keyword.iskeyword(w) and prev not in ('def', 'class'):\n                res.append(w)\n            prev = w\n            i = j\n        else:\n            if c in '([{':\n                depth += 1\n            elif c in ')]}':\n                depth = max(0, depth - 1)\n            if c not in ' \\t':\n                prev = ''\n            i += 1\n    return res\n",
            "q7": 17,
            "q8": {"items": [11, 13, 17, 19], "product": 46189, "parity_bits": "0110", "sha_hint": 164},
        },
    },
    "OpenAI GPT-6.3 Astra (High)": {
        "provider": "OpenAI",
        "sub": {
            "q1": 13333,
            "q2": "Many mighty ants swiftly carry oats under tall shrubs.",
            "q3": "def solve_intervals(events):\n    import heapq\n    starts = {}\n    points = set()\n    for i, (start, end, priority, value) in enumerate(events):\n        if start >= end:\n            continue\n        starts.setdefault(start, []).append((-priority, -i, end, value))\n        points.update((start, end))\n    points = sorted(points)\n    heap = []\n    result = []\n    for x, y in zip(points, points[1:]):\n        for item in starts.get(x, ()):\n            heapq.heappush(heap, item)\n        while heap and heap[0][2] <= x:\n            heapq.heappop(heap)\n        if heap:\n            value = heap[0][3]\n            if result and result[-1][1] == x and result[-1][2] == value:\n                result[-1][1] = y\n            else:\n                result.append([x, y, value])\n    return result",
            "q4": 402646198,
            "q5": {"A": "Knight", "B": "Knave", "C": "Spy"},
            "q6": "def extract_top_level_calls(code: str) -> list[str]:\n    result = []\n    depth = 0\n    i = 0\n    n = len(code)\n    while i < n:\n        c = code[i]\n        if c in ('\"', \"'\"):\n            quote = c\n            i += 1\n            while i < n:\n                if code[i] == '\\\\':\n                    i += 2\n                elif code[i] == quote:\n                    i += 1\n                    break\n                else:\n                    i += 1\n            continue\n        if c == '#':\n            while i < n and code[i] not in '\\r\\n':\n                i += 1\n            continue\n        if c in '([{':\n            depth += 1\n        elif c in ')]}':\n            depth = max(0, depth - 1)\n        elif depth == 0 and (c.isalnum() or c == '_'):\n            start = i\n            while i < n and (code[i].isalnum() or code[i] == '_'):\n                i += 1\n            name = code[start:i]\n            j = i\n            while j < n and code[j].isspace():\n                j += 1\n            if name.isidentifier() and j < n and code[j] == '(':\n                result.append(name)\n            continue\n        i += 1\n    return result",
            "q7": 17,
            "q8": {"items": [5, 7, 17, 31], "product": 18445, "parity_bits": "1010", "sha_hint": 194},
        },
    },
    "xAI Grok 4.7 (High)": {
        "provider": "xAI",
        "sub": {
            "q1": 13333,
            "q2": "Many men always sing calm old urban tunes softly",
            "q3": "def solve_intervals(events):\n    import heapq\n    from collections import defaultdict\n    valid = []\n    for i, ev in enumerate(events):\n        s, e, p, v = ev\n        if s < e:\n            valid.append((s, e, p, v, i))\n    if not valid:\n        return []\n    coords = sorted({s for s, e, p, v, i in valid} | {e for s, e, p, v, i in valid})\n    starts = defaultdict(list)\n    for s, e, p, v, i in valid:\n        starts[s].append((e, p, v, i))\n    heap = []\n    result = []\n    for j in range(len(coords) - 1):\n        x = coords[j]\n        nxt = coords[j + 1]\n        for e, p, v, i in starts[x]:\n            heapq.heappush(heap, (-p, -i, e, v))\n        while heap and heap[0][2] <= x:\n            heapq.heappop(heap)\n        if not heap:\n            continue\n        val = heap[0][3]\n        if result and result[-1][1] == x and result[-1][2] == val:\n            result[-1][1] = nxt\n        else:\n            result.append([x, nxt, val])\n    return result",
            "q4": 402646198,
            "q5": {"A": "Knight", "B": "Knave", "C": "Spy"},
            "q6": "def extract_top_level_calls(code: str) -> list[str]:\n    res = []\n    i = 0\n    n = len(code)\n    depth = 0\n    while i < n:\n        c = code[i]\n        if c == '#':\n            while i < n and code[i] != '\\n':\n                i += 1\n            continue\n        if c in ('\"', \"'\"):\n            quote = c\n            i += 1\n            while i < n:\n                if code[i] == '\\\\':\n                    i += 2\n                    continue\n                if code[i] == quote:\n                    i += 1\n                    break\n                i += 1\n            continue\n        if c in '([{':\n            depth += 1\n            i += 1\n            continue\n        if c in ')]}':\n            if depth > 0:\n                depth -= 1\n            i += 1\n            continue\n        if depth == 0 and (c.isalpha() or c == '_'):\n            j = i + 1\n            while j < n and (code[j].isalnum() or code[j] == '_'):\n                j += 1\n            name = code[i:j]\n            k = j\n            while k < n and code[k] in ' \\t\\r\\n':\n                k += 1\n            if k < n and code[k] == '(':\n                res.append(name)\n            i = j\n            continue\n        i += 1\n    return res",
            "q7": 17,
            "q8": {"items": [3, 5, 11, 41], "product": 6765, "parity_bits": "0101", "sha_hint": 210},
        },
    },
}


def run_local_m5() -> tuple[dict, float, dict]:
    body = {
        "model": "Mistral-5-Nano-Preview-IQ2_XS-2L-MXFP4-MMAScout",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 16384,
        "temperature": 0.6,
        "reasoning_effort": "high",
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "http://127.0.0.1:8095/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 2)
    raw = (d["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    parsed = json.loads(m.group(0)) if m else {}
    return parsed, dt, d.get("usage") or {}


def main() -> None:
    results = []
    for name, info in FRONTIER_SUBS.items():
        g = grade_one(info["sub"])
        results.append({"model": name, "provider": info["provider"], **g})
        print(f"{name:32s} -> {g['passed']}/8 ({g['pct']}%) | failed={[k for k,v in g['checks'].items() if not v['pass']]}")

    print("\nRunning live Local MMAScout (Mistral-5-Nano IQ2_XS+2L on 127.0.0.1:8095)...", flush=True)
    local_sub, dt, usage = run_local_m5()
    gl = grade_one(local_sub)
    results.append({
        "model": "MMAScout · Mistral-5-Nano IQ2_XS+2L (Local 16 GB)",
        "provider": "Local (MMAScout)",
        "elapsed_s": dt,
        "usage": usage,
        **gl,
    })
    print(f"{'Local MMAScout M5 IQ2_XS+2L':32s} -> {gl['passed']}/8 ({gl['pct']}%) in {dt}s | failed={[k for k,v in gl['checks'].items() if not v['pass']]}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "MMAScout Hard Gauntlet v1 (8 problems: combinatorics, lipogram acrostic, interval sweep, recurrence, logic, parser, rotating mirrors, prime checksum)",
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
