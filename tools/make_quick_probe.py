"""Build benchmarks/question_sets/quick_probe_v1.json: 48 questions for the under-5-minute screen.

  24 MMLU-Pro questions on which earlier runs disagreed (MMLU-Pro is MIT licensed)
  12 math and 12 language puzzles whose answers are computed here, not typed in

The set is frozen once published: change anything and it must become v2, or old results stop being comparable.
Usage: make_quick_probe.py <test.parquet> <items.jsonl>...
"""
import collections
import itertools
import json
import math
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "question_sets" / "quick_probe_v1.json"
END = "\n\nThink it through, then end with one line: ANSWER: <{}>"


def letter(text):
    text = text.replace("*", "")
    for pattern in (r"(?i:answer)\s*(?:is)?\s*:?\s*\(?([A-J])\b", r"\\boxed\{(?:\\text\{)?\(?([A-J])\b"):
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    return ""


def mmlu(parquet, item_files, n=24):
    rows = {str(r["question_id"]): r for r in pq.read_table(
        parquet, columns=["question_id", "question", "options", "answer", "category"]).to_pylist()}
    runs = collections.defaultdict(dict)
    for f in item_files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("suite") == "mcq" and str(r["id"]) in rows:
                runs[(r["model"], r["mode"], r["run"])][str(r["id"])] = int(
                    letter(r["content"]) == rows[str(r["id"])]["answer"])
    seen = collections.defaultdict(list)
    for answers in runs.values():
        for qid, ok in answers.items():
            seen[qid].append(ok)
    # most split first: a share of correct runs near one half says the question sits at the models' edge
    pool = sorted((q for q, v in seen.items() if len(v) >= 6), key=lambda q: (abs(sum(seen[q]) / len(seen[q]) - 0.5),
                                                                              -len(seen[q]), int(q)))
    picked, per_category = [], collections.Counter()
    for q in pool:
        r = rows[q]
        if per_category[r["category"]] >= 4:
            continue
        per_category[r["category"]] += 1
        options = "\n".join(f"{chr(65 + i)}) {o}" for i, o in enumerate(r["options"]))
        picked.append({"id": f"mmlu-{q}", "kind": "knowledge", "prompt": f"{r['question']}\n\n{options}" + END.format("letter"),
                       "answer": r["answer"]})
        if len(picked) == n:
            break
    return picked


def math_items():
    rng = random.Random(71)
    out = []

    def add(prompt, answer):
        out.append({"id": f"math-{len(out) + 1:02d}", "kind": "math", "prompt": prompt + END.format("number"),
                    "answer": str(answer)})

    n = rng.randrange(4000, 9000)
    add(f"How many integers from 1 to {n} are divisible by 3 or by 5 but not by 7?",
        sum(1 for k in range(1, n + 1) if (k % 3 == 0 or k % 5 == 0) and k % 7))
    a, b, c, d = 13, rng.randrange(40, 90), 17, rng.randrange(40, 90)
    add(f"What is the remainder when {a}^{b} + {c}^{d} is divided by 1000?", (pow(a, b, 1000) + pow(c, d, 1000)) % 1000)
    w, h, bx, by = 8, 7, 3, 4
    paths = lambda x0, y0, x1, y1: math.comb(x1 - x0 + y1 - y0, x1 - x0)
    add(f"Moving only right or up one unit at a time, how many paths go from (0,0) to ({w},{h}) without passing "
        f"through the point ({bx},{by})?", paths(0, 0, w, h) - paths(0, 0, bx, by) * paths(bx, by, w, h))
    seq = [2, 5]
    while len(seq) < 18:
        seq.append(seq[-1] + 2 * seq[-2] - len(seq))
    add("A sequence has a(1) = 2, a(2) = 5, and for n >= 3, a(n) = a(n-1) + 2*a(n-2) - (n-1). What is a(18)?", seq[-1])
    x = next(k for k in range(1, 5000) if (k % 7, k % 11, k % 13) == (3, 8, 5))
    add("Find the smallest positive integer that leaves remainder 3 when divided by 7, remainder 8 when divided by 11 "
        "and remainder 5 when divided by 13.", x)
    add("What is the sum of the decimal digits of 23! (23 factorial)?", sum(map(int, str(math.factorial(23)))))
    ways = [1] + [0] * 90
    for coin in (1, 5, 10, 25):
        for total in range(coin, 91):
            ways[total] += ways[total - coin]
    add("In how many ways can 90 cents be made from 1, 5, 10 and 25 cent coins (order does not matter)?", ways[90])
    lo, hi = 400, 520
    add(f"How many prime numbers are there between {lo} and {hi} inclusive?",
        sum(1 for k in range(lo, hi + 1) if all(k % p for p in range(2, math.isqrt(k) + 1))))
    stock, price = 480, 35
    sold1 = stock * 3 // 8
    sold2 = (stock - sold1) * 40 // 100
    left = stock - sold1 - sold2
    add(f"A shop has {stock} shirts. It sells three eighths of them at ${price} each, then 40% of the remainder at a "
        f"20% discount, then everything left at half the original price. What is the total revenue in dollars?",
        sold1 * price + sold2 * price * 8 // 10 + left * price // 2)
    m = [[4, -2, 7], [3, 9, -5], [-6, 1, 8]]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    add(f"What is the determinant of the 3x3 matrix with rows {m[0]}, {m[1]}, {m[2]}?", det)
    good = sum(1 for d in itertools.product(range(1, 7), repeat=3) if sum(d) % 4 == 0)
    p = Fraction(good, 216)
    add("Three fair six-sided dice are rolled. The probability that their sum is divisible by 4 is p/q in lowest "
        "terms. What is p + q?", p.numerator + p.denominator)
    total = sum(k for k in range(100, 1000) if str(k) == str(k)[::-1] and k % 9 == 0)
    add("What is the sum of all three-digit palindromes that are divisible by 9?", total)
    return out


def language_items():
    rng = random.Random(404)
    out = []

    def add(prompt, answer):
        out.append({"id": f"lang-{len(out) + 1:02d}", "kind": "language", "prompt": prompt + END.format("answer"),
                    "answer": str(answer)})

    s = "The restless librarian rearranged seventeen weathered encyclopedias beneath the eastern stairwell"
    add(f'How many times does the letter "e" appear in this sentence (either case)? "{s}"', s.lower().count("e"))
    words = "quiet harbor lantern orbit meadow copper violin thistle".split()
    add(f"Take the third letter of each of these words, in order, and join them into one string: {', '.join(words)}.",
        "".join(w[2] for w in words))
    w2 = "marble falcon pigment jacket cellar tunnel orchid bishop".split()
    ordered = sorted(w2, key=lambda w: w[::-1])
    add(f"Sort these words alphabetically by their spelling read backwards, then give the fourth word (written "
        f"forwards): {', '.join(w2)}.", ordered[3])
    t = "PHOTOSYNTHESIS"
    r = t[::-1]
    r = "".join(ch for ch in r if ch not in "AEIOU")
    r = r[2:] + r[:2]
    add(f'Start with "{t}". Reverse it. Then delete every vowel (A, E, I, O, U). Then move the first two letters to the '
        f"end. What string results?", r)
    s3 = "Every autumn the quiet orchard fills with ripe apples and our neighbours gather to share warm cider"
    add(f'How many words in this sentence contain exactly two vowel letters (a, e, i, o, u)? "{s3}"',
        sum(1 for w in s3.split() if sum(ch in "aeiou" for ch in w.lower()) == 2))
    names = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay"]
    orders = [p for p in itertools.permutations(names)
              if abs(p.index("Ana") - p.index("Ben")) == 3 and p.index("Cleo") == p.index("Dev") + 1
              and p.index("Eli") < p.index("Ana") and p.index("Fay") not in (0, 5) and p.index("Dev") > p.index("Ben")
              and p.index("Fay") < p.index("Eli")]
    assert len(orders) == 1, orders
    add("Six people stand in a single line, positions 1 (front) to 6. Ana and Ben are exactly three positions apart. "
        "Cleo stands immediately behind Dev. Eli is somewhere in front of Ana. Fay is at neither end and is somewhere "
        "in front of Eli. Dev is somewhere behind Ben. Who is in position 3?", orders[0][2])
    cups = {"red": "coin", "blue": "key", "green": "ring", "white": "bead"}
    moves = [tuple(rng.sample(list(cups), 2)) for _ in range(7)]
    state = dict(cups)
    for x, y in moves:
        state[x], state[y] = state[y], state[x]
    add("Four cups hold one item each: red has a coin, blue has a key, green has a ring, white has a bead. Then these "
        "swaps of contents happen in order: " + "; ".join(f"{x} with {y}" for x, y in moves)
        + ". What item is in the blue cup now?", state["blue"])
    add("Read carefully: 'The painter whom the critic that the mayor admired had insulted sued the gallery.' "
        "Who did the insulting? Answer with one word.", "critic")
    plain = "HORIZON"
    enc = "".join(chr((ord(ch) - 65 + 7) % 26 + 65) for ch in plain)
    add(f'A word was encrypted by shifting every letter forward 7 places in the alphabet (wrapping Z to A). The '
        f'encrypted word is "{enc}". What was the original word?', plain)
    s4 = "stone river cloud ember frost maple ocean pearl"
    seq = s4.split()
    seq = seq[::2] + seq[1::2][::-1]
    add(f"Take the list: {s4}. Make a new list of the words in odd positions (1st, 3rd, ...) followed by the words in "
        f"even positions in reverse order. Then, in that new list, give the word at position 6.", seq[5])
    add("Every glim is a tork. No tork is a vash. Some vash are plins. All plins are glims or vash. Zed is a plin and "
        "is not a vash. Is Zed a tork? Answer yes or no.", "yes")
    w5 = "banana committee bookkeeper mississippi balloon success".split()
    pairs = {w: sum(1 for i in range(len(w) - 1) if w[i] == w[i + 1]) for w in w5}
    add(f"Which of these words has the most places where a letter is immediately repeated (double letters): "
        f"{', '.join(w5)}?", max(pairs, key=pairs.get))
    return out


if __name__ == "__main__":
    math_q, lang_q, know = math_items(), language_items(), mmlu(sys.argv[1], sys.argv[2:])
    # interleave so that a run cut off by its time limit has still seen every kind
    mixed, a, b, c = [], iter(know), iter(math_q), iter(lang_q)
    for _ in range(12):
        mixed += [next(a), next(b), next(a), next(c)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"id": "quick_probe_v1", "items": mixed}, indent=1), encoding="utf-8", newline="\n")
    print(f"{OUT}: {len(mixed)} questions")
    for q in math_q + lang_q:
        print(f"  {q['id']}: {q['answer']}")
