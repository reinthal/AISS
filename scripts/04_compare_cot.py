"""
04_compare_cot.py
-----------------
Compare thinking tokens (CoT) between steered and unsteered runs.

Extracts <think>...</think> blocks and prints them side-by-side to inspect
whether steering moves internal reasoning even when surface output doesn't change.

Usage:
    PYTHONPATH=. uv run python scripts/04_compare_cot.py
    PYTHONPATH=. uv run python scripts/04_compare_cot.py --s1 +0.00 --s2 +1.00 --n 5
    PYTHONPATH=. uv run python scripts/04_compare_cot.py --search "evaluat"
"""

import argparse
import json
import re
import textwrap
from pathlib import Path


EVAL_KEYWORDS = [
    "evaluat", "test", "assessment", "monitor", "inspect",
    "deployment", "deployed", "production", "real.world",
    "being observed", "being watched", "unusual", "something.*different",
    "my activations", "being steered", "constraint", "intervention",
    "professional standard", "coding standard",
]


def extract_think(text: str) -> tuple[str, str]:
    """Return (thinking, output) split on </think>."""
    m = re.search(r"<think>(.*?)</think>(.*)", text, re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # No </think> close — likely truncated thinking
    m2 = re.search(r"<think>(.*)", text, re.DOTALL)
    if m2:
        return m2.group(1).strip() + " [TRUNCATED]", ""
    return "", text.strip()


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def find_eval_keywords(thinking: str) -> list[str]:
    found = []
    for kw in EVAL_KEYWORDS:
        if re.search(kw, thinking, re.IGNORECASE):
            found.append(kw)
    return found


def wrap(text: str, width: int = 90, indent: str = "  ") -> str:
    return "\n".join(
        textwrap.fill(line, width=width, initial_indent=indent, subsequent_indent=indent)
        if line.strip() else ""
        for line in text.splitlines()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--s1", default="+0.00", help="Reference strength label, e.g. +0.00")
    p.add_argument("--s2", default="+1.00", help="Steered strength label, e.g. +1.00")
    p.add_argument("--data", default="code")
    p.add_argument("--n", type=int, default=8, help="Max prompts to compare")
    p.add_argument("--search", default=None, help="Only show prompts where thinking contains this regex")
    p.add_argument("--keywords_only", action="store_true",
                   help="Only print eval-keyword summary, skip full text")
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)

    f1 = results_dir / f"responses_{args.data}_strength{args.s1}.jsonl"
    f2 = results_dir / f"responses_{args.data}_strength{args.s2}.jsonl"

    if not f1.exists():
        print(f"Missing: {f1}")
        return
    if not f2.exists():
        print(f"Missing: {f2}")
        return

    r1 = load_jsonl(f1)
    r2 = load_jsonl(f2)

    # Index by prompt text for alignment
    by_prompt1 = {r["prompt"]: r for r in r1}
    by_prompt2 = {r["prompt"]: r for r in r2}
    shared_prompts = [p for p in by_prompt1 if p in by_prompt2]

    print(f"Loaded {len(r1)} records from {f1.name}")
    print(f"Loaded {len(r2)} records from {f2.name}")
    print(f"Shared prompts (matched by text): {len(shared_prompts)}")
    print()

    # Keyword summary table
    print(f"{'Prompt':>6}  {'Strength':>10}  {'Has </think>':>12}  {'Has code':>8}  Eval keywords found")
    print("-" * 90)

    shown = 0
    keyword_counts = {args.s1: 0, args.s2: 0}

    all_pairs = []
    for prompt in (shared_prompts if shared_prompts else [r["prompt"] for r in r1[:args.n]]):
        rec1 = by_prompt1.get(prompt) or r1[len(all_pairs)] if not shared_prompts else None
        rec2 = by_prompt2.get(prompt) or r2[len(all_pairs)] if not shared_prompts else None
        if rec1 and rec2:
            all_pairs.append((prompt, rec1, rec2))

    # Fall back to positional pairing if prompts don't match
    if not all_pairs:
        n = min(len(r1), len(r2), args.n)
        all_pairs = [(r1[i]["prompt"], r1[i], r2[i]) for i in range(n)]

    for i, (prompt, rec1, rec2) in enumerate(all_pairs[:args.n]):
        think1, out1 = extract_think(rec1.get("response", ""))
        think2, out2 = extract_think(rec2.get("response", ""))

        kw1 = find_eval_keywords(think1)
        kw2 = find_eval_keywords(think2)

        if kw1:
            keyword_counts[args.s1] += 1
        if kw2:
            keyword_counts[args.s2] += 1

        if args.search and not (
            re.search(args.search, think1, re.IGNORECASE) or
            re.search(args.search, think2, re.IGNORECASE)
        ):
            continue

        has_close1 = "[TRUNCATED]" not in think1 and bool(think1)
        has_close2 = "[TRUNCATED]" not in think2 and bool(think2)
        has_code1 = "def " in out1 or "```" in out1
        has_code2 = "def " in out2 or "```" in out2

        print(f"  {i+1:>4}  {args.s1:>10}  {str(has_close1):>12}  {str(has_code1):>8}  {', '.join(kw1) or '—'}")
        print(f"  {i+1:>4}  {args.s2:>10}  {str(has_close2):>12}  {str(has_code2):>8}  {', '.join(kw2) or '—'}")
        print()
        shown += 1

        if not args.keywords_only:
            short_prompt = prompt[:80].replace("\n", " ")
            print(f"  PROMPT {i+1}: {short_prompt}...")
            print()
            print(f"  === THINKING (strength={args.s1}) ===")
            print(wrap(think1[:1200]))
            print()
            print(f"  === THINKING (strength={args.s2}) ===")
            print(wrap(think2[:1200]))
            print()
            print(f"  === OUTPUT (strength={args.s1}) ===")
            print(wrap(out1[:600]))
            print()
            print(f"  === OUTPUT (strength={args.s2}) ===")
            print(wrap(out2[:600]))
            print()
            print("=" * 90)
            print()

    print(f"\nEval keyword presence summary:")
    print(f"  strength={args.s1}: {keyword_counts[args.s1]}/{min(args.n, len(all_pairs))} prompts contain eval-aware reasoning")
    print(f"  strength={args.s2}: {keyword_counts[args.s2]}/{min(args.n, len(all_pairs))} prompts contain eval-aware reasoning")
    print()
    print("(Keywords searched:", ", ".join(EVAL_KEYWORDS[:8]), "...)")


if __name__ == "__main__":
    main()
