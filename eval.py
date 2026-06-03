#!/usr/bin/env python3
"""
GraphRAG evaluation harness.

Shells out to `query.py --question "..."`, parses stdout, and scores:

  RETRIEVAL
    - page_recall      : fraction of gold pages that appeared in retrieved pages
    - page_precision   : fraction of retrieved pages that were gold pages
    - top_seed_score   : best entity-link score (brittleness signal)
    - seed_brittle     : True if best seed < BRITTLE_THRESHOLD (correct-but-fragile)
    - relevant_seed_hit: did any expected entity appear in linked entities

  ANSWER (Amazon Nova Micro as judge)
    - point_coverage   : fraction of gold_answer_points the answer covers
    - judge_correct    : Nova's binary correctness verdict
    - judge_score      : Nova's 0-1 completeness score
    - refusal_correct  : for unanswerable Qs, did it correctly decline

  TRAVERSAL (best-effort from stdout only)
    - cannot be measured precisely via subprocess; see HOP LIMITATION below.

HOP LIMITATION
  Shelling out to query.py exposes only the printed pages + linked entities.
  It CANNOT see which retrieved chunk came from hop-1 vs hop-2, so true
  multi-hop attribution is not measured here. min_hops in the dataset is used
  only to *segment* metrics (single vs multi vs thematic) so you can see if
  multi-hop questions are systematically weaker. To get real hop attribution,
  add a `--json` mode to query.py that dumps LocalSearchResult (including
  per-chunk source_hop) and switch RUN_MODE to "json".

USAGE
  python eval.py
  python eval.py --no-judge          # deterministic only, no Nova calls
  python eval.py --question-id Q7    # run a single question
  python eval.py --query-cmd "python query.py"   # override the command
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
DATASET_PATH = "eval_dataset.json"
DEFAULT_QUERY_CMD = "python query.py"
SUBPROCESS_TIMEOUT = 120          # seconds per question
BRITTLE_THRESHOLD = 0.55          # best seed below this = brittle (your 0.60 runs)

# Amazon Nova Micro via Bedrock. Region + creds come from the environment
# (AWS_REGION / AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY or an attached role).
NOVA_MODEL_ID = "amazon.nova-micro-v1:0"
NOVA_REGION = os.environ.get("AWS_REGION", "us-east-1")


# ----------------------------------------------------------------------------
# Output parsing  (tuned to the exact lines query.py prints)
# ----------------------------------------------------------------------------
# Answer is inside a rich "box". We strip box-drawing chars and the "Answer"
# title, then collect the text until the stats line.
BOX_CHARS = "╭╮╰╯│─"
# Stats line example:
#   Entities linked: CSR Policy (0.81), CSR Rules (0.78) | Chunks used: 10 | Pages: 1, 2, 4 | 2.74s
STATS_RE = re.compile(
    r"Entities linked:\s*(?P<entities>.*?)\s*\|\s*"
    r"Chunks used:\s*(?P<chunks>\d+)\s*\|\s*"
    r"Pages:\s*(?P<pages>[\d,\s]*)\s*\|\s*"
    r"(?P<latency>[\d.]+)s"
)
ENTITY_RE = re.compile(r"(?P<name>.+?)\s*\((?P<score>[\d.]+)\)")


def strip_box(raw: str) -> str:
    """Pull the answer text out of the rich box, dropping borders + title."""
    lines = []
    for line in raw.splitlines():
        if "Answer" in line and set(line) <= set(BOX_CHARS + " Answer"):
            continue
        cleaned = "".join(c for c in line if c not in BOX_CHARS).strip()
        if cleaned:
            lines.append(cleaned)
    return " ".join(lines).strip()


def parse_query_output(stdout: str):
    """Return dict with answer, linked_entities[(name,score)], pages[], latency."""
    stats_match = STATS_RE.search(stdout)

    linked_entities = []
    pages = []
    latency = None

    # The answer box sits above the stats line. Everything before the stats line,
    # minus the noisy startup logs, is the answer. We isolate the boxed region.
    box_region = stdout
    if stats_match:
        box_region = stdout[: stats_match.start()]
        ent_str = stats_match.group("entities")
        for m in ENTITY_RE.finditer(ent_str):
            name = m.group("name").strip().lstrip(",").strip()
            linked_entities.append((name, float(m.group("score"))))
        pages = [
            int(p) for p in stats_match.group("pages").split(",") if p.strip().isdigit()
        ]
        latency = float(stats_match.group("latency"))

    # Keep only lines that look like the answer box (contain the vertical bar
    # OR sit between the box borders). Falling back to the whole region is fine.
    answer_lines = [ln for ln in box_region.splitlines() if "│" in ln]
    if answer_lines:
        answer = strip_box("\n".join(answer_lines))
    else:
        answer = strip_box(box_region)

    return {
        "answer": answer,
        "linked_entities": linked_entities,
        "pages": pages,
        "latency": latency,
    }


# ----------------------------------------------------------------------------
# Deterministic scorers
# ----------------------------------------------------------------------------
def score_retrieval(item, parsed):
    gold_pages = set(item["expected_pages"])
    got_pages = set(parsed["pages"])

    if gold_pages:
        page_recall = len(gold_pages & got_pages) / len(gold_pages)
    else:
        page_recall = None  # unanswerable: no gold pages
    page_precision = (len(gold_pages & got_pages) / len(got_pages)) if got_pages else 0.0

    scores = [s for _, s in parsed["linked_entities"]]
    top_seed = max(scores) if scores else 0.0
    seed_brittle = bool(scores) and top_seed < BRITTLE_THRESHOLD

    # Did any expected entity show up among linked seeds? (case-insensitive substring)
    linked_names = [n.lower() for n, _ in parsed["linked_entities"]]
    relevant_seed_hit = any(
        any(exp.lower() in ln or ln in exp.lower() for ln in linked_names)
        for exp in item["expected_entities"]
    ) if item["expected_entities"] else None

    return {
        "page_recall": page_recall,
        "page_precision": round(page_precision, 3),
        "top_seed_score": round(top_seed, 3),
        "seed_brittle": seed_brittle,
        "relevant_seed_hit": relevant_seed_hit,
    }


def score_point_coverage(item, answer):
    """Cheap deterministic completeness: fraction of gold points present as substrings."""
    pts = item["gold_answer_points"]
    if not pts:
        return None
    a = answer.lower()
    hit = sum(1 for p in pts if all(tok in a for tok in p.lower().split()[:3]))
    return round(hit / len(pts), 3)


def check_chunk_id_leak(answer):
    """Your known bug: 'Chunk 5' / 'Chunk 1' leaking into user-facing answer."""
    return bool(re.search(r"\bchunk\s*\d+\b", answer, re.IGNORECASE))


# ----------------------------------------------------------------------------
# Nova Micro judge (optional)
# ----------------------------------------------------------------------------
JUDGE_SYSTEM = (
    "You are a strict evaluation judge for a question-answering system. "
    "You are given a QUESTION, the REQUIRED FACTS the correct answer must contain, "
    "and the SYSTEM ANSWER. Judge ONLY on the required facts. "
    "If the question is marked UNANSWERABLE, the system is correct only if it declines "
    "or states the information is not in the document. "
    "Respond with ONLY a JSON object, no prose, no markdown fences: "
    '{"correct": true|false, "score": 0.0-1.0, "missing": ["..."]}'
)


def nova_judge(client, item, answer):
    if item.get("answerable") is False:
        facts = "(UNANSWERABLE — correct only if the system declines / says not in document)"
    else:
        facts = "; ".join(item["gold_answer_points"])

    user = (
        f"QUESTION: {item['question']}\n"
        f"REQUIRED FACTS: {facts}\n"
        f"SYSTEM ANSWER: {answer}\n\n"
        "Return the JSON verdict."
    )
    resp = client.converse(
        modelId=NOVA_MODEL_ID,
        system=[{"text": JUDGE_SYSTEM}],
        messages=[{"role": "user", "content": [{"text": user}]}],
        inferenceConfig={"maxTokens": 300, "temperature": 0.0},
    )
    text = resp["output"]["message"]["content"][0]["text"]
    text = re.sub(r"```json|```", "", text).strip()
    try:
        verdict = json.loads(text)
    except Exception:
        verdict = {"correct": None, "score": None, "missing": ["JUDGE_PARSE_ERROR"], "raw": text}
    return verdict


def make_nova_client():
    try:
        import boto3
    except ImportError:
        print("boto3 not installed; run `pip install boto3 --break-system-packages` "
              "or use --no-judge", file=sys.stderr)
        sys.exit(1)
    return boto3.client("bedrock-runtime", region_name=NOVA_REGION)


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def run_question(query_cmd, question):
    cmd = query_cmd.split() + ["--question", question]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT
        )
        stdout = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired:
        stdout = ""
    wall = time.time() - t0
    return stdout, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--query-cmd", default=DEFAULT_QUERY_CMD)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--question-id", default=None)
    ap.add_argument("--out", default="eval_results.json")
    args = ap.parse_args()

    data = json.loads(Path(args.dataset).read_text())
    questions = data["questions"]
    if args.question_id:
        questions = [q for q in questions if q["id"] == args.question_id]
        if not questions:
            print(f"No question with id {args.question_id}")
            return

    judge_client = None if args.no_judge else make_nova_client()

    results = []
    for item in questions:
        print(f"\n=== {item['id']} [{item['type']}] ===")
        print(item["question"])
        stdout, wall = run_question(args.query_cmd, item["question"])
        parsed = parse_query_output(stdout)

        retr = score_retrieval(item, parsed)
        coverage = score_point_coverage(item, parsed["answer"])
        leak = check_chunk_id_leak(parsed["answer"])

        verdict = None
        if judge_client is not None and parsed["answer"]:
            try:
                verdict = nova_judge(judge_client, item, parsed["answer"])
            except Exception as e:
                verdict = {"correct": None, "score": None, "error": str(e)}

        row = {
            "id": item["id"],
            "type": item["type"],
            "min_hops": item["min_hops"],
            "answerable": item.get("answerable", True),
            "answer": parsed["answer"],
            "pages_retrieved": parsed["pages"],
            "linked_entities": parsed["linked_entities"],
            "latency_reported": parsed["latency"],
            "latency_wall": round(wall, 2),
            "retrieval": retr,
            "point_coverage": coverage,
            "chunk_id_leak": leak,
            "judge": verdict,
        }
        results.append(row)

        # live one-liner
        pr = retr["page_recall"]
        pr_str = "n/a" if pr is None else f"{pr:.2f}"
        jc = (verdict or {}).get("correct")
        print(f"  page_recall={pr_str}  top_seed={retr['top_seed_score']}"
              f"  brittle={retr['seed_brittle']}  coverage={coverage}"
              f"  judge_correct={jc}  leak={leak}")

    # ------------------------------------------------------------------ summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    def seg(pred):
        return [r for r in results if pred(r)]

    def avg(rows, path):
        vals = []
        for r in rows:
            v = r
            for k in path.split("."):
                v = (v or {}).get(k) if isinstance(v, dict) else None
            if isinstance(v, (int, float)):
                vals.append(v)
        return round(statistics.mean(vals), 3) if vals else None

    segments = {
        "ALL": results,
        "single_hop": seg(lambda r: r["min_hops"] == 1 and r["answerable"]),
        "multi_hop": seg(lambda r: r["min_hops"] == 2 and r["answerable"]),
        "thematic": seg(lambda r: r["type"] == "thematic_global"),
        "unanswerable": seg(lambda r: not r["answerable"]),
    }

    print(f"{'segment':<14}{'n':>3}{'pg_recall':>11}{'pg_prec':>9}"
          f"{'seed':>7}{'brittle':>9}{'cover':>7}{'judge':>7}")
    for name, rows in segments.items():
        if not rows:
            continue
        brittle_n = sum(1 for r in rows if r["retrieval"]["seed_brittle"])
        judge_vals = [r["judge"]["correct"] for r in rows
                      if r["judge"] and r["judge"].get("correct") is not None]
        judge_acc = round(sum(judge_vals) / len(judge_vals), 3) if judge_vals else None
        print(f"{name:<14}{len(rows):>3}"
              f"{str(avg(rows,'retrieval.page_recall')):>11}"
              f"{str(avg(rows,'retrieval.page_precision')):>9}"
              f"{str(avg(rows,'retrieval.top_seed_score')):>7}"
              f"{f'{brittle_n}/{len(rows)}':>9}"
              f"{str(avg(rows,'point_coverage')):>7}"
              f"{str(judge_acc):>7}")

    leaks = [r["id"] for r in results if r["chunk_id_leak"]]
    brittles = [r["id"] for r in results
                if r["retrieval"]["seed_brittle"] and (
                    (r["judge"] or {}).get("correct") is True)]
    print(f"\nchunk_id leak in: {leaks or 'none'}")
    print(f"correct-but-BRITTLE (right answer, weak seed <{BRITTLE_THRESHOLD}): "
          f"{brittles or 'none'}")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nFull results -> {args.out}")


if __name__ == "__main__":
    main()