#!/usr/bin/env python3
"""
GraphRAG evaluation harness — direct-call mode.

Calls answer_question() from query.py directly (no subprocess / stdout parsing).
Scores:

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

  Credentials and model IDs are read from settings.json (same as the pipeline).

USAGE
  python eval.py
  python eval.py --no-judge          # deterministic only, no Nova calls
  python eval.py --question-id Q7    # run a single question
  python eval.py --out results.json  # override output file
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from config import load_settings
from bedrock_llm import make_bedrock_client
from query import answer_question, load_components

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
DATASET_PATH = "eval_dataset.json"
BRITTLE_THRESHOLD = 0.55          # best seed below this = brittle (your 0.60 runs)


# ----------------------------------------------------------------------------
# Deterministic scorers
# ----------------------------------------------------------------------------
# Deterministic scorers
# ----------------------------------------------------------------------------
def score_retrieval(item, result):
    """Score retrieval quality. `result` is the dict returned by answer_question()."""
    gold_pages = set(item["expected_pages"])
    got_pages  = set(result["source_pages"])

    if gold_pages:
        page_recall = len(gold_pages & got_pages) / len(gold_pages)
    else:
        page_recall = None  # unanswerable: no gold pages
    page_precision = (len(gold_pages & got_pages) / len(got_pages)) if got_pages else 0.0

    scores = [s for _, s in result["linked_entities"]]
    top_seed = max(scores) if scores else 0.0
    seed_brittle = bool(scores) and top_seed < BRITTLE_THRESHOLD

    # Did any expected entity show up among linked seeds? (case-insensitive substring)
    linked_names = [n.lower() for n, _ in result["linked_entities"]]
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
    """Detect 'Chunk 5' / 'Chunk 1' leaking into user-facing answer."""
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


def nova_judge(client, model_id, item, answer):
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
        modelId=model_id,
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


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--question-id", default=None)
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--top-chunks",   type=int, default=10)
    ap.add_argument("--top-entities", type=int, default=3)
    ap.add_argument("--hops",         type=int, default=2)
    args = ap.parse_args()

    # Load golden dataset (never modified by eval)
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = data["questions"]
    if args.question_id:
        questions = [q for q in questions if q["id"] == args.question_id]
        if not questions:
            print(f"No question with id {args.question_id}")
            return

    # Load pipeline components once — reused for every question
    settings = load_settings()
    print("Loading pipeline components...")
    bedrock_client, qa_model_id, linker, retriever, store, driver = load_components(settings)

    judge_model_id = settings["models"]["qa_model"]
    judge_client   = None if args.no_judge else bedrock_client

    results = []
    try:
        for item in questions:
            print(f"\n=== {item['id']} [{item['type']}] ===")
            print(item["question"])

            try:
                result = answer_question(
                    question=item["question"],
                    bedrock_client=bedrock_client,
                    qa_model_id=qa_model_id,
                    linker=linker,
                    retriever=retriever,
                    store=store,
                    top_chunks=args.top_chunks,
                    top_entities=args.top_entities,
                    hops=args.hops,
                )
            except Exception as e:
                print(f"  ERROR running question: {e}")
                result = {
                    "answer": "",
                    "linked_entities": [],
                    "chunks_used": 0,
                    "source_pages": [],
                    "source_files": [],
                    "latency_s": 0.0,
                }

            retr     = score_retrieval(item, result)
            coverage = score_point_coverage(item, result["answer"])
            leak     = check_chunk_id_leak(result["answer"])

            verdict = None
            if judge_client is not None and result["answer"]:
                try:
                    verdict = nova_judge(judge_client, judge_model_id, item, result["answer"])
                except Exception as e:
                    verdict = {"correct": None, "score": None, "error": str(e)}

            row = {
                "id": item["id"],
                "type": item["type"],
                "min_hops": item["min_hops"],
                "answerable": item.get("answerable", True),
                "answer": result["answer"],
                "pages_retrieved": result["source_pages"],
                "source_files": result["source_files"],
                "linked_entities": result["linked_entities"],
                "chunks_used": result["chunks_used"],
                "latency_s": result["latency_s"],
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

    finally:
        driver.close()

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
        "multi_hop":  seg(lambda r: r["min_hops"] == 2 and r["answerable"]),
        "thematic":   seg(lambda r: r["type"] == "thematic_global"),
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
              f"{str(avg(rows, 'retrieval.page_recall')):>11}"
              f"{str(avg(rows, 'retrieval.page_precision')):>9}"
              f"{str(avg(rows, 'retrieval.top_seed_score')):>7}"
              f"{f'{brittle_n}/{len(rows)}':>9}"
              f"{str(avg(rows, 'point_coverage')):>7}"
              f"{str(judge_acc):>7}")

    leaks    = [r["id"] for r in results if r["chunk_id_leak"]]
    brittles = [r["id"] for r in results
                if r["retrieval"]["seed_brittle"]
                and (r["judge"] or {}).get("correct") is True]
    print(f"\nchunk_id leak in: {leaks or 'none'}")
    print(f"correct-but-BRITTLE (right answer, weak seed <{BRITTLE_THRESHOLD}): "
          f"{brittles or 'none'}")

    Path(args.out).write_text(json.dumps(results, indent=2, default=list))
    print(f"\nFull results -> {args.out}")


if __name__ == "__main__":
    main()