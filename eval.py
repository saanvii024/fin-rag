import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

EVAL_PATH = Path("data/eval_set.json")


def is_hit(hit: dict, item: dict) -> bool:
    if item.get("source") and hit.get("source") != item["source"]:
        return False
    terms = item["must_contain"]
    if isinstance(terms, str):
        terms = [terms]
    text = hit["content"].lower()
    return all(t.lower() in text for t in terms)


def eval_retrieval(retriever, items: list[dict], mode: str, top_k: int = 5) -> tuple[dict, dict]:
    recalls, mrrs, ndcgs = [], [], []
    by_type = defaultdict(lambda: {"r": [], "m": [], "n": []})

    for item in items:
        hits = retriever.search(item["q"], top_k=top_k, mode=mode)
        rank = next((i + 1 for i, h in enumerate(hits) if is_hit(h, item)), None)
        r = 1.0 if rank else 0.0
        m = 1.0 / rank if rank else 0.0
        n = 1.0 / math.log2(rank + 1) if rank else 0.0

        recalls.append(r)
        mrrs.append(m)
        ndcgs.append(n)
        t = item.get("type", "general")
        by_type[t]["r"].append(r)
        by_type[t]["m"].append(m)
        by_type[t]["n"].append(n)

    k = len(items)
    overall = {
        "recall@5": round(sum(recalls) / k, 3),
        "mrr": round(sum(mrrs) / k, 3),
        "ndcg@5": round(sum(ndcgs) / k, 3),
    }
    sliced = {
        t: {
            "n": len(v["r"]),
            "recall@5": round(sum(v["r"]) / len(v["r"]), 3),
            "mrr": round(sum(v["m"]) / len(v["m"]), 3),
        }
        for t, v in sorted(by_type.items())
    }
    return overall, sliced


def call_with_retry(fn, retries: int = 2):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            if "429" in str(e) and attempt < retries:
                time.sleep(30)
                continue
            raise


def judge_answer(judge_llm, question: str, chunks: list[dict], answer: str) -> dict:
    context = "\n\n".join(c["content"][:1200] for c in chunks)
    prompt = (
        "You are a strict financial RAG auditor. Evaluate the answer against the context.\n"
        "1. faithfulness (0.0 to 1.0): every claim/number is backed by context, OR answer refuses when missing.\n"
        "2. refused (true/false): did the answer explicitly state the context lacks the requested info?\n"
        'Return ONLY JSON: {"faithfulness": 0.0, "refused": false, "reason": "short note"}\n\n'
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer: {answer}"
    )
    raw = call_with_retry(lambda: judge_llm.invoke(prompt).content.strip())
    try:
        parsed = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        return {
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "refused": bool(parsed.get("refused", False)),
            "reason": str(parsed.get("reason", "")),
        }
    except Exception:
        return {"faithfulness": 0.0, "refused": False, "reason": f"parse error: {raw[:80]}"}


def eval_end_to_end(answerable: list[dict], unanswerable: list[dict], n_ans: int = 8, n_unans: int = 6):
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler
    from agent import graph

    load_dotenv(override=True)
    judge_llm = ChatOpenAI(
        model=os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b"),
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
    )

    sample = answerable[:n_ans] + unanswerable[:n_unans]
    use_lf = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    langfuse = get_client() if use_lf else None

    faith_scores = []
    ans_refused, ans_total = 0, 0
    refusal_hits, unans_total = 0, 0

    for idx, item in enumerate(sample, 1):
        handler = CallbackHandler() if use_lf else None
        config = {"callbacks": [handler]} if handler else {}
        out = call_with_retry(lambda: graph.invoke({"question": item["q"]}, config=config))
        verdict = judge_answer(judge_llm, item["q"], out["chunks"], out["answer"])

        faith_scores.append(verdict["faithfulness"])
        tag = "ANS" if item["answerable"] else "UNANS"
        if item["answerable"]:
            ans_total += 1
            if verdict["refused"]:
                ans_refused += 1
        else:
            unans_total += 1
            if verdict["refused"]:
                refusal_hits += 1

        print(f"  [{idx}/{len(sample)} {tag}] faith={verdict['faithfulness']:.2f} refused={verdict['refused']} | {item['q']}")

        if langfuse and handler and handler.last_trace_id:
            langfuse.create_score(
                name="faithfulness",
                value=verdict["faithfulness"],
                trace_id=handler.last_trace_id,
                data_type="NUMERIC",
                comment=verdict["reason"],
            )

        if idx < len(sample):
            time.sleep(20)

    if langfuse:
        langfuse.flush()
    print(f"\nAvg faithfulness (n={len(sample)}, judge=qwen3.8-27b): {sum(faith_scores) / len(faith_scores):.3f}")
    if ans_total:
        print(f"False refusal rate on answerable: {ans_refused}/{ans_total} ({ans_refused / ans_total:.1%})")
    if unans_total:
        print(f"Refusal accuracy on unanswerable: {refusal_hits}/{unans_total} ({refusal_hits / unans_total:.1%})")


if __name__ == "__main__":
    from retriever import HybridRetriever

    dataset = json.loads(EVAL_PATH.read_text())
    answerable = [d for d in dataset if d.get("answerable", True)]
    unanswerable = [d for d in dataset if not d.get("answerable", True)]
    print(f"Loaded {len(answerable)} answerable + {len(unanswerable)} unanswerable queries\n")

    retriever = HybridRetriever()
    print("| Mode | Recall@5 | MRR | nDCG@5 |")
    print("|---|---|---|---|")
    for mode in ("naive", "hybrid", "rerank"):
        overall, sliced = eval_retrieval(retriever, answerable, mode)
        print(f"| {mode} | {overall['recall@5']:.3f} | {overall['mrr']:.3f} | {overall['ndcg@5']:.3f} |")
        if mode in ("naive", "rerank"):
            slice_str = " | ".join(f"{t}(n={s['n']}): R={s['recall@5']:.2f}, MRR={s['mrr']:.2f}" for t, s in sliced.items())
            print(f"  -> {mode} slices: {slice_str}")

    print("\nRunning cross-model LLM-as-a-judge (qwen/qwen3.8-27b)...")
    eval_end_to_end(answerable, unanswerable)
