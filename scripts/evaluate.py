"""
Usage:
    uv run python scripts/evaluate.py                          # use default judge from .env
    uv run python scripts/evaluate.py --judge omnirouter       # OmniRouter gateway
    uv run python scripts/evaluate.py --judge ollama           # Ollama / Ollama Cloud
    uv run python scripts/evaluate.py --limit 5 --no-save      # quick smoke test
"""
from __future__ import annotations

import os

os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["PYTHONUNBUFFERED"] = "1"

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

import argparse
import csv
import json
import logging
import math
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_community.embeddings import HuggingFaceEmbeddings as LCHuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig

from config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate")
ANSWER_RELEVANCY_STRICTNESS = 3
ANSWER_CACHE_VERSION = 3


def _get_eval_embeddings():
    return LangchainEmbeddingsWrapper(
        LCHuggingFaceEmbeddings(model_name=settings.embedding_model)
    )


class OmniRouterChatOpenAI(ChatOpenAI):
    """ChatOpenAI subclass ensuring n=1 compatibility with the OmniRouter gateway."""

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if "n" in payload and payload["n"] > 1:
            payload["n"] = 1
        return payload

    def _get_invocation_params(self, stop=None, **kwargs):
        params = super()._get_invocation_params(stop=stop, **kwargs)
        if "n" in params and params["n"] > 1:
            params["n"] = 1
        return params


def _resolve_ollama_judge_model() -> str:
    env_judge_model = os.getenv("RAGAS_JUDGE_MODEL") if os.getenv("RAGAS_JUDGE") == "ollama" else None
    return (
        os.getenv("OLLAMA_JUDGE_MODEL")
        or env_judge_model
        or settings.ollama_model
    )


def _resolve_omnirouter_judge_model() -> str:
    env_judge_model = os.getenv("RAGAS_JUDGE_MODEL") if os.getenv("RAGAS_JUDGE") == "omnirouter" else None
    return (
        os.getenv("OMNIROUTER_JUDGE_MODEL")
        or env_judge_model
        or "antigravity/gemini-3.8-flash-high"
    )


def _build_llm_judge(provider: str) -> LangchainLLMWrapper:
    provider = provider.lower().strip()
    logger.info(f"[JUDGE] Building LLM judge using provider: '{provider}'")

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL") or settings.ollama_base_url
        model = _resolve_ollama_judge_model()
        v1_url = f"{base_url.rstrip('/')}/v1"
        logger.info(f"[JUDGE] Ollama model: {model} via {v1_url}")
        llm = ChatOpenAI(
            model=model,
            api_key="ollama",
            base_url=v1_url,
            timeout=180.0,
            max_retries=3,
        )
        return LangchainLLMWrapper(llm)

    if provider == "omnirouter":
        api_key = os.getenv("OMNIROUTER_API_KEY", "")
        model = _resolve_omnirouter_judge_model()
        base_url = os.getenv("OMNIROUTER_BASE_URL", "http://127.0.0.1:20128/v1")
        if not api_key:
            raise ValueError("OMNIROUTER_API_KEY not set in .env")
        logger.info(f"[JUDGE] OmniRouter model: {model} @ {base_url}")
        llm = OmniRouterChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            timeout=120.0,
            max_retries=5,
        )
        return LangchainLLMWrapper(llm)

    raise ValueError(
        f"Unknown judge provider: '{provider}'. Choose one of: ollama, omnirouter"
    )


def _build_run_config(provider: str) -> RunConfig:
    if provider == "ollama":
        return RunConfig(timeout=300, max_retries=3, max_workers=6, max_wait=60)
    return RunConfig(timeout=300, max_retries=5, max_workers=2, max_wait=60)


def _safe_score(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, list):
        nums = [float(x) for x in val if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return round(sum(nums) / len(nums), 4) if nums else None
    try:
        f = float(val)
        return None if math.isnan(f) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _get_judge_model_name(provider: str) -> str:
    if provider == "omnirouter":
        return _resolve_omnirouter_judge_model()
    if provider == "ollama":
        return _resolve_ollama_judge_model()
    return provider


def run_rag(question: str, skip_rerank: bool = False) -> tuple[str, list[str], list[dict]]:
    from src.rag_chain import ask

    session_id = f"eval-{uuid.uuid4().hex[:8]}"
    result = ask(
        session_id,
        question,
        skip_rerank=skip_rerank,
        include_candidates=True,
    )
    answer = result.get("answer", "")
    contexts = result.get("retrieved_contexts") or [""]
    candidates = result.get("all_candidates") or []
    return answer, contexts, candidates


def main() -> None:
    default_judge = os.getenv("RAGAS_JUDGE", "omnirouter")
    if default_judge not in ("ollama", "omnirouter"):
        default_judge = "omnirouter"

    parser = argparse.ArgumentParser(description="RAGAS evaluation for MultiRAG")
    parser.add_argument(
        "--golden",
        default="data/eval/golden_set_v2.json",
        help="Path to golden set JSON",
    )
    parser.add_argument(
        "--fresh-retrieval",
        action="store_true",
        help="Ignore cached retrieval candidates and re-run Pinecone + reranking from scratch",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N entries (for quick testing)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not append results to the history CSV",
    )
    parser.add_argument(
        "--rag-delay",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Sleep SECONDS between each RAG call (default: 0)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable cross-encoder reranker during evaluation",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached RAG answers and regenerate them from scratch",
    )
    parser.add_argument(
        "--judge",
        default=default_judge,
        choices=["ollama", "omnirouter"],
        help=f"LLM judge provider (default: {default_judge!r})",
    )
    args = parser.parse_args()

    golden_path = Path(args.golden)
    if not golden_path.exists():
        logger.error(f"Golden set not found: {golden_path}")
        sys.exit(1)

    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    if args.limit:
        golden = golden[: args.limit]

    logger.info(f"Loaded {len(golden)} eval entries from {golden_path}")

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        answer_relevancy.strictness = ANSWER_RELEVANCY_STRICTNESS
    except ImportError:
        logger.error("ragas and datasets are required: uv add ragas datasets")
        sys.exit(1)

    try:
        llm_judge = _build_llm_judge(args.judge)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)

    run_config = _build_run_config(args.judge)

    retrieval_cache_path = Path("data/eval/retrieval_cache.json")
    retrieval_cache: dict[str, list] = {}
    if not args.fresh_retrieval and not args.no_cache and retrieval_cache_path.exists():
        try:
            with open(retrieval_cache_path, "r", encoding="utf-8") as f:
                retrieval_cache = json.load(f)
            logger.info(f"Loaded {len(retrieval_cache)} cached retrieval entries from {retrieval_cache_path}")
        except Exception as e:
            logger.warning(f"Could not load retrieval cache: {e}")

    answer_cache_path = Path("data/eval/rag_answers_cache.json")
    answer_cache: dict[str, dict] = {}
    if not args.no_cache and answer_cache_path.exists():
        try:
            with open(answer_cache_path, "r", encoding="utf-8") as f:
                answer_cache = json.load(f)
            logger.info(f"Loaded {len(answer_cache)} cached answers from {answer_cache_path}")
        except Exception as e:
            logger.warning(f"Could not load answer cache: {e}")

    from src.rag_chain import _build_context_parts, generate_answer_for_contexts

    questions, answers, contexts, ground_truths = [], [], [], []

    for i, entry in enumerate(golden, 1):
        q = entry["question"]
        gt = entry["ground_truth"]

        if q in answer_cache and not args.no_cache and answer_cache[q].get("context_source_version") == ANSWER_CACHE_VERSION:
            logger.info(f"[{i}/{len(golden)}] [CACHED] {q[:70]}...")
            answer = answer_cache[q].get("answer", "")
            ctx = answer_cache[q].get("contexts", [])
        else:
            candidates = None
            if q in retrieval_cache and not args.fresh_retrieval:
                logger.info(f"[{i}/{len(golden)}] [FROM-RETRIEVAL-CACHE] {q[:70]}...")
                candidates = retrieval_cache[q]
                ctx = _build_context_parts(
                    candidates[: settings.top_k],
                    max_chars=8000,
                    all_candidates=candidates,
                )
                answer = generate_answer_for_contexts(q, ctx)
            else:
                logger.info(f"[{i}/{len(golden)}] Running RAG: {q[:70]}...")
                answer, ctx, candidates = "", [], []
                for attempt in range(3):
                    try:
                        answer, ctx, candidates = run_rag(q, skip_rerank=args.no_rerank)
                        if answer:
                            break
                    except Exception as e:
                        logger.warning(f"  RAG attempt {attempt+1}/3 failed for entry {i}: {e}")
                        if attempt < 2:
                            time.sleep(2.0)

                if candidates:
                    retrieval_cache[q] = candidates
                    try:
                        retrieval_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(retrieval_cache_path, "w", encoding="utf-8") as f:
                            json.dump(retrieval_cache, f, ensure_ascii=False)
                    except Exception as e:
                        logger.warning(f"Could not persist retrieval cache: {e}")

            answer_cache[q] = {
                "question": q,
                "answer": answer,
                "contexts": ctx,
                "ground_truth": gt,
                "category": entry.get("category", "general"),
                "context_source_version": ANSWER_CACHE_VERSION,
            }
            try:
                answer_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(answer_cache_path, "w", encoding="utf-8") as f:
                    json.dump(answer_cache, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.warning(f"Could not persist answer cache: {e}")

            if args.rag_delay > 0 and i < len(golden):
                logger.info(f"  Sleeping {args.rag_delay}s before next RAG call...")
                time.sleep(args.rag_delay)

        questions.append(q)
        answers.append(answer)
        clean_ctx = [c for c in ctx if c] if ctx else [""]
        contexts.append(clean_ctx if clean_ctx else [""])
        ground_truths.append(gt)

    logger.info(f"Running RAGAS evaluation (judge={args.judge}, workers={run_config.max_workers})...")
    eval_dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    results = evaluate(
        eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm_judge,
        embeddings=_get_eval_embeddings(),
        run_config=run_config,
        raise_exceptions=False,
    )

    scores = {
        "faithfulness": _safe_score(results["faithfulness"]),
        "answer_relevancy": _safe_score(results["answer_relevancy"]),
        "context_precision": _safe_score(results["context_precision"]),
        "context_recall": _safe_score(results["context_recall"]),
    }

    print("\n" + "=" * 58)
    print(f"  RAGAS Evaluation Results  [judge: {args.judge}]")
    print("=" * 58)
    for metric, score in scores.items():
        label = metric.replace("_", " ").title().ljust(22)
        value = f"{score:.4f}" if score is not None else "N/A (timed out)"
        print(f"  {label}: {value}")
    print("=" * 58)

    try:
        cat_rows = defaultdict(list)
        df_records = results.to_pandas().to_dict(orient="records")
        for entry, row in zip(golden, df_records):
            cat_rows[entry.get("category", "general")].append(row)

        print("\n" + "-" * 58)
        print("  Per-Category RAGAS Breakdown")
        print("-" * 58)
        for cat, rows in cat_rows.items():
            print(f"  [{cat}] ({len(rows)} questions):")
            for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
                vals = [r[m] for r in rows if r.get(m) is not None and not (isinstance(r[m], float) and math.isnan(r[m]))]
                avg = sum(vals) / len(vals) if vals else None
                lbl = m.replace("_", " ").title().ljust(20)
                val_str = f"{avg:.4f}" if avg is not None else "N/A"
                print(f"    {lbl}: {val_str}")
        print("-" * 58)
    except Exception as e:
        logger.warning(f"Could not compute per-category breakdown: {e}")

    judge_model_name = _get_judge_model_name(args.judge)
    if not args.no_save:
        try:
            df = results.to_pandas()
            df["category"] = [e.get("category", "general") for e in golden]
            df["judge_provider"] = args.judge
            df["judge_model"] = judge_model_name
            per_q_path = Path("data/eval/per_question_results.csv")
            per_q_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(per_q_path, index=False)
            logger.info(f"Per-question results saved to {per_q_path}")
        except Exception as e:
            logger.warning(f"Could not save per-question CSV: {e}")

    timed_out = [k for k, v in scores.items() if v is None]
    if timed_out:
        logger.warning(f"Metrics that timed out: {timed_out}.")

    if not args.no_save:
        history_path = Path("data/eval/results_history.csv")
        history_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not history_path.exists()
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "timestamp", "judge", "num_entries",
                    "faithfulness", "answer_relevancy",
                    "context_precision", "context_recall", "notes",
                ],
            )
            if write_header:
                writer.writeheader()
            judge_desc = f"{args.judge} ({judge_model_name})"
            notes = f"Hybrid ({'no-rerank' if args.no_rerank else 'cross-encoder'}) + direct top_k={settings.top_k}"
            writer.writerow(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "judge": judge_desc,
                    "num_entries": len(golden),
                    **scores,
                    "notes": notes,
                }
            )
        logger.info(f"Results saved to {history_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
