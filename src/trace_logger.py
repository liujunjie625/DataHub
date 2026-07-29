# trace_logger.py
"""Complete audit trail for every NL2SQL query."""
import json
import os
import time
from datetime import datetime

TRACE_DIR = os.path.join(os.path.dirname(__file__), "traces")
os.makedirs(TRACE_DIR, exist_ok=True)


def save_trace(question, sql, schema_used, result_summary, success, error, iterations, feedback=None):
    """Save a complete trace of one NL2SQL interaction."""
    trace = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "sql": sql,
        "schema_snapshot": schema_used[:3000] if schema_used else "",
        "result_summary": str(result_summary)[:2000] if result_summary else "",
        "success": success,
        "error": str(error)[:500] if error else None,
        "iterations": iterations,
        "feedback": feedback,  # "good", "bad", or None
    }

    # Save individual trace
    safe_question = "".join(c if c.isalnum() or c in " _-" else "_" for c in question[:40])
    filename = f"{TRACE_DIR}/{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_question}.json"
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)

    # Update aggregate stats
    stats_file = f"{TRACE_DIR}/_stats.json"
    stats = {"total": 0, "success": 0, "fail": 0, "good": 0, "bad": 0}
    if os.path.exists(stats_file):
        try:
            with open(stats_file, 'r', encoding='utf-8') as f:
                stats = json.load(f)
        except Exception:
            pass

    stats["total"] += 1
    if success:
        stats["success"] += 1
    else:
        stats["fail"] += 1
    if feedback == "good":
        stats["good"] += 1
    elif feedback == "bad":
        stats["bad"] += 1

    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return filename


def load_recent_traces(limit=20):
    """Load recent traces for learning/review."""
    traces = []
    if not os.path.isdir(TRACE_DIR):
        return traces
    files = sorted(
        [f for f in os.listdir(TRACE_DIR) if f.endswith('.json') and not f.startswith('_')],
        reverse=True
    )[:limit]
    for f in files:
        try:
            with open(os.path.join(TRACE_DIR, f), 'r', encoding='utf-8') as fh:
                traces.append(json.load(fh))
        except Exception:
            pass
    return traces


def get_good_examples(limit=10):
    """Get user-approved examples for few-shot enrichment."""
    traces = load_recent_traces(50)
    good = [t for t in traces if t.get("feedback") == "good" and t.get("sql")]
    return good[:limit]


def get_stats():
    """Get aggregate statistics."""
    stats_file = f"{TRACE_DIR}/_stats.json"
    if os.path.exists(stats_file):
        try:
            with open(stats_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {"total": 0, "success": 0, "fail": 0, "good": 0, "bad": 0}