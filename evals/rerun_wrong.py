# -*- coding: utf-8 -*-
"""重跑上一次评测里的错题，对比改动前后的修复情况。

题目来源不是 dev.json，而是基线 details.jsonl 里 exec_acc=0 的记录
（gold 也直接从基线读，保证和当时判分用的完全一致）。其余流程与
run_spider.py 严格同构：同一官方比较器、每题全新 agent、
FEWSHOT_AUTO_LEARN=0、独立的 threads/results、oracle 诊断。

用法示例（在项目根目录）：
    python evals/rerun_wrong.py                      # 基线自动选记录最多的一次运行
    python evals/rerun_wrong.py --baseline evals/out/spider_dev_20261031_231206
    python evals/rerun_wrong.py --db flight_2,world_1 --limit 30   # 只重跑部分库
    python evals/rerun_wrong.py --oracle-only        # 只重跑 △（过程对过但最终错的）
    python evals/rerun_wrong.py --dry-run            # 只列清单不调模型

产物写到 evals/out/rerun_wrong_<时间戳>/：
    details.jsonl   每题新旧对照（old_pred/new_pred/exec_acc/oracle_acc）
    summary.json    fixed / still_wrong 总数与分库明细
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))          # 允许 import run_spider
import run_spider  # noqa: E402  （复用 _setup_env/_silence_traces/探测等，顶层无副作用）


def _find_baseline() -> Path:
    """默认基线：evals/out 下 details.jsonl 记录数最多的那次运行。"""
    best, best_n = None, -1
    for p in (ROOT / "evals" / "out").glob("*/details.jsonl"):
        try:
            n = sum(1 for _ in open(p, encoding="utf-8"))
        except OSError:
            continue
        if n > best_n:
            best, best_n = p.parent, n
    if best is None:
        sys.exit("[rerun] evals/out 下没有可当基线的 details.jsonl")
    print(f"[rerun] 基线自动选择：{best.name}（{best_n} 题）")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="重跑上次评测的错题并对比修复情况")
    ap.add_argument("--baseline", default=None,
                    help="基线输出目录（含 details.jsonl）；缺省自动取记录最多的一次")
    ap.add_argument("--spider-dir", default=None,
                    help="Spider 解压目录（含 database/）；缺省自动探测，同 run_spider")
    ap.add_argument("--db", default=None, help="只重跑这些 db_id，逗号分隔")
    ap.add_argument("--limit", type=int, default=0, help="最多重跑 N 题（0=全部错题）")
    ap.add_argument("--oracle-only", action="store_true",
                    help="只重跑基线里 oracle_acc=1 的 △ 题")
    ap.add_argument("--plug-value", action="store_true", help="同 run_spider 官方宽松模式")
    ap.add_argument("--keep-distinct", action="store_true", help="同 run_spider")
    ap.add_argument("--out", default=None, help="输出目录（默认自动带时间戳）")
    ap.add_argument("--resume", action="store_true",
                    help="续跑：跳过 --out/details.jsonl 里已重跑过的题")
    ap.add_argument("--dry-run", action="store_true", help="只打印将重跑的清单，不调模型")
    args = ap.parse_args()

    run_spider._force_utf8_console()
    base_dir = Path(args.baseline) if args.baseline else _find_baseline()
    base_file = base_dir / "details.jsonl"
    if not base_file.is_file():
        sys.exit(f"[rerun] 基线缺 details.jsonl：{base_file}")

    # 收集错题（exec_acc==0；None 是 gold 执行异常，本来就跳过不评）
    items = []
    for line in open(base_file, encoding="utf-8"):
        r = json.loads(line)
        if r.get("exec_acc") != 0:
            continue
        if args.oracle_only and r.get("oracle_acc") != 1:
            continue
        items.append(r)
    db_filter = {d.strip() for d in args.db.split(",") if d.strip()} if args.db else None
    if db_filter:
        items = [r for r in items if r["db_id"] in db_filter]
    if args.limit:
        items = items[: args.limit]

    spider = Path(args.spider_dir or run_spider._default_spider_dir())
    missing = sorted({r["db_id"] for r in items
                      if not (spider / "database" / r["db_id"] / f"{r['db_id']}.sqlite").is_file()})
    if missing:
        print(f"[rerun] 跳过缺库文件的 db：{missing[:8]}")
        items = [r for r in items if r["db_id"] not in missing]

    print(f"[rerun] 基线错题 {len(items)} 题"
          + ("（--oracle-only 过滤后）" if args.oracle_only else ""))
    if args.dry_run:
        for r in items:
            print(f"  [{r['idx']:>4}] {r['db_id']:<28} oracle={'△' if r.get('oracle_acc') else ' '} {r['question'][:60]}")
        return
    if not items:
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out or ROOT / "evals" / "out" / f"rerun_wrong_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_spider._setup_env(out_dir)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(run_spider.OFFICIAL_DIR))
    run_spider._silence_traces()

    # 延迟 import：确保上面的 env 重定向先发生（同 run_spider）
    from src.database import Database, MultiDatabase
    from src.llm_api import LLMAPI
    from src.dynamic_fewshot import DynamicFewShot
    from src.schema_linker import SchemaLinker
    from src.clarifier import Clarifier
    from src.agent_factory import create_agent
    from exec_eval import eval_exec_match

    # 同 run_spider：拦截 execute_sql 记录执行流水，供 oracle 诊断
    exec_log: list[str] = []
    _orig_execute_sql = Database.execute_sql

    def _traced_execute_sql(self, sql):           # noqa: ANN001
        res = _orig_execute_sql(self, sql)
        if isinstance(res, dict) and res.get("applied_sql"):
            exec_log.append(res["applied_sql"])
        elif isinstance(res, dict) and res.get("blocked"):
            exec_log.append(sql + "  --BLOCKED--")
        return res

    Database.execute_sql = _traced_execute_sql

    llm = LLMAPI()
    fewshot = DynamicFewShot()
    pool: dict[str, tuple] = {}

    def get_db_ctx(db_id: str):
        if db_id not in pool:
            pth = str(spider / "database" / db_id / f"{db_id}.sqlite")
            mdb = MultiDatabase([{"engine": "sqlite", "path": pth, "name": db_id}])
            if not mdb.connected:
                raise RuntimeError(f"打开 {db_id} 失败：{mdb.connect_error}")
            pool[db_id] = (mdb, SchemaLinker(mdb), pth)
        return pool[db_id]

    done_keys = set()
    if args.resume and (out_dir / "details.jsonl").is_file():
        for line in open(out_dir / "details.jsonl", encoding="utf-8"):
            r = json.loads(line)
            done_keys.add((r["db_id"], r["question"]))
        print(f"[rerun] resume：跳过已完成 {len(done_keys)} 题")

    detail_f = (out_dir / "details.jsonl").open("a" if args.resume else "w",
                                                encoding="utf-8")
    fixed = still = still_oracle = 0
    by_db: dict[str, list[int]] = {}
    t_all = time.time()
    n = len(items)

    for i, base in enumerate(items, 1):
        key = (base["db_id"], base["question"])
        if key in done_keys:
            continue
        q, gold, db_id = base["question"], base["gold_sql"], base["db_id"]
        rec = {"idx": base["idx"], "db_id": db_id, "question": q,
               "gold_sql": gold,
               "old_pred": base.get("pred_sql"), "old_oracle": base.get("oracle_acc", 0),
               "pred_sql": None, "exec_acc": 0, "oracle_acc": 0,
               "error": None, "seconds": None, "iterations": None}
        t1 = time.time()
        try:
            mdb, linker, pth = get_db_ctx(db_id)
            res = None
            for attempt in (1, 2):               # 同 run_spider：基础设施失败重试一次
                exec_log.clear()
                agent = create_agent(mdb, llm, linker, fewshot, Clarifier(llm),
                                     thinking_callback=None, thread_id=None,
                                     database_name=db_id)
                res = agent.run(q)
                err_txt = str(res.get("error") or "").lower()
                if res.get("success") or not any(
                    k in err_txt for k in ("timeout", "timed out",
                                           "request_limit", "usage limit")
                ):
                    break
                print("    ~ 基础设施失败，自动重试一次", flush=True)
            rec["pred_sql"] = res.get("sql")
            rec["iterations"] = res.get("iterations")
            if res.get("error"):
                rec["error"] = str(res["error"])[:300]
            if rec["pred_sql"]:
                rec["pred_sql"] = re.sub(
                    rf"`{re.escape(db_id)}`\.|\b{re.escape(db_id)}\.",
                    "", rec["pred_sql"])

                def _score(sql_text: str) -> int:
                    try:
                        return int(eval_exec_match(
                            pth, sql_text, gold,
                            plug_value=args.plug_value,
                            keep_distinct=args.keep_distinct,
                            progress_bar_for_each_datapoint=False,
                        ))
                    except Exception:  # noqa: BLE001 - 脏 SQL 判 0 即可
                        return 0

                rec["exec_acc"] = _score(rec["pred_sql"])
                uniq = list(dict.fromkeys(exec_log))
                rec["all_executed_sql"] = uniq
                rec["oracle_acc"] = 1 if any(_score(s) for s in uniq) else 0
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["seconds"] = round(time.time() - t1, 1)

        if rec["exec_acc"]:
            fixed += 1; mark = "✓修复"
        else:
            still += 1; mark = "△仍错" if rec["oracle_acc"] else "✗仍错"
            if rec["oracle_acc"]:
                still_oracle += 1
        b = by_db.setdefault(db_id, [0, 0])
        b[0] += rec["exec_acc"]; b[1] += 1
        detail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        detail_f.flush()
        print(f"[{i}/{n}] {mark} {db_id} {rec['seconds']}s "
              f"q={q[:56]!r}", flush=True)

    detail_f.close()
    total = fixed + still
    summary = {
        "baseline": str(base_dir),
        "wrong_selected": n, "rerun": total,
        "fixed": fixed, "still_wrong": still,
        "still_wrong_oracle": still_oracle,
        "fix_rate": round(fixed / total, 4) if total else None,
        "seconds": round(time.time() - t_all, 1),
        "by_db": {k: {"fixed": v[0], "n": v[1]} for k, v in sorted(by_db.items())},
        "args": vars(args),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"[rerun] 错题重跑完成：修复 {fixed}/{total}（修复率 {summary['fix_rate']}）")
    print(f"        仍错 {still}，其中 △（过程又对过一次）{still_oracle}")
    print("        分库修复：", {k: f"{v['fixed']}/{v['n']}"
                                 for k, v in summary["by_db"].items()})
    print(f"        明细 → {out_dir / 'details.jsonl'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
