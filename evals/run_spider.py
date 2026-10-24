# -*- coding: utf-8 -*-
"""用 Spider 1.0 数据跑 T2S agent，官方口径统计执行准确率（EX）。

官方比较逻辑原样复用 evals/spider_official/exec_eval.py（test-suite 仓库 vendor）。

用法示例（在项目根目录）：
    python evals/run_spider.py                          # 默认 dev 前 20 题
    python evals/run_spider.py --limit 200              # dev 前 200 题
    python evals/run_spider.py --db concert_singer      # 只跑某个库
    python evals/run_spider.py --data-file all_dev.json --limit 500

评测产物写到 evals/out/spider_<split>_<时间戳>/：
    details.jsonl   每题记录：question / gold / pred / exec_acc / 报错 / 耗时 / 轮数
    summary.json    总 EX + 分库、分难度得分
    threads_eval.db 评测专用会话库（不污染 src/threads.db）
    results/        评测专用完整结果落盘目录（不污染 src/results/）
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


def _force_utf8_console() -> None:
    """Windows 控制台默认 GBK，打印 ✓/✗/中文会直接抛异常，这里统一转 UTF-8。"""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 某些终端不支持 reconfigure，忽略即可
            pass
OFFICIAL_DIR = ROOT / "evals" / "spider_official"

# ------------------------------------------------------------
# 隔离评测副作用：必须在 import src.config 之前设置环境变量
# （src/config.py 在导入时读取，且 .env 不会覆盖已存在的环境变量）
# ------------------------------------------------------------
def _setup_env(out_dir: Path) -> None:
    os.environ["THREADS_DB_PATH"] = str(out_dir / "threads_eval.db")
    os.environ["RESULT_DIR"] = str(out_dir / "results")
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


def _silence_traces() -> None:
    """save_trace 会写被 git 跟踪的 src/traces/，评测刷屏不合适，静音掉。"""
    noop = lambda *a, **k: None  # noqa: E731
    for mod_name in ("src.agent_pydantic", "src.agent"):
        try:
            mod = __import__(mod_name, fromlist=["save_trace"])
            if hasattr(mod, "save_trace"):
                mod.save_trace = noop
        except Exception:
            pass


def _load_items(spider: Path, split: str, data_file: str | None):
    path = Path(data_file) if data_file else spider / f"{split}.json"
    if not path.is_file():
        sys.exit(f"[eval] 找不到数据文件：{path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Spider 1.0 × T2S 执行准确率评测")
    ap.add_argument("--spider-dir", default=r"D:/spider_data",
                    help="Spider 解压目录（含 database/ 与 dev.json）")
    ap.add_argument("--split", default="dev", choices=["dev", "train"],
                    help="读取 <split>.json；官方 test 集答案不公开")
    ap.add_argument("--data-file", default=None,
                    help="直接指定数据 json（如 all_dev.json），优先于 --split")
    ap.add_argument("--limit", type=int, default=20, help="本次跑多少题（0=全部）")
    ap.add_argument("--offset", type=int, default=0, help="跳过前 N 题")
    ap.add_argument("--db", default=None, help="只评这些 db_id，逗号分隔")
    ap.add_argument("--plug-value", action="store_true",
                    help="官方宽松模式：值预测错了也尝试代入 gold 的值再判")
    ap.add_argument("--keep-distinct", action="store_true",
                    help="保留 DISTINCT 语义（官方默认两边都去掉）")
    ap.add_argument("--out", default=None, help="输出目录（默认自动带时间戳）")
    args = ap.parse_args()
    _force_utf8_console()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out or ROOT / "evals" / "out" / f"spider_{args.split}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_env(out_dir)

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(OFFICIAL_DIR))

    _silence_traces()

    # 延迟到这里才 import 项目模块（确保上面的 env 重定向已生效）
    from src.database import MultiDatabase
    from src.llm_api import LLMAPI
    from src.dynamic_fewshot import DynamicFewShot
    from src.schema_linker import SchemaLinker
    from src.clarifier import Clarifier
    from src.agent_factory import create_agent
    from exec_eval import eval_exec_match  # vendor 的官方比较器

    spider = Path(args.spider_dir)
    data_path, items = _load_items(spider, args.split, args.data_file)
    db_filter = {d.strip() for d in args.db.split(",") if d.strip()} if args.db else None

    def sqlite_of(db_id: str) -> Path:
        return spider / "database" / db_id / f"{db_id}.sqlite"

    usable = []
    missing_dbs = set()
    for it in items:
        if db_filter and it["db_id"] not in db_filter:
            continue
        if sqlite_of(it["db_id"]).is_file():
            usable.append(it)
        else:
            missing_dbs.add(it["db_id"])
    usable = usable[args.offset:]
    if args.limit:
        usable = usable[: args.limit]
    if missing_dbs:
        print(f"[eval] 跳过缺库文件的 db：{sorted(missing_dbs)[:8]}"
              f"{' ...' if len(missing_dbs) > 8 else ''}")
    est = len(usable)
    print(f"[eval] 数据源 {data_path.name}：可用 {est} 题；"
          f"后端={os.getenv('AGENT_BACKEND', 'pydantic（默认）')}；输出 → {out_dir}")
    if est == 0:
        sys.exit("[eval] 没有可评的题（检查 --spider-dir / --db / --limit）")

    llm = LLMAPI()
    fewshot = DynamicFewShot()   # 全局共享一次（embedding 模型只加载一次）
    pool: dict[str, tuple] = {}

    def get_db_ctx(db_id: str):
        if db_id not in pool:
            pth = str(sqlite_of(db_id))
            mdb = MultiDatabase([{"engine": "sqlite", "path": pth, "name": db_id}])
            if not mdb.connected:
                raise RuntimeError(f"打开 {db_id} 失败：{mdb.connect_error}")
            pool[db_id] = (mdb, SchemaLinker(mdb), pth)
        return pool[db_id]

    detail_f = (out_dir / "details.jsonl").open("w", encoding="utf-8")
    by_db: dict[str, list[int]] = {}
    by_hard: dict[str, list[int]] = {}
    n_ok = n_bad = n_skip = 0
    t_all = time.time()

    for i, it in enumerate(usable, 1):
        q, gold, db_id = it["question"], it["query"], it["db_id"]
        rec = {"idx": i, "db_id": db_id, "question": q, "gold_sql": gold,
               "hardness": it.get("hardness"), "pred_sql": None,
               "exec_acc": 0, "error": None, "seconds": None, "iterations": None}
        t1 = time.time()
        try:
            mdb, linker, pth = get_db_ctx(db_id)
            # 每题全新 agent → 零上下文，题与题之间互不影响
            agent = create_agent(mdb, llm, linker, fewshot, Clarifier(llm),
                                 thinking_callback=None, thread_id=None,
                                 database_name=db_id)
            res = agent.run(q)
            rec["pred_sql"] = res.get("sql")
            rec["iterations"] = res.get("iterations")
            if res.get("error"):
                rec["error"] = str(res["error"])[:300]
            if not rec["pred_sql"]:
                rec["error"] = ((rec["error"] or "") + " | agent 未产出 SQL").strip(" |")
            else:
                # 兜底：若模型仍写 MySQL 风格的 ``db_id.表`` 前缀，去掉再评
                # （与 src/database.py 执行层的 _strip_alias_prefix 同规则）
                rec["pred_sql"] = re.sub(
                    rf"`{re.escape(db_id)}`\.|\b{re.escape(db_id)}\.",
                    "", rec["pred_sql"])
                rec["exec_acc"] = int(eval_exec_match(
                    pth, rec["pred_sql"], gold,
                    plug_value=args.plug_value,
                    keep_distinct=args.keep_distinct,
                    progress_bar_for_each_datapoint=False,
                ))
        except AssertionError as e:      # 官方比较器对 gold 执行失败的断言
            rec["error"] = f"gold 执行异常：{e}"
            rec["exec_acc"] = None        # 不计入分母
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["seconds"] = round(time.time() - t1, 1)

        if rec["exec_acc"] is None:
            n_skip += 1; mark = "–"
        elif rec["exec_acc"]:
            n_ok += 1; mark = "✓"
        else:
            n_bad += 1; mark = "✗"
        for bucket, key in ((by_db, db_id), (by_hard, rec["hardness"] or "?")):
            b = bucket.setdefault(key, [0, 0])
            if rec["exec_acc"] is not None:
                b[0] += rec["exec_acc"]; b[1] += 1

        line = (f"[{i}/{est}] {mark} {db_id} {rec['seconds']}s "
                f"q={q[:60]!r}")
        if rec["error"]:
            line += f"  ! {rec['error'][:90]}"
        detail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        detail_f.flush()
        print(line, flush=True)

    detail_f.close()
    evaluated = n_ok + n_bad
    summary = {
        "split": args.split, "data_file": str(data_path),
        "total": est, "evaluated": evaluated,
        "correct": n_ok, "wrong": n_bad, "skipped_gold_error": n_skip,
        "execution_accuracy": round(n_ok / evaluated, 4) if evaluated else None,
        "seconds": round(time.time() - t_all, 1),
        "by_db": {k: {"acc": round(v[0] / v[1], 3), "ok": v[0], "n": v[1]}
                  for k, v in sorted(by_db.items())},
        "by_hardness": {k: {"acc": round(v[0] / v[1], 3), "ok": v[0], "n": v[1]}
                        for k, v in sorted(by_hard.items())},
        "args": vars(args),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"EX(执行准确率) = {summary['execution_accuracy']}   "
          f"(对 {n_ok} / 错 {n_bad} / 跳过 {n_skip} / 共 {est})")
    for k, v in summary["by_hardness"].items():
        print(f"  难度 {k:<8} {v['ok']}/{v['n']} = {v['acc']}")
    print(f"明细：{out_dir / 'details.jsonl'}")
    print("=" * 60)


if __name__ == "__main__":
    main()