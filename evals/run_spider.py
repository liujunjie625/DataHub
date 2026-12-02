# -*- coding: utf-8 -*-
"""用 Spider 1.0 数据跑 T2S agent，官方口径统计执行准确率（EX）。

官方比较逻辑原样复用 evals/spider_official/exec_eval.py（test-suite 仓库 vendor）。

用法示例（在项目根目录）：
    python evals/run_spider.py                          # 默认 dev 随机抽 20 题
    python evals/run_spider.py --limit 200              # 随机抽 200 题
    python evals/run_spider.py --seed 42                # 固定种子，复现同一批抽题
    python evals/run_spider.py --sequential --limit 20  # 老行为：按顺序取前 20 题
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
import random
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
    # 评测关闭"成功问答自动沉淀到长期记忆"：fewshot 实例全局共享，
    # 若开启会把前一题的预测 SQL 当案例喂给后续题目，污染 EX。
    # 长期记忆的"读"（相似案例注入）仍开着——种子案例库本就是离线 few-shot。
    os.environ.setdefault("FEWSHOT_AUTO_LEARN", "0")
    # 评测禁用"空集后的放宽条件补充查询"（业务场景默认开）：EX 只判最终
    # 交卷 SQL，补充查询既费轮次，也给模型"顶替交卷"留下可乘之机。
    os.environ.setdefault("ALLOW_EMPTY_SUPPLEMENT", "0")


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


def _default_spider_dir() -> str:
    """依次探测：环境变量 SPIDER_DATA_DIR → D:/spider_data → 项目同级 spider_data。"""
    candidates = []
    env = os.getenv("SPIDER_DATA_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(r"D:/spider_data"))
    candidates.append(ROOT.parent / "spider_data")
    for cand in candidates:
        if (cand / "dev.json").is_file() or (cand / "database").is_dir():
            return str(cand)
    return str(candidates[0] if candidates else Path(r"D:/spider_data"))


def _load_items(spider: Path, split: str, data_file: str | None):
    path = Path(data_file) if data_file else spider / f"{split}.json"
    if not path.is_file():
        sys.exit(f"[eval] 找不到数据文件：{path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Spider 1.0 × T2S 执行准确率评测")
    ap.add_argument("--spider-dir", default=None,
                    help="Spider 解压目录（含 database/ 与 dev.json）；"
                         "缺省自动探测 SPIDER_DATA_DIR / D:/spider_data / 项目同级 spider_data")
    ap.add_argument("--split", default="dev", choices=["dev", "train"],
                    help="读取 <split>.json；官方 test 集答案不公开")
    ap.add_argument("--data-file", default=None,
                    help="直接指定数据 json（如 all_dev.json），优先于 --split")
    ap.add_argument("--limit", type=int, default=20, help="本次跑多少题（0=全部）")
    ap.add_argument("--offset", type=int, default=0, help="跳过前 N 题（随机模式下先跳过再打乱）")
    ap.add_argument("--sequential", action="store_true",
                    help="按原顺序取题；默认随机打乱后抽题，避免每次都测同一批")
    ap.add_argument("--seed", type=int, default=None,
                    help="随机抽题种子（默认每次运行不同；固定可复现同一批题）")
    ap.add_argument("--stride", type=int, default=0,
                    help="每 N 题取 1 题（跨库抽样，如 --stride 10）")
    ap.add_argument("--db", default=None, help="只评这些 db_id，逗号分隔")
    ap.add_argument("--plug-value", action="store_true",
                    help="官方宽松模式：值预测错了也尝试代入 gold 的值再判")
    ap.add_argument("--keep-distinct", action="store_true",
                    help="保留 DISTINCT 语义（官方默认两边都去掉）")
    ap.add_argument("--out", default=None, help="输出目录（默认自动带时间戳）")
    ap.add_argument("--resume", action="store_true",
                    help="续跑：向 --out 里已有的 details.jsonl 追加，并自动跳过已测过的题")
    args = ap.parse_args()
    if not args.spider_dir:
        args.spider_dir = _default_spider_dir()
    _force_utf8_console()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out or ROOT / "evals" / "out" / f"spider_{args.split}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_env(out_dir)

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(OFFICIAL_DIR))

    _silence_traces()

    # 延迟到这里才 import 项目模块（确保上面的 env 重定向已生效）
    from src.database import Database, MultiDatabase

    # 追踪每次真正执行的 SQL（Database.execute_sql 是统一入口，守卫改写后的
    # applied_sql 也在这里）；用于 details 的 all_executed_sql 和 oracle 诊断。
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
    if args.stride and args.stride > 1:
        usable = usable[:: args.stride]
    usable = usable[args.offset:]
    if not args.sequential:
        # 默认随机抽题：每次从可用池里打乱再取 limit 道，
        # 避免总是按文件顺序反复测开头同一批题。
        if args.seed is None:
            args.seed = random.randrange(2**32)
        random.Random(args.seed).shuffle(usable)
        print(f"[eval] 随机抽题模式 seed={args.seed}"
              f"（加 --seed {args.seed} 可复现同一批题）")
    if args.resume:
        # 续跑：跳过 details.jsonl 里已测过的题（按 db_id + question 去重），
        # 配合随机抽题即可逐批扩大覆盖而不重测。
        done_file = out_dir / "details.jsonl"
        if done_file.is_file():
            done = set()
            for line in done_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((r.get("db_id"), r.get("question")))
                except json.JSONDecodeError:
                    continue
            before = len(usable)
            usable = [it for it in usable
                      if (it["db_id"], it["question"]) not in done]
            print(f"[eval] 续跑：已测 {len(done)} 题，"
                  f"本次跳过 {before - len(usable)} 题")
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

    detail_f = (out_dir / "details.jsonl").open("a" if args.resume else "w",
                                          encoding="utf-8")
    by_db: dict[str, list[int]] = {}
    by_hard: dict[str, list[int]] = {}
    n_ok = n_bad = n_skip = n_oracle = 0
    t_all = time.time()

    start_idx = args.offset + 1 if args.resume else 1
    for i, it in enumerate(usable, start_idx):
        q, gold, db_id = it["question"], it["query"], it["db_id"]
        rec = {"idx": i, "db_id": db_id, "question": q, "gold_sql": gold,
               "hardness": it.get("hardness"), "pred_sql": None,
               "exec_acc": 0, "error": None, "seconds": None, "iterations": None}
        t1 = time.time()
        try:
            mdb, linker, pth = get_db_ctx(db_id)
            # 每题全新 agent → 零上下文，题与题之间互不影响；
            # 超时/轮数烧光这类基础设施失败自动重试一次
            res = None
            for attempt in (1, 2):
                exec_log.clear()
                agent = create_agent(mdb, llm, linker, fewshot, Clarifier(llm),
                                     thinking_callback=None, thread_id=None,
                                     database_name=db_id)
                res = agent.run(q)
                err_txt = str(res.get("error") or "").lower()
                if res.get("success") or not any(
                    k in err_txt for k in ("timeout", "timed out",
                                           "request_limit", "usage limit",
                                           "connection", "429", "rate")
                ):
                    break
                print("    ~ 基础设施失败，自动重试一次", flush=True)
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
                def _score(sql_text: str) -> int:
                    try:
                        return int(eval_exec_match(
                            pth, sql_text, gold,
                            plug_value=args.plug_value,
                            keep_distinct=args.keep_distinct,
                            progress_bar_for_each_datapoint=False,
                        ))
                    except Exception:  # noqa: BLE001 - 诊断列，脏 SQL 判 0 即可
                        return 0

                rec["exec_acc"] = _score(rec["pred_sql"])
                # oracle：本轮执行过的所有 SQL 里只要有一条能对上 gold，说明
                # "模型其实答对了，只是 last_sql 采集错位/最后又跑了一遍验证"
                uniq = list(dict.fromkeys(exec_log))
                rec["all_executed_sql"] = uniq
                rec["oracle_acc"] = 1 if any(_score(s) for s in uniq) else 0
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
            if rec.get("oracle_acc"):
                n_oracle += 1; mark = "△"   # 假错误：采集错位，其实答对过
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
    # 统一从 details.jsonl 全量重建统计（兼容 --resume 的历史记录）
    recs_all = [json.loads(x) for x in
                (out_dir / "details.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()]
    by_db, by_hard = {}, {}
    n_ok = n_bad = n_skip = n_oracle = 0
    for r in recs_all:
        acc, dbk = r.get("exec_acc"), r.get("db_id", "?")
        hk = r.get("hardness") or "?"
        if acc is None:
            n_skip += 1
            continue
        if acc:
            n_ok += 1
        else:
            n_bad += 1
            if r.get("oracle_acc"):
                n_oracle += 1
        for bucket, key in ((by_db, dbk), (by_hard, hk)):
            b = bucket.setdefault(key, [0, 0])
            b[0] += 1 if acc else 0
            b[1] += 1
    evaluated = n_ok + n_bad
    total = len(recs_all)
    summary = {
        "split": args.split, "data_file": str(data_path),
        "total": total, "evaluated": evaluated,
        "correct": n_ok, "wrong": n_bad, "skipped_gold_error": n_skip,
        "execution_accuracy": round(n_ok / evaluated, 4) if evaluated else None,
        "oracle_correct_count": n_oracle,
        "execution_accuracy_with_oracle": round((n_ok + n_oracle) / evaluated, 4) if evaluated else None,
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
          f"(对 {n_ok} / 错 {n_bad} / 跳过 {n_skip} / 共 {total})")
    if n_oracle:
        print(f"  其中 △ {n_oracle} 题属采集错位(本轮其它SQL命中gold)，"
              f"计入后 EX ≤ {summary['execution_accuracy_with_oracle']}")
    for k, v in summary["by_hardness"].items():
        print(f"  难度 {k:<8} {v['ok']}/{v['n']} = {v['acc']}")
    print(f"明细：{out_dir / 'details.jsonl'}")
    print("=" * 60)


if __name__ == "__main__":
    main()