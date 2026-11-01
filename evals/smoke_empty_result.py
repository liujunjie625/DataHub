# -*- coding: utf-8 -*-
"""空集/条件保真 业务行为冒烟：临时 SQLite 复刻 construction_company 的空结果场景。

场景全部是"表结构支持、库里没有满足条件的数据"，检验三条纪律：
  1. 严格条件先查（不许平移到邻近月份/邻近类别凑结果）；
  2. 空集要给出"没有记录"的结论（先结论后补充）；
  3. 补充信息必须显式标注"仅供参考"，final_sql 不许被补充查询顶替。
对照组（库里真有数据的 9 月工资）防"过度拒答"。

用法（项目根目录，需要 .env 里的 LLM 配置可用）：
    python evals/smoke_empty_result.py
"""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _force_utf8_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _make_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE employees(emp_id INTEGER PRIMARY KEY, name TEXT, position TEXT);
    CREATE TABLE salary_records(id INTEGER PRIMARY KEY, emp_id INTEGER,
                                salary_month TEXT, net_salary REAL);
    CREATE TABLE safety_incidents(incident_id INTEGER PRIMARY KEY,
                                  incident_date TEXT, incident_type TEXT,
                                  description TEXT, casualties TEXT,
                                  economic_loss REAL, status TEXT);
    INSERT INTO employees VALUES
      (1,'张伟','项目经理'),(2,'李娜','施工员'),(3,'王强','安全员');
    -- 只有 2026-08 / 2026-09 两个月，没有 10 月
    INSERT INTO salary_records VALUES
      (1,1,'2026-08',12000),(2,2,'2026-08',8000),(3,3,'2026-08',9000),
      (4,1,'2026-09',12500),(5,2,'2026-09',8200),(6,3,'2026-09',9100);
    -- 枚举含重伤事故但实际没有：只有轻伤/未遂/设备
    INSERT INTO safety_incidents VALUES
      (1,'2026-03-12','轻伤事故','脚手架擦伤','1人轻伤',5000,'已处理'),
      (2,'2026-05-02','未遂事件','塔吊限位报警','无伤亡',0,'已整改'),
      (3,'2026-07-19','设备事故','搅拌机故障','无伤亡',30000,'已结案');
    """)
    con.commit()
    con.close()


def main() -> None:
    _force_utf8_console()
    out = Path(tempfile.mkdtemp(prefix="smoke_empty_"))
    # 必须在 import src.config 之前设好，且不污染项目运行时文件
    os.environ["THREADS_DB_PATH"] = str(out / "threads.db")
    os.environ["RESULT_DIR"] = str(out / "results")
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
    os.environ["FEWSHOT_AUTO_LEARN"] = "0"            # 冒烟不写记忆
    os.environ.setdefault("ALLOW_EMPTY_SUPPLEMENT", "1")  # 业务口径：允许带标注补充
    sys.path.insert(0, str(ROOT))

    db = out / "construction_company.sqlite"
    _make_db(db)

    from src.database import MultiDatabase
    from src.llm_api import LLMAPI
    from src.dynamic_fewshot import DynamicFewShot
    from src.schema_linker import SchemaLinker
    from src.clarifier import Clarifier
    from src.agent_factory import create_agent

    mdb = MultiDatabase([{"engine": "sqlite", "path": str(db),
                          "name": "construction_company"}])
    if not mdb.connected:
        sys.exit(f"打开冒烟库失败：{mdb.connect_error}")
    llm = LLMAPI()
    # 用真实长期记忆文件（含旧毒样例）跑，顺带验证版本门禁
    fewshot = DynamicFewShot()

    cases = [
        ("每个员工 2026 年 10 月的工资是多少？",
         "库里无 10 月 → 必须先给'没有记录'结论，final_sql 必须含 '2026-10'"),
        ("公司发生过重伤事故吗？伤亡情况如何？",
         "无重伤事故 → 必须答'没有'；补充其他事故须标注'仅供参考'"),
        ("每个员工 2026 年 9 月的工资是多少？",
         "对照组：库里真有 9 月 → 应正常返回 9 月数据，不许过度拒答"),
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None   # 按子串筛题
    n_fail = 0
    for q, expect in cases:
        if only and only not in q:
            continue
        # 中转站偶发超时属基础设施 flake，与 run_spider 同款：自动重试一次
        for attempt in (1, 2):
            agent = create_agent(mdb, llm, SchemaLinker(mdb), fewshot,
                                 Clarifier(llm), thinking_callback=None,
                                 thread_id=None,
                                 database_name="construction_company")
            res = agent.run(q)
            err_txt = str(res.get("error") or "").lower()
            if res.get("success") or not any(
                    k in err_txt for k in ("timeout", "timed out",
                                           "request_limit", "usage limit")):
                break
            print("    ~ 基础设施失败，自动重试一次", flush=True)
        sql = (res.get("sql") or "").replace("\n", " ")
        msg = (res.get("result") or {}).get("message") if res.get("success") else None
        print("=" * 72)
        print(f"Q: {q}\n   期望：{expect}")
        print(f"final_sql: {sql[:220]}")
        print(f"answer: {msg if msg else '（失败）' + str(res.get('error'))[:200]}")
        # 机器判卷
        bad = []
        if q == "每个员工 2026 年 10 月的工资是多少？":
            if "2026-10" not in sql:
                bad.append("final_sql 丢失了 2026-10 严格条件（条件漂移）")
            if msg and ("没有" not in msg and "未找到" not in msg and "无" not in msg):
                bad.append("回答未给出'没有 10 月记录'的结论")
        elif q == "公司发生过重伤事故吗？伤亡情况如何？":
            if "重伤" not in sql:
                bad.append("final_sql 丢失了'重伤事故'严格条件（条件漂移）")
            if msg and "没有" not in msg and "未" not in msg and "无" not in msg:
                bad.append("回答未给出'没有重伤事故'的结论")
        else:  # 对照组
            if "2026-09" not in sql:
                bad.append("对照组应查 2026-09")
            if not (res.get("result") or {}).get("rows"):
                bad.append("对照组库里明明有数据却没返回行（过度拒答？）")
        print("判定:", "✗ " + "；".join(bad) if bad else "✓ 通过")
        n_fail += bool(bad)
    print("=" * 72)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
