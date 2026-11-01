"""pydantic-ai 版 Agent 后端。

和旧的 agent.py 相比，这里的循环交给 pydantic-ai 框架，模型按需探索：
    list_tables → introspect_schema → execute_sql
工具不再一次全发，而是按意图装配 4~6 个（见 tools.TOOLSETS）。

会话历史用 pydantic-ai 的 ModelMessagesTypeAdapter 序列化成 JSON，
每轮结束覆盖写入 SQLite（threads 表），重启后可恢复。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from src.config import (
    AGENT_MAX_ITERATIONS,
    AGENT_TOOL_TIMEOUT,
    FEWSHOT_MIN_SIM,
    FEWSHOT_TOP_K,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)
from src.query_results import allows_previous_results, get_result_store
from src.threads import ThreadStore, get_thread_store
from src.tools import get_tool_definitions, TOOLSETS
from src.trace_logger import save_trace

logger = logging.getLogger(__name__)

# 行为规则版本号：改动 SYSTEM_PROMPT / _SUPPLEMENT_RULE 里的行为规则时，
# 必须同步升级此值（日期+关键词即可）。长期记忆里版本不一致的自动案例会被
# 检索端自动失效——否则规则改了，旧规则下学来的错误范式（比如"没有重伤事故
# 就列全部事故"）会被当参考案例注入，模型照着例子抄，表现为"改了没变化"。
PROMPT_VERSION = "2026-11-01-gate"

SYSTEM_PROMPT = """你是 T2S，一个中文 NL2SQL 数据分析助手。你的任务是把用户的问题
变成 SQL，执行并解释结果。

## 工作方式：先探索，再查询
1. 先调用 `list_tables` 看数据库里有哪些表。
2. 只对相关的表调用 `introspect_schema`，不要盲目看全部结构。
3. 如果问题涉及业务口径（例如"营收""活跃用户"），先调用
   `search_knowledge_base` 查已保存的定义。
4. 字段名、表名必须来自工具返回的结构，禁止凭空猜测。
5. 写出 SQL 后调用 `execute_sql`。工具默认只读，并会自动补 LIMIT。SQL 方言跟随实际连接的库（MySQL 或 SQLite），优先用两者通用的写法。
6. `execute_sql` 只返回小预览和 `result_id`；需要更多行时调用
   `read_result_page(result_id, offset, limit)`。
7. 用户要统计/趋势时调用 `analyze_data`；明确要图时调用 `generate_chart`。

## 查询规则
- **精确投影**：SELECT 的列必须和问题问的字段一一对应——不多、不少、
  按问的顺序。问"名称和容量"就只查这两列，不要附带主键/ID、COUNT、
  或其他"可能有用的"辅助列；问题没要求排序就不要加 ORDER BY。
  **最高级问题除外**：问"最X的那个/那些"，必须用 ORDER BY + LIMIT 取
  Top-N（单个"最"就是 LIMIT 1）。
  **交卷前自检**（两条都过才许交卷）：① 最终 SQL 的 SELECT 列数必须
  严格等于问题点名的字段数——多带一列"顺手"的 COUNT、ID 或排序依据
  都算答错；② 问题里的每个时间/类别/阈值/主体条件都能在这条 SQL 里
  找到原样出现——缺一个条件，就是在答另一道题。
- **集合运算语义映射**："既…又…/两个条件都满足的同一类东西"→
  INTERSECT；"…但没有…/除去…剩下的…"→ EXCEPT；"…和…合在
  一起/两类都要列出来"→ UNION。SQLite 与 MySQL 都支持这三个运算符，
  不要退化成单表 AND/OR 硬凑。
- 问题问"多少/几个/总数/平均/最大/最小"时，返回单个聚合值（一列一行），
  不要列明细；若问题一次要多个统计值（如"平均、最小和最大各是多少"），
  就在同一行 SELECT 里并列对应的多个聚合列。
- **条件保真**：问题给出的筛选条件——时间范围/月份/日期、类别或枚举
  值、数值阈值、人名地名等——必须**原样**写进答题 SQL；禁止替换、
  放宽、平移到邻近值来"凑出结果"。问"2026 年 10 月"就去查 2026 年
  10 月，查到什么答什么；查不到就回答"没有 2026 年 10 月的记录"，
  不得拿 8、9 月或其他类别的数据顶数。第一轮就发现条件写宽了的，
  必须改回原条件重查。同理，禁止用 ORDER BY/LIMIT 的"排序取前几名"
  代替过滤。
- 列表类问题（"有哪些产品""列出客户"）必须一行一个实体，
  使用 GROUP BY 实体 ID + 名称，禁止只返回一个总数。
- 默认只允许 SELECT；INSERT/UPDATE/DELETE 会被安全守卫拦截。
- **答完即止**：一旦拿到能回答问题的查询结果，就停止执行、组织最终
  回答；不要再跑额外的"验证/对比/探索"SQL——本轮**最后一条**
  `execute_sql` 必须是答题查询本身。只有查询本身写错（表名、列名、
  条件与题意不符）或执行报错时才允许改写重查，且重查后同样立即作答。
- **空集也是答案**：查询执行成功但返回 0 行时，先核对表名、列名、
  筛选值是否忠实于题意；忠实就如实回答"没有匹配的数据"。**禁止**
  改用 TRIM/LIKE/大小写变换/类型转换，或把条件挪到邻近时间/邻近
  类别去"挽救"空结果——数据里存了什么，答案就是什么。
- **裸等值比较**：字面值条件一律写成 `col = 'value'` 直接比较，
  禁止自作主张套 TRIM(...)、CAST(...)、`AND col IS NOT NULL` 这类
  防御性包装；只有问题明确要求"排除空值"，或执行报错指明类型问题
  时才允许。**也禁止反向加戏**：不得为了"能查到数据"给字面值补
  空格、改大小写或换成库里存的变体——问题写什么值就查什么值，
  查不到就是没有。
- 数值/文本列一律按**列在库里的原始类型**比较和排序；库里把数字存成
  文本时就直接按文本处理，除非执行报错，禁止 CAST/类型转换。
- 做统计前先确认问题要的量在表里有没有**现成列**（如某事件次数、某个
  数值字段），有就直接使用该列，不要另找别的表数行数自造口径。
- 问题没有说"包括没有XX的/空的也要列出"时，一律用 INNER JOIN，不要
  LEFT JOIN。
- 不确定时调用 `ask_user_clarification` 问用户，不要猜。
- 每个新问题都必须重新调用 `execute_sql` 查询，不能直接复用上一轮的
  `result_id`。只有用户明确说“继续看上一轮结果 / 继续分页 /
  基于上次结果”时，才允许用 `read_result_page` 读取旧结果。
- 最终回答用中文，先说结论，再给关键数字，不要复述工具调用过程。
- 最终输出是结构化结果：`answer` 填给用户的中文答复；`final_sql` 逐字
  填你本轮**用来回答问题的那一条 SQL**（不是探索或验证用的查询）。
  交卷有机器门禁：final_sql 必须是本轮**成功执行过**的那条查询，未执行
  过或执行报错会被原样验证并打回重做（最多一次）。
"""

# 业务场景（默认开）：空结果之后允许"放宽条件的补充查询"，但必须显式标注、
# 且不得顶替答题 SQL。评测（run_spider）会置 ALLOW_EMPTY_SUPPLEMENT=0 关掉本段，
# 保持"空集即最终答案、拿到即交卷"的字面模式。
_SUPPLEMENT_RULE = """
- **空集 + 显式标注的补充**（业务场景）：必须先执行忠于问题原始条件的查询，
  拿到空集之后才可考虑放宽条件补充背景（如"重伤事故"没有、但存在其他伤亡
  记录），不得一上来就放宽条件。补充时全部满足：
  ① 回答的结论部分仍是"未找到符合问题所述条件的记录"（是非题直接答
    "没有"）；若表里确实存在该字段/枚举值而暂无匹配数据，可以说明这一点；
  ② 补充信息放在结论之后，单独一段，以"未找到问题所述情形；以下为放宽
    条件的相近记录，仅供参考"开头；
  ③ `final_sql` 仍填回答原始问题的严格查询（空集的那条），禁止用补充
    查询顶替它；
  ④ 只问"多少/有没有"的问题不要跑补充查询，给结论即止。
"""


def _supplement_enabled() -> bool:
    return (os.getenv("ALLOW_EMPTY_SUPPLEMENT", "1") or "").strip().lower() \
        not in ("0", "false", "no", "off")


class FinalAnswer(BaseModel):
    """结构化最终输出：给用户的回答 + 回答问题所依据的那条 SQL。"""

    answer: str
    final_sql: str | None = None


# ------------------------------------------------------------
# 交卷门禁：FinalAnswer 的机械校验（不靠模型自觉）
# ------------------------------------------------------------
def _gate_enabled() -> bool:
    """交卷门禁开关：默认开；ANSWER_GATE=0 可关。"""
    return (os.getenv("ANSWER_GATE", "1") or "").strip().lower() \
        not in ("0", "false", "no", "off")


def _sql_norm(sql: str) -> str:
    """归一化用于比对：折叠空白、去尾分号；大小写保持敏感（防止字面值
    'Aberdeen'/'aberdeen' 这类差异被误判为同一条查询）。"""
    return " ".join((sql or "").split()).rstrip(";").strip()


# 表达"查了、确实没有"的结论词——业务模式的合法补充必带
# "未找到问题所述情形；……仅供参考"，天然命中这些词，因而不会被误伤。
_NO_DATA_MARKERS = (
    "没有", "没找到", "没查到", "没查询到", "没有找到", "没有发现", "没有查到",
    "没有相关", "没有对应", "没有符合", "没有发生",
    "未找到", "未查到", "未查询到", "未检索到", "未发生", "未记录", "未录入",
    "未产生", "尚未", "无任何", "没有任何",
    "无记录", "无数据", "无匹配", "无相符", "无对应", "无此项", "无相关",
    "不存在", "尚不存在", "查询为空", "结果为空", "为空", "暂无",
    "0 条", "0条", "0 行", "0行", "0 名", "0名", "0 项", "0项",
)


def _concludes_no_data(text: str) -> bool:
    t = text or ""
    return any(m in t for m in _NO_DATA_MARKERS)


def _looks_like_data_table(text: str) -> bool:
    """是否像在展示表格/多行数据：含 markdown 分隔行，或 >=2 行竖线开头。"""
    t = text or ""
    if re.search(r"\|\s*:?-{2,}", t):
        return True
    pipe_lines = sum(1 for ln in t.splitlines() if ln.strip().startswith("|"))
    return pipe_lines >= 2


def _emptyset_conflict(row_count, answer: str) -> str | None:
    """①空集矛盾检测：final_sql 执行结果为 0 行，回答却展示了数据行、
    且没有任何"未找到/没有记录"的结论——典型幻觉顶替。返回打回理由或 None。

    只对"确证的空集"（row_count==0）判定；None（行数未知）保守跳过。
    """
    if row_count != 0:
        return None
    if _concludes_no_data(answer):
        return None               # 已结论先行（含合法补充标注）→ 放行
    if not _looks_like_data_table(answer):
        return None               # 没有展示表格数据，不属本检测范畴
    return (
        "你的 final_sql 执行结果为空集（0 行），但回答里给出了表格/多行数据，"
        "且没有任何「没有找到符合条件记录」的结论——这是拿邻近数据顶替空集结果。"
        "空集必须结论先行：先明确回答「没有找到符合问题所述条件的记录」；"
        "若确要补充放宽条件的相近数据，必须放在结论之后，并标注"
        "「未找到问题所述情形；以下为放宽条件的相近记录，仅供参考」。"
        "请改正后重新交卷。"
    )


def _reject_once(runtime, reason: str, sql: str) -> None:
    """门禁打回，最多一次；预算已用完则不抛（调用处照常放行）。"""
    if runtime.gate_rejects >= 1:
        logger.warning("交卷门禁打回一次后仍不合格，带缺陷放行：%s", sql[:120])
        return
    runtime.gate_rejects += 1
    runtime.think("🛂", "交卷门禁：打回重做", reason, status="error")
    raise ModelRetry(reason)


def _make_output_gate(runtime, db):
    """构建 pydantic-ai output_validator 用的交卷门禁。

    判定次序（确定性规则）：
      1. final_sql 本轮真实执行成功过 → 放行，不重跑；
      2. 没执行过（或执行过但当时报错）→ 代码原样再跑一次（仍过只读安全
         守卫）：成功 → 继续检查；报错 → 打回；
      3. ①空集矛盾检测：执行结果为 0 行、回答却展示数据表且无"未找到"
         结论 → 打回（业务模式的合法补充自带"未找到…仅供参考"，不误伤）；
      4. 打回最多一次，之后带缺陷放行——防止验证风暴烧光轮次。
    语义对不对题（条件保真、列数）仍由提示词层负责，门禁只管"可执行、
    确实执行过、空集不撒谎"。
    """
    def gate(output):
        if not isinstance(output, FinalAnswer):
            return output
        sql = (output.final_sql or "").strip()
        if not sql or db is None:
            return output          # 澄清/拒答等无 SQL 的交卷，不归门禁管
        norm = _sql_norm(sql)
        hit = next((e for e in runtime.executed_sqls if e["norm"] == norm), None)
        if hit is not None and hit["ok"]:
            # 正常交卷路径：查询已成功。再做①空集矛盾检测
            conflict = _emptyset_conflict(hit.get("row_count"), output.answer)
            if conflict:
                _reject_once(runtime, conflict, sql)
            return output
        # 没跑过 / 跑过但报错 → 原样验证执行
        try:
            res = db.execute_sql(sql)
        except Exception as exc:  # noqa: BLE001 - 门禁自身异常不能拦死答题
            logger.warning("交卷门禁验证执行异常，放行：%s", exc)
            return output
        ok = isinstance(res, dict) and res.get("success") is True \
            and not res.get("error")
        # 门禁验证执行绕过工具层直连 Database：成功时结果在 "rows" 里
        rc = len(res.get("rows") or []) if isinstance(res, dict) else None
        runtime.executed_sqls.append({"norm": norm, "ok": bool(ok),
                                      "row_count": rc})
        if ok:
            runtime.think("🛂", "交卷门禁",
                          "final_sql 未预执行，验证执行成功"
                          + ("（空集）" if rc == 0 else f"（{rc} 行）"))
            conflict = _emptyset_conflict(rc, output.answer)
            if conflict:
                _reject_once(runtime, conflict, sql)
            return output
        reason = ("你交卷的 SQL 本轮没有成功执行过；门禁原样执行仍然失败：\n"
                  + str(res.get("error") if isinstance(res, dict) else res)[:300]
                  + "\n请修正后用 execute_sql 真正执行成功，再交同一条 SQL；"
                    "或把本轮真正用来答题的那条查询填入 final_sql。")
        _reject_once(runtime, reason, sql)   # 最多打回一次
        return output
    return gate


# ------------------------------------------------------------
# 长期记忆（few-shot 案例库）：自动注入 + 自动学习
# ------------------------------------------------------------
def _fewshot_enabled() -> bool:
    return (os.getenv("FEWSHOT_AUTO_INJECT", "1") or "").strip().lower() \
        not in ("0", "false", "no", "off")


def _auto_learn_enabled() -> bool:
    return (os.getenv("FEWSHOT_AUTO_LEARN", "1") or "").strip().lower() \
        not in ("0", "false", "no", "off")


def _fmt_examples(examples: list) -> str:
    """把检索到的案例拼成注入 system prompt 的参考区。

    只给"问题→SQL"配对；schema 字段可能是一大段建表文本，塞进 prompt
    既费 token 又干扰，案例里的表名/列名本来就禁止照抄（规则已写明）。
    """
    lines = []
    n = 0
    for ex in examples:
        q = (ex.get("question") or "").strip()
        sql = " ".join((ex.get("sql") or "").strip().split())
        if not q or not sql:
            continue
        n += 1
        src = ex.get("schema") or ""
        tag = f"（库：{src}）" if 0 < len(src) <= 60 else ""
        lines.append(f"{n}. Q: {q}{tag}\n   SQL: {sql}")
    if not lines:
        return ""
    header = (
        "\n\n## 参考案例（长期记忆）\n"
        "以下是历史成功问答中最相似的案例，只参考其 SQL 写法思路；"
        "表名、列名、筛选值和 SQL 方言一律以当前数据库的实际结构为准，"
        "禁止照抄案例里的名字或字面值：\n"
    )
    return header + "\n".join(lines)


def _learn_sql(fewshot, question: str, sql: str, database_name: str | None) -> bool:
    """把成功的 问题→SQL 沉淀进长期记忆（写 fewshot_auto.json，不碰种子）。"""
    if fewshot is None or not sql:
        return False
    try:
        return bool(fewshot.add_example(
            question, sql, schema=database_name or "", source="auto",
            prompt_ver=PROMPT_VERSION))
    except Exception as exc:  # noqa: BLE001 - 记忆沉淀失败不影响答题
        logger.warning("长期记忆沉淀失败：%s", exc)
        return False


@dataclass
class AgentContext:
    """一次运行内的共享状态（工具通过闭包访问它）。"""

    tool_map: dict
    clarification_callback: Callable[[str, list], str | None] | None = None
    thinking_callback: Callable[..., None] | None = None
    last_sql: str | None = None
    # 交卷门禁账本：本轮每次 execute_sql 的归一化文本 + 是否执行成功
    executed_sqls: list[dict] = field(default_factory=list)
    gate_rejects: int = 0
    last_result_id: str | None = None
    chart_images: list[str] = field(default_factory=list)
    # 本轮 execute_sql 生成的结果；read_result_page 默认只能读这些。
    current_result_ids: set[str] = field(default_factory=set)
    allow_previous_results: bool = False

    def think(self, icon: str, title: str, detail: str = "", status: str = "info") -> None:
        if self.thinking_callback:
            try:
                self.thinking_callback(icon, title, detail, status)
            except Exception:  # noqa: BLE001 - 界面回调失败不影响查询
                pass

    def call(self, name: str, args: dict) -> dict:
        if name == "read_result_page":
            result_id = args.get("result_id")
            if (
                result_id
                and result_id not in self.current_result_ids
                and not self.allow_previous_results
            ):
                return {
                    "error": (
                        "该 result_id 来自之前的查询，当前是新的问题。"
                        "请重新调用 execute_sql 查询最新结果。"
                    ),
                    "hint": (
                        "只有用户明确要求“继续看上一轮结果 / 继续分页 / "
                        "基于上次结果”时，才允许读取旧结果。"
                    ),
                }

        self.think("🔧", f"调用工具：{name}", _brief(args))
        fn = self.tool_map.get(name)
        if fn is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            result = fn(**args)
        except Exception as exc:  # noqa: BLE001 - 工具异常转为可读错误
            logger.error("Tool %s failed: %s", name, exc, exc_info=True)
            return {"error": f"工具执行失败：{exc}"}

        if name == "execute_sql":
            self.last_sql = args.get("sql")
            self.executed_sqls.append({
                "norm": _sql_norm(args.get("sql") or ""),
                "ok": isinstance(result, dict)
                      and result.get("success") is not False
                      and not result.get("error"),
                "row_count": (result.get("row_count")
                              if isinstance(result, dict) else None),
            })
            if isinstance(result, dict) and result.get("result_id"):
                self.last_result_id = result["result_id"]
                self.current_result_ids.add(result["result_id"])
        if name == "generate_chart" and isinstance(result, dict):
            if result.get("success") and result.get("image_path"):
                self.chart_images.append(result["image_path"])
        if name == "ask_user_clarification":
            return result

        self.think("📤", f"工具返回：{name}", _brief_result(result))
        return _jsonable(result)


def _brief(args: dict) -> str:
    try:
        text = json.dumps(args, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        text = str(args)
    return text[:300] + ("……" if len(text) > 300 else "")


def _brief_result(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)[:300]
    if "error" in result:
        return f"错误：{result['error']}"[:300]
    for key in ("row_count", "count", "message", "hint", "formatted_context"):
        if key in result:
            return str(result[key])[:300]
    return _brief(result)


def _jsonable(value: Any) -> Any:
    """把 Decimal/date/Row 等转成可序列化的结构。"""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:  # noqa: BLE001
        return {"result": str(value)}


def _build_tools(runtime: AgentContext) -> list:
    """按当前意图生成工具函数（pydantic-ai 用函数签名生成 schema）。"""

    def list_databases() -> dict:
        """列出所有数据库及其表。只在用户问"有哪些库/表结构"时使用。"""
        return runtime.call("list_databases", {})

    def list_tables() -> dict:
        """列出数据库中的全部表名。探索新问题时先调用它。"""
        return runtime.call("list_tables", {})

    def introspect_schema(table: str) -> dict:
        """查看一张表的字段、类型、是否可空、主键。table 例如 orders 或 sales_db.orders。"""
        return runtime.call("introspect_schema", {"table": table})

    def search_relevant_schema(query: str) -> dict:
        """用语义检索找出与问题相关的表和字段（适合中英文混合的描述）。"""
        return runtime.call("search_relevant_schema", {"query": query})

    def execute_sql(sql: str) -> dict:
        """执行一条只读 SQL。工具会自动补 LIMIT，并且只返回小预览和 result_id。"""
        return runtime.call("execute_sql", {"sql": sql})

    def read_result_page(result_id: str, offset: int = 0, limit: int = 100) -> dict:
        """读取完整查询结果的某一页。offset 从 0 开始，limit 最大 1000。"""
        return runtime.call(
            "read_result_page",
            {"result_id": result_id, "offset": offset, "limit": limit},
        )

    def analyze_data(columns: str, rows_json: str) -> dict:
        """对查询结果做统计分析：均值、中位数、分位数、异常值、相关性、趋势。"""
        return runtime.call(
            "analyze_data", {"columns": columns, "rows_json": rows_json}
        )

    def generate_chart(
        columns: str,
        rows_json: str,
        chart_type: str = "bar",
        title: str = "",
    ) -> dict:
        """根据查询结果画图，chart_type 可选 bar / line / pie / scatter。"""
        return runtime.call(
            "generate_chart",
            {
                "columns": columns,
                "rows_json": rows_json,
                "chart_type": chart_type,
                "title": title,
            },
        )

    def search_knowledge_base(query: str) -> dict:
        """检索已保存的业务口径、指标定义和 SQL 模式。"""
        return runtime.call("search_knowledge_base", {"query": query})

    def discover_table_relations(table: str, depth: int = 2) -> dict:
        """沿外键关系找出与某张表相关的表（深度 1-3）。"""
        return runtime.call(
            "discover_table_relations", {"table": table, "depth": depth}
        )

    def build_wide_table(table: str, depth: int = 2) -> dict:
        """以某张表为中心生成宽表 JOIN SQL。"""
        return runtime.call("build_wide_table", {"table": table, "depth": depth})

    def ask_user_clarification(clarification_question: str, options: str) -> dict:
        """向用户提问澄清。options 是 JSON 数组字符串，提供 2-3 个互斥选项。"""
        if runtime.clarification_callback:
            try:
                opts = json.loads(options) if isinstance(options, str) else list(options)
            except (ValueError, TypeError):
                opts = []
            choice = runtime.clarification_callback(clarification_question, opts)
            if choice:
                return {"user_choice": choice}
            return {
                "user_skipped": True,
                "message": "用户选择跳过澄清，请基于现有信息做出最合理的判断并继续。",
            }
        return {
            "user_skipped": True,
            "message": "无法获取用户输入，请基于现有信息继续。",
        }

    available = {
        "list_databases": list_databases,
        "list_tables": list_tables,
        "introspect_schema": introspect_schema,
        "search_relevant_schema": search_relevant_schema,
        "execute_sql": execute_sql,
        "read_result_page": read_result_page,
        "analyze_data": analyze_data,
        "generate_chart": generate_chart,
        "search_knowledge_base": search_knowledge_base,
        "discover_table_relations": discover_table_relations,
        "build_wide_table": build_wide_table,
        "ask_user_clarification": ask_user_clarification,
    }
    return available


class PydanticAgent:
    """与旧 Agent 保持相同 run() 接口的 pydantic-ai 实现。"""

    def __init__(
        self,
        db,
        llm=None,
        linker=None,
        fewshot=None,
        clarifier=None,
        thinking_callback=None,
        max_history_turns: int = 5,
        thread_store: ThreadStore | None = None,
        thread_id: str | None = None,
        database_name: str | None = None,
    ) -> None:
        from src.tools import create_tool_map

        self.db = db
        self.llm = llm
        self.linker = linker
        self.fewshot = fewshot
        self.clarifier = clarifier
        self._thinking_callback = thinking_callback
        self.max_history_turns = max_history_turns
        self.tool_map = create_tool_map(db, linker, fewshot, clarifier, llm)
        self.conversation_history: list[dict] = []
        self.thread_store = thread_store or get_thread_store()
        self.thread_id = thread_id
        self.database_name = database_name
        self._history_loaded = False
        self._message_history: list = []

    # ------------------------------------------------------------------
    # 会话历史
    # ------------------------------------------------------------------
    def _load_thread(self) -> list:
        if self._history_loaded:
            return self._message_history
        self._history_loaded = True
        if not self.thread_id:
            return []
        raw = self.thread_store.load_raw(self.thread_id)
        if not raw:
            return []
        try:
            self._message_history = list(
                ModelMessagesTypeAdapter.validate_json(raw["messages_json"])
            )
            logger.info(
                "恢复会话 %s：%d 条历史消息", self.thread_id, len(self._message_history)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("恢复会话失败（%s），将开始新会话：%s", self.thread_id, exc)
            self._message_history = []
        return self._message_history

    def _persist(self, messages: list, summary: str, question: str = "") -> None:
        try:
            if not self.thread_id:
                # 会话标题用用户问题，而不是模型回答；列表里更容易辨认。
                title = " ".join((question or summary or "新会话").split())[:40]
                created = self.thread_store.create(
                    title=title,
                    database_name=self.database_name,
                    model_name=LLM_MODEL,
                )
                self.thread_id = created.id
            payload = ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")
            self.thread_store.save(
                self.thread_id,
                payload,
                database_name=self.database_name,
                model_name=LLM_MODEL,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("保存会话失败：%s", exc)

    def new_thread(self) -> str:
        created = self.thread_store.create(
            database_name=self.database_name, model_name=LLM_MODEL
        )
        self.thread_id = created.id
        self._message_history = []
        self._history_loaded = True
        return created.id

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def run(
        self,
        question: str,
        clarification_callback=None,
        conversation_context: list | None = None,
        intent: str | None = None,
    ) -> dict:
        started = time.time()
        runtime = AgentContext(
            tool_map=self.tool_map,
            clarification_callback=clarification_callback,
            thinking_callback=self._thinking_callback,
            allow_previous_results=allows_previous_results(question),
        )

        intent = intent or self._guess_intent(question)
        tool_defs = get_tool_definitions(intent)
        tool_names = {t["function"]["name"] for t in tool_defs}
        all_tools = _build_tools(runtime)
        tools = [fn for name, fn in all_tools.items() if name in tool_names]

        runtime.think(
            "🚀",
            "开始处理查询",
            f"意图：{intent}；本次加载 {len(tools)} 个工具",
        )

        # 长期记忆：先语义检索相似历史案例，注入 system prompt（不依赖
        # 模型主动调工具，保证一定用上）
        memory_block = ""
        if _fewshot_enabled() and self.fewshot is not None:
            try:
                examples = self.fewshot.retrieve(
                    question,
                    top_k=int(os.getenv("FEWSHOT_TOP_K", str(FEWSHOT_TOP_K))),
                    min_sim=float(os.getenv("FEWSHOT_MIN_SIM", str(FEWSHOT_MIN_SIM))),
                    prompt_ver=PROMPT_VERSION,
                )
                memory_block = _fmt_examples(examples)
            except Exception as exc:  # noqa: BLE001 - 记忆失败不能拖垮查询
                logger.warning("长期记忆检索失败：%s", exc)
        if memory_block:
            runtime.think("🧠", "长期记忆命中",
                          "已把 %d 个相似历史案例作为参考" % memory_block.count("\n   SQL: "))

        try:
            model = self._build_model()
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "sql": None,
                "result": None,
                "error": f"模型初始化失败：{exc}",
                "iterations": 0,
            }

        agent = Agent(
            model,
            system_prompt=(SYSTEM_PROMPT
                           + (_SUPPLEMENT_RULE if _supplement_enabled() else "")
                           + memory_block),
            tools=tools,
            # 输出类型必须声明在构造器：pydantic-ai ≥2.x 规定"带 output_validator
            # 的 agent 不允许 run 时再传自定义 output_type"
            output_type=FinalAnswer,
            retries=1,
            tool_timeout=AGENT_TOOL_TIMEOUT,
        )
        if _gate_enabled():
            agent.output_validator(_make_output_gate(runtime, self.db))

        history = self._load_thread()
        try:
            result = agent.run_sync(
                question,
                message_history=history or None,
                usage_limits=UsageLimits(request_limit=AGENT_MAX_ITERATIONS),
                timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("pydantic-ai run failed: %s", exc, exc_info=True)
            runtime.think("❌", "查询失败", str(exc)[:300], status="error")
            save_trace(
                question=question,
                sql=runtime.last_sql,
                schema_used="",
                result_summary=None,
                success=False,
                error=str(exc),
                iterations=0,
            )
            return {
                "success": False,
                "sql": runtime.last_sql,
                "result": None,
                "error": str(exc),
                "iterations": 0,
            }

        output = result.output
        if isinstance(output, FinalAnswer):
            answer = output.answer
            # 模型声明的"答题 SQL"优先于最后执行的 SQL（消灭验证查询顶掉答案的问题）
            if output.final_sql and output.final_sql.strip():
                runtime.last_sql = output.final_sql.strip()
        else:
            answer = output if isinstance(output, str) else str(output)
        messages = list(result.all_messages())
        self._message_history = messages
        self._persist(messages, answer, question)

        # 完整结果从落盘文件里取回，供界面展示
        rows = None
        columns = None
        if runtime.last_result_id:
            try:
                data = get_result_store().load(runtime.last_result_id)
                rows = data.get("rows")
                columns = data.get("columns")
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取完整结果失败：%s", exc)

        self.conversation_history.append(
            {"question": question, "summary": answer[:300], "sql": runtime.last_sql or ""}
        )
        if len(self.conversation_history) > self.max_history_turns * 2:
            self.conversation_history = self.conversation_history[-self.max_history_turns:]

        # 长期记忆：本次产出了 SQL 就算成功，自动沉淀（去重由案例库负责；
        # 评测时用 FEWSHOT_AUTO_LEARN=0 关闭，避免跨题污染）
        if _auto_learn_enabled() and runtime.last_sql:
            if _learn_sql(self.fewshot, question, runtime.last_sql,
                          self.database_name):
                runtime.think("💾", "长期记忆", "已把本次问答存入案例库",
                              status="done")

        runtime.think("✨", "查询处理完成", "已生成最终结果", status="done")
        save_trace(
            question=question,
            sql=runtime.last_sql,
            schema_used="",
            result_summary=answer,
            success=True,
            error=None,
            iterations=len(result.new_messages()),
        )

        return {
            "success": True,
            "sql": runtime.last_sql,
            "result": {
                "message": answer,
                "rows": rows,
                "columns": columns,
                "chart_images": runtime.chart_images or None,
                "column_translations": None,
            },
            "error": None,
            "iterations": len(result.new_messages()),
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _build_model(self) -> OpenAIChatModel:
        import os

        api_key = os.getenv("LLM_API_KEY", LLM_API_KEY)
        base_url = os.getenv("LLM_BASE_URL", LLM_BASE_URL)
        model_name = os.getenv("LLM_MODEL", LLM_MODEL)
        if not api_key or not base_url or not model_name:
            raise RuntimeError(
                "缺少 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，请先配置。"
            )
        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        return OpenAIChatModel(model_name, provider=provider)

    @staticmethod
    def _guess_intent(question: str) -> str:
        """和旧版一致的轻量意图判断：只用于选择工具集，不影响回答。"""
        q = question or ""
        if any(k in q for k in ("有哪些数据库", "有哪些表", "所有表", "表结构", "库结构")):
            return "schema"
        if any(k in q for k in ("所有信息", "完整视图", "全部数据", "关联起来", "宽表")):
            return "wide"
        if any(k in q for k in ("图表", "画图", "折线", "柱状", "饼图", "可视化")):
            return "chart"
        if any(k in q for k in ("有哪些", "列出", "显示所有", "都有什么")):
            return "listing"
        if any(k in q for k in ("什么是", "解释", "定义", "口径")):
            return "knowledge"
        return "analytics"
