"""clarifier.py - Ambiguity detection and user clarification for NL2SQL.

When a user's natural language query is ambiguous (e.g., "查询最高分" could mean
the highest-scoring student, the highest course score, etc.), this module:
  1. Asks the LLM to detect ambiguity given the schema
  2. Generates multiple-choice clarification options
  3. Refines the query based on user's choice before SQL generation.
"""

import json
import logging
import re

logger = logging.getLogger(__name__)


class Clarifier:
    """Detects ambiguous NL queries and resolves them via user clarification."""

    def __init__(self, llm):
        self.llm = llm

    def check_ambiguity(self, question: str, schema_text: str) -> dict:
        """Analyse whether *question* is ambiguous given *schema_text*.

        Returns dict with keys:
            is_ambiguous: bool
            clarifications: list of {"prompt": str, "options": [str, ...]}
        """
        # 1. Try LLM-based detection first.
        result = self._llm_detect(question, schema_text)
        if result is not None and result["is_ambiguous"]:
            logger.info("LLM detected ambiguity: %d clarification(s)",
                        len(result["clarifications"]))
            return result

        # 2. Fallback: lightweight keyword heuristics.
        heuristic = self._heuristic_detect(question, schema_text)
        if heuristic["is_ambiguous"]:
            logger.info("Heuristic detected ambiguity: %d clarification(s)",
                        len(heuristic["clarifications"]))

        if result is not None and not result["is_ambiguous"]:
            return result
        return heuristic

    def apply_clarification(self, original_question: str, answers: list) -> str:
        """Append user's clarification choices to the original question."""
        parts = [original_question]
        for prompt, choice in answers:
            parts.append(f"[补充说明：{prompt} -> {choice}]")
        refined = "。".join(parts)
        logger.info("Refined question: %s", refined)
        return refined

    # ------------------------------------------------------------------
    # LLM-based detection
    # ------------------------------------------------------------------

    def _llm_detect(self, question: str, schema_text: str) -> dict | None:
        """Use the LLM to judge ambiguity and propose options."""
        if self.llm is None:
            return None
        prompt = self._build_ambiguity_prompt(question, schema_text)
        raw = self.llm.generate(prompt)
        if not raw:
            logger.warning("LLM returned empty response for ambiguity check.")
            return None
        return self._parse_ambiguity_response(raw)

    def _build_ambiguity_prompt(self, question: str, schema_text: str) -> str:
        lines = [
            "你是一个NL2SQL的歧义检测助手。请分析用户查询是否存在歧义。",
            "",
            f"数据库Schema:",
            f"{schema_text}",
            "",
            f"用户查询: {question}",
            "",
            "如果查询含义清晰、不存在多种理解方式，请回复：",
            "CLEAR",
            "",
            "如果查询可能存在歧义（例如字段含义不明确、过滤条件模糊、聚合方式有多种解读等），",
            "请以如下格式回复（可提出多条澄清问题）：",
            "AMBIGUOUS",
            "Q: <简短的澄清问题>",
            "A: <选项A的描述>",
            "B: <选项B的描述>",
            "C: <选项C的描述>",
            "---",
            "Q: <第二条澄清问题>",
            "A: ...",
            "B: ...",
            "",
            "规则：",
            '- 每条澄清问题提供2-3个互斥选项。',
            '- 选项描述要具体（例如不要说「最高分」，要说「数学成绩最高的学生姓名」）。',
            '- 不要生成与数据库无关的选项。',
            '- 只在确实存在歧义时标记为AMBIGUOUS，不要过度检测。',
        ]
        return "\n".join(lines)

    def _parse_ambiguity_response(self, raw: str) -> dict | None:
        """Parse the LLM's structured response into our dict format."""
        text = raw.strip()
        if text.upper().startswith("CLEAR"):
            return {"is_ambiguous": False, "clarifications": []}

        if not text.upper().startswith("AMBIGUOUS"):
            if re.search(r"\bQ\s*:\s*.+", text, re.IGNORECASE):
                pass  # continue parsing
            else:
                return {"is_ambiguous": False, "clarifications": []}

        clarifications = []
        blocks = re.split(r"\n\s*---\s*\n|\n(?=Q\s*:)", text, flags=re.IGNORECASE)

        for block in blocks:
            block = block.strip()
            block = re.sub(r"^AMBIGUOUS\s*\n?", "", block, flags=re.IGNORECASE).strip()
            if not block:
                continue

            q_match = re.search(
                r"Q\s*:\s*(.+?)(?=\n\s*[A-C]\s*:|\Z)",
                block, re.IGNORECASE | re.DOTALL,
            )
            if not q_match:
                continue
            prompt = q_match.group(1).strip()

            options = re.findall(
                r"([A-C])\s*:\s*(.+?)(?=\n\s*[A-C]\s*:|\n\s*Q\s*:|\n?\Z)",
                block, re.IGNORECASE | re.DOTALL,
            )
            if not options:
                continue

            clarifications.append({
                "prompt": prompt,
                "options": [opt[1].strip() for opt in options],
            })

        if not clarifications:
            return {"is_ambiguous": False, "clarifications": []}

        return {"is_ambiguous": True, "clarifications": clarifications}

    # ------------------------------------------------------------------
    # Heuristic fallback (keyword-based)
    # ------------------------------------------------------------------

    def _heuristic_detect(self, question: str, schema_text: str) -> dict:
        """Lightweight keyword heuristics for common Chinese ambiguity patterns."""
        clarifications = []

        # Pattern 1: "最高"/"最大" + category but no explicit entity
        if re.search(r"最高|最大|最低|最小", question):
            if "学生" not in question and "课程" not in question and "老师" not in question:
                clarifications.append({
                    "prompt": "你指的'最高/最低'是关于什么？",
                    "options": [
                        "成绩最高/最低的记录",
                        "年龄最大/最小的学生",
                        "某个科目成绩最高/最低的学生",
                    ],
                })

        # Pattern 2: "成绩" alone could be ambiguous
        if "成绩" in question and not re.search(
            r"平均|总|最高|最低|及格|不及格|数学|英语|物理", question
        ):
            clarifications.append({
                "prompt": "你想查询成绩的什么信息？",
                "options": [
                    "查看所有学生的各科成绩",
                    "查看某个学生的全部成绩",
                    "按平均分排名",
                ],
            })

        # Pattern 3: "排名" without specifying what to rank by
        if "排名" in question and "按" not in question:
            clarifications.append({
                "prompt": "你想按什么标准排名？",
                "options": [
                    "按平均分排名",
                    "按总成绩排名",
                    "按某单科成绩排名",
                ],
            })

        if clarifications:
            return {"is_ambiguous": True, "clarifications": clarifications}
        return {"is_ambiguous": False, "clarifications": []}
