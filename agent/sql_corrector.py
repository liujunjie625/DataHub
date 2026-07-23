# sql_corrector.py
import logging
import re
from database import Database
from llm_api import LLMAPI
from prompt_template import PromptTemplate
from config import MAX_CORRECTION_ATTEMPTS

logger = logging.getLogger(__name__)

class SQLCorrector:
    def __init__(self, db: Database, llm: LLMAPI):
        self.db = db
        self.llm = llm

    def correct(self, question, sql, schema_text):
        attempt = 0
        current_sql = sql
        while attempt < MAX_CORRECTION_ATTEMPTS:
            # 语法校验
            valid, error = self.db.validate_sql_syntax(current_sql)
            if not valid:
                logger.info(f"Syntax error, attempt {attempt+1}: {error}")
                prompt = PromptTemplate.build_correction_prompt(question, current_sql, error, schema_text)
                new_sql = self.llm.generate(prompt)
                if not new_sql:
                    break
                current_sql = self._extract_sql(new_sql)
                attempt += 1
                continue

            # 执行测试（事务+回滚，不产生副作用）
            test_ok, test_err = self.db.test_sql(current_sql)
            if test_ok:
                logger.info("SQL executed successfully after correction.")
                return current_sql, True, None
            else:
                logger.info(f"Execution error, attempt {attempt+1}: {test_err}")
                prompt = PromptTemplate.build_correction_prompt(question, current_sql, test_err, schema_text)
                new_sql = self.llm.generate(prompt)
                if not new_sql:
                    break
                current_sql = self._extract_sql(new_sql)
                attempt += 1

        logger.warning("Max correction attempts reached.")
        return current_sql, False, "Failed to correct SQL."

    def _extract_sql(self, llm_output):
        # 提取 SQL 代码块（支持多语句）
        pattern = r"```sql\s*(.*?)\s*```"
        match = re.search(pattern, llm_output, re.DOTALL)
        if match:
            return match.group(1).strip()
        # 查找以 SQL 关键字开头的所有行（支持多语句，如两个 DELETE）
        sql_keywords = ('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH')
        lines = llm_output.split('\n')
        sql_lines = [
            line.strip() for line in lines
            if line.strip().upper().startswith(sql_keywords)
        ]
        if sql_lines:
            return '\n'.join(sql_lines)
        return llm_output.strip()