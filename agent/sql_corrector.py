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

            # 执行测试
            exec_result = self.db.execute_sql(current_sql)
            if exec_result["success"]:
                logger.info("SQL executed successfully after correction.")
                return current_sql, True, None
            else:
                error_msg = exec_result.get("error", "Unknown execution error")
                logger.info(f"Execution error, attempt {attempt+1}: {error_msg}")
                prompt = PromptTemplate.build_correction_prompt(question, current_sql, error_msg, schema_text)
                new_sql = self.llm.generate(prompt)
                if not new_sql:
                    break
                current_sql = self._extract_sql(new_sql)
                attempt += 1

        logger.warning("Max correction attempts reached.")
        return current_sql, False, "Failed to correct SQL."

    def _extract_sql(self, llm_output):
        # 提取 SQL 代码块
        pattern = r"```sql\s*(.*?)\s*```"
        match = re.search(pattern, llm_output, re.DOTALL)
        if match:
            return match.group(1).strip()
        # 尝试查找以 SELECT/INSERT/UPDATE/DELETE/WITH 开头的行
        lines = llm_output.split('\n')
        for line in lines:
            line = line.strip()
            if line.upper().startswith(('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH')):
                return line
        return llm_output.strip()