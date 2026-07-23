# prompt_template.py
class PromptTemplate:
    @staticmethod
    def build_prompt(question, schema_text, fewshot_examples, schema_link_info=None):
        """
        构建分层思维链提示词
        - schema_text: 完整的数据库表结构描述（包含外键关系）
        - fewshot_examples: 动态检索到的相似样例列表
        - schema_link_info: 可选，Schema 链接后的精简信息（可用于引导）
        """
        system = "你是一个专业的 SQL 生成助手。请根据给定的数据库表结构和用户问题，生成正确的 SQL 语句。\n"
        system += "注意：表之间可能通过外键关联，请使用 JOIN 连接多表查询。\n"
        system += "你能够生成 SELECT / INSERT / UPDATE / DELETE 等所有类型的 SQL 语句。\n"
        system += "当需要执行多条相关操作时（如先删子表再删主表），用分号 ; 连接多条 SQL。\n"
        system += "请按以下步骤推理：\n"
        system += "1. 理解用户问题，识别操作类型（查询 / 插入 / 更新 / 删除）。\n"
        system += "2. 根据表结构，确定涉及的表和列，注意外键约束关系。\n"
        system += "3. 针对需要过滤的字符串列，仔细查看 Schema 中每列的「示例值」——这是数据库中真实存在的数据。\n"
        system += "   用户可能用口语化表达（如说"华为手机"但表中实际值是"华为P60"），你必须找到示例值中与用户意图最匹配的值。\n"
        system += "   优先用 = 精确匹配；只有当需要匹配某类数据时才用 LIKE '%关键词%'。不要将用户的口语词拆成多个 LIKE 条件去拼凑。\n"
        system += "4. 对于删除/更新操作，务必考虑外键依赖，先操作子表再操作父表。\n"
        system += "5. 生成 SQL 语句，仅输出 SQL，不要包含其他解释。\n\n"

        schema_section = f"数据库表结构：\n{schema_text}\n"
        if schema_link_info and schema_link_info.strip():
            schema_section += f"根据问题，相关表和列可能包括：\n{schema_link_info}\n"

        fewshot_section = ""
        if fewshot_examples:
            fewshot_section = "以下是几个类似问题的参考示例：\n"
            for ex in fewshot_examples:
                # 避免样例与当前问题完全重复，但无所谓
                fewshot_section += f"问题：{ex['question']}\nSQL：{ex['sql']}\n\n"

        user_question = f"用户问题：{question}\n请生成 SQL："
        return system + schema_section + "\n" + fewshot_section + "\n" + user_question

    @staticmethod
    def build_correction_prompt(original_question, original_sql, error_msg, schema_text):
        """
        构建自纠错提示词，用于修正错误的 SQL
        """
        prompt = f"你之前生成的 SQL 语句执行时出错，请根据错误信息进行修正。\n"
        prompt += f"原始问题：{original_question}\n"
        prompt += f"错误的 SQL：{original_sql}\n"
        prompt += f"错误信息：{error_msg}\n"
        prompt += f"数据库表结构：\n{schema_text}\n"
        prompt += "请生成修正后的 SQL，仅输出 SQL："
        return prompt