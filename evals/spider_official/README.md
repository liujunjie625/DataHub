# spider_official —— 原样引用的 Spider 官方评测代码

- 来源：https://github.com/taoyds/test-suite-sql-eval （master 分支），Spider 官方当前指标 Test Suite / Execution Accuracy 的实现。
- 文件为 vendor 拷贝，请勿手改；升级时整文件替换。
- exec_eval.eval_exec_match 负责结果集比较（列序容错、ORDER BY/DISTINCT/LIMIT 规则）。
- process_sql 把 SQL 解析成 Spider 结构，供 eval_exec_match 做列映射；dev.json 里自带的 sql 字段已是解析结果。
