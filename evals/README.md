# evals —— T2S 准确率评测（Spider 1.0）

把"改了提示词/换了模型，到底有没有变好"变成可量化回归。评测指标为
**执行准确率 EX（Execution Accuracy）**：agent 生成的 SQL 与 gold SQL
在同一个 SQLite 库上分别执行，结果集按官方规则比较。

## 快速开始

```powershell
# 前提：已解压 Spider 数据（database/ + dev.json），脚本自动探测
#       SPIDER_DATA_DIR / D:\spider_data / 项目同级 spider_data；
#       .env 配好 LLM_API_KEY，conda 主环境装好 requirements-dev.txt
cd D:\1STUDY\code\git\T2S
python evals\run_spider.py --limit 20                # 小样本冒烟
python evals\run_spider.py --stride 10 --limit 100   # 跨库抽样基线
python evals\run_spider.py --db concert_singer       # 只评一个库
python evals\run_spider.py --limit 0                 # 全部 dev（慢，先算钱）
```

常用参数：
| 参数 | 作用 |
|---|---|
| `--spider-dir` | Spider 解压目录（缺省自动探测：`SPIDER_DATA_DIR` → `D:/spider_data` → 项目同级 `spider_data`） |
| `--split dev/train` / `--data-file` | 用哪个数据文件（官方 test 答案不公开） |
| `--limit N` / `--offset N` / `--stride S` | 取题范围 / 断点续跑 / 每 S 题取 1（跨库抽样） |
| `--plug-value` | 官方宽松模式：值预测错也尝试代入 gold 的值 |
| `--keep-distinct` | 保留 DISTINCT 语义（默认两边都去掉） |
| `--out DIR` | 输出目录（默认 `evals/out/spider_<split>_<时间戳>/`） |

## 产物结构

```
evals/out/spider_dev_20261024_183613/
├── details.jsonl     每题一行：question/gold_sql/pred_sql/exec_acc/
│                     all_executed_sql/oracle_acc/error/seconds/iterations
├── summary.json      总 EX + 分库 + 分难度 + oracle 统计
├── threads_eval.db   评测专用会话库（不污染 src/threads.db）
└── results/          评测专用完整结果目录（不污染 src/results/）
```

## 两个指标怎么读

- **EX（execution_accuracy）**：严格按"本轮最后一条 execute_sql"评分，
  等价于把 agent 当作一次性答题系统。这是对外可比的口径。
- **EX ≤ execution_accuracy_with_oracle**：`oracle_acc=1`（details 里标记 △）
  表示本轮执行过的 SQL 里有**某一条**命中 gold——通常意味着模型其实
  答对了，只是随后跑了条验证/探索 SQL 把"答题 SQL"挤出了最后一条。
  这是诊断指标，用来区分"模型能力不行"和"采集口径错位"，不能当成绩报。

## spider_official/

`exec_eval.py` / `parse.py` / `process_sql.py` 原样 vendored 自
Spider 官方 [taoyds/test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval)，
勿手改；比较规则（列序敏感、ORDER BY 决定行序、DISTINCT 容错等）
以它为准，保证分数与各家论文可比。

## 注意

- **防泄漏**：不要把 dev 题目加进 `src/fewshot_examples.json`，分数会虚高。
- 评测每题都是全新 agent（零上下文、不读会话历史），题与题互不影响。
- 中文场景请改用 CSpider（库文件与 Spider 完全相同，问题为中文），
  本脚本 `--data-file` 指过去即可。
- `src/traces/` 的审计写入在评测里被静音，不会污染 git 跟踪的统计文件。