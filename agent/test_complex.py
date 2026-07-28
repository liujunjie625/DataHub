import sys, json, logging
logging.basicConfig(level=logging.WARNING)

from agent.database import database
from agent.llm_api import LLMAPI
from agent.dynamic_fewshot import DynamicFewShot
from agent.schema_linker import SchemaLinker
from agent.clarifier import clarifier
from agent.agent import agent

print("=" * 70)
print("NL2SQL Agent - Complex Query Tests")
print("=" * 70)

db = Database()
llm = LLMAPI()
fewshot = DynamicFewShot()
linker = SchemaLinker(db)
clarifier = Clarifier(llm)
agent = Agent(db, llm, linker, fewshot, clarifier)

test_queries = [
    ("Multi-table JOIN + aggregation", "查询每个客户的总消费金额，按消费金额从高到低排序"),
    ("Subquery + comparison", "查询消费金额超过所有客户平均消费金额的客户姓名和消费总额"),
    ("Value linking (gender)", "统计女性客户中，每个会员等级的订单总数和平均订单金额"),
    ("Top-N product", "查询销量最高的3个产品，显示产品名、销量、总销售额"),
    ("Category analysis", "统计每个产品分类下的产品数量、平均价格和总销售额"),
    ("Complex filtering", "查询购买了手机类产品且订单金额大于1000元的客户姓名和订单详情"),
    ("Time-window", "查询最近30天内注册的客户中，已经下单的客户数量和下单总金额"),
    ("Review analysis", "查询评分低于3分的产品名称及其平均评分，按评分从低到高排列"),
    ("Inventory + sales", "查询库存不足50件且月销量超过20件的产品名称及补货建议"),
    ("Customer profile", "查询每个客户的完整画像：姓名、会员等级、总订单数、总消费金额、常用收货城市、最近一次购买时间"),
]

for i, (name, q) in enumerate(test_queries, 1):
    print(f"\n{'=' * 70}")
    print(f"Test {i}: [{name}] {q}")
    print(f"{'=' * 70}")
    try:
        result = agent.run(q)
        if result["success"]:
            print(f"  Iterations: {result['iterations']}")
            if result.get("sql"):
                print(f"  SQL: {result['sql'][:300]}")
            if result.get("result", {}).get("rows"):
                rows = result["result"]["rows"]
                cols = result["result"]["columns"]
                print(f"  Rows: {len(rows)} | Columns: {cols}")
                for row in rows[:5]:
                    print(f"    {[str(v)[:30] for v in row]}")
            else:
                print(f"  Message: {result.get('result', {}).get('message', 'N/A')[:200]}")
        else:
            print(f"  FAILED: {result.get('error', 'Unknown')}")
    except Exception as e:
        print(f"  EXCEPTION: {e}")

print("\n" + "=" * 70)
print("All tests completed.")