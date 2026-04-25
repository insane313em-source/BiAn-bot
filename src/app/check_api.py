import os, time
from dotenv import load_dotenv
load_dotenv()
from binance.client import Client

key = os.environ.get("BINANCE_API_KEY")
sec = os.environ.get("BINANCE_API_SECRET")
print("key_len", len(key or ""), "sec_len", len(sec or ""))

c = Client(api_key=key, api_secret=sec)

# time sync
st = c.futures_time()
c.timestamp_offset = int(st["serverTime"]) - int(time.time() * 1000)
print("time sync ok")

# 1) 基础鉴权：获取 futures 账户信息（需要 futures 权限）
try:
    acc = c.futures_account(recvWindow=10000)
    print("futures_account OK. canTrade:", acc.get("canTrade"))
except Exception as e:
    print("futures_account FAILED:", e)

# 2) 查询持仓风险（你刚才能走到 change_leverage 之前，说明之前这一步多半已OK/或未来会用）
try:
    pr = c.futures_position_information(recvWindow=10000)
    print("futures_position_information OK. rows:", len(pr))
except Exception as e:
    print("futures_position_information FAILED:", e)

# 3) 现货鉴权（对比用，帮助判断是不是 futures 权限没开）
try:
    ai = c.get_account()
    print("spot get_account OK. balances:", len(ai.get("balances", [])))
except Exception as e:
    print("spot get_account FAILED:", e)
