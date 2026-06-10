import os, json
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
api = HfApi()

# Check old space
print("=== OLD SPACE (Tradingbot) ===")
try:
    old = api.get_space_runtime("ShabanDogar/Tradingbot", token=token)
    old_raw = old.raw
    print(f"  Stage: {old_raw['stage']}")
    print(f"  Domain: {old_raw['domains'][0]['domain']}")
    print(f"  SHA: {old_raw.get('sha', 'N/A')}")
except Exception as e:
    print(f"  Error: {e}")

# Check new space
print("=== NEW SPACE (TradingBot) ===")
try:
    new = api.get_space_runtime("ShabanDogar/TradingBot", token=token)
    new_raw = new.raw
    print(f"  Stage: {new_raw['stage']}")
    print(f"  Domain: {new_raw['domains'][0]['domain']}")
    print(f"  SHA: {new_raw.get('sha', 'N/A')}")
except Exception as e:
    print(f"  Error: {e}")

# Check old space info
print("\n=== OLD SPACE INFO ===")
try:
    old_info = api.space_info("ShabanDogar/Tradingbot", token=token)
    print(f"  SDK: {old_info.sdk}")
    print(f"  SHA: {old_info.sha}")
except Exception as e:
    print(f"  Error: {e}")

# Check new space info
print("=== NEW SPACE INFO ===")
try:
    new_info = api.space_info("ShabanDogar/TradingBot", token=token)
    print(f"  SDK: {new_info.sdk}")
    print(f"  SHA: {new_info.sha}")
except Exception as e:
    print(f"  Error: {e}")
