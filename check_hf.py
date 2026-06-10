"""Check HF Space deployment status."""
import os, json, httpx
from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN", "")
if not token:
    print("No HF_TOKEN set")
    exit(1)

api = HfApi()
repo_id = "ShabanDogar/TradingBot"

# Get space runtime
runtime = api.get_space_runtime(repo_id, token=token)
raw = runtime.raw
print("=== RUNTIME ===")
print(json.dumps(raw, indent=2, default=str))

# Get full space info
info = api.space_info(repo_id, token=token)
print("\n=== SPACE INFO ===")
# Print useful fields
for attr in ["id", "sha", "sdk", "private", "disabled", "cardData"]:
    val = getattr(info, attr, "N/A")
    print(f"  {attr}: {val}")

# Check if the space has the required files
print("\n=== FILES IN REPO ===")
for sib in info.siblings:
    print(f"  {sib.rfilename}")

# Check if there's an error by querying the raw space API
headers = {"Authorization": f"Bearer {token}"}
r = httpx.get(f"https://huggingface.co/api/spaces/{repo_id}", headers=headers, timeout=15)
data = r.json()

# Check for various error fields
for key in ["error", "errors", "message"]:
    if key in data:
        print(f"\n  {key}: {data[key]}")

# Check container status
rt = data.get("runtime", {})
print(f"\n  stage: {rt.get('stage')}")
print(f"  sha: {rt.get('sha', 'N/A')}")
print(f"  replicas: {rt.get('replicas', {})}")
print(f"  domains: {rt.get('domains', [])}")
if rt.get("stage") == "ERROR":
    print(f"  errorMessage: {rt.get('errorMessage', 'None')}")
