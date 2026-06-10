"""Push the trading bot to Hugging Face Spaces using HF Hub API."""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, login, create_commit, CommitOperationAdd

def main():
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        print("ERROR: HF_TOKEN environment variable not set")
        sys.exit(1)

    repo_id = "ShabanDogar/Tradingbot"
    work_dir = Path(".")

    # Login
    login(token=token, add_to_git_credential=False)
    print("[OK] Logged in to Hugging Face")

    # Upload files directly via HF Hub API (no git needed)
    api = HfApi()

    files_to_upload = [
        "main_bot.py",
        "Dockerfile",
        "requirements.txt",
        "dashboard.html",
        ".env.example",
        ".gitignore",
        ".dockerignore",
        "README.md",
    ]

    operations = []
    for f in files_to_upload:
        path = work_dir / f
        if path.exists():
            operations.append(CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(path)))
            print(f"  [OK] {f} ({path.stat().st_size:,} bytes)")
        else:
            print(f"  [--] {f} not found -- skipping")

    if not operations:
        print("[FAIL] No files to upload")
        sys.exit(1)

    print(f"\nPushing {len(operations)} files to {repo_id}...")

    try:
        create_commit(
            repo_id=repo_id,
            repo_type="space",
            operations=operations,
            commit_message="Deploy trading bot v4\n\n- 3-strategy engine: EMA Bounce, MACD+SMA Pullback, RSI+MACD Confluence\n- Zero Line Filter for MACD, divergence detection\n- 14-instrument scan on 1-hour candles, 3% risk per trade\n- /strategies/scan, /strategy/analyze endpoints + live dashboard",
            token=token,
        )
        print("\n[OK] SUCCESS -- All files pushed to Hugging Face Spaces!")
        print(f"\n  Your bot is live at:")
        print(f"  -> https://huggingface.co/spaces/{repo_id}")
        print(f"\n  HF will auto-build and deploy.")
        print(f"  Watch the build log:")
        print(f"  -> https://huggingface.co/spaces/{repo_id}/settings")
        print(f"\n  Once built, your bot API will be at:")
        print(f"  -> https://ShabanDogar-Tradingbot.hf.space")
        print(f"\n  Set env vars (secrets) in:")
        print(f"  -> https://huggingface.co/spaces/{repo_id}/settings")
    except Exception as e:
        print(f"\n[FAIL] Upload failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
