"""Start the voice-shop MCP server.

    python scripts/run_mcp.py                      # stdio (for the agent / MCP clients)
    python scripts/run_mcp.py --transport http     # streamable HTTP at http://127.0.0.1:8765/mcp
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # so data/index and logs/ resolve no matter where it's launched from

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.mcp_server.server import main  # noqa: E402

if __name__ == "__main__":
    main()
