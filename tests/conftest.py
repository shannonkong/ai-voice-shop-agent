import sys
from pathlib import Path

# Let tests import each other's helpers (e.g. test_mcp_server uses test_search._p).
sys.path.insert(0, str(Path(__file__).parent))
