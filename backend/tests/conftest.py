import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CT_DATABASE_URL", "sqlite:///" + str(Path(__file__).parent / "test.db"))
