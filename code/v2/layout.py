"""Portable paths shared by the scripts. Importing the model code never creates files."""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MQJ_ROOT", CODE / "work")).expanduser().resolve()
PROTOCOL = CODE / "protocol"
