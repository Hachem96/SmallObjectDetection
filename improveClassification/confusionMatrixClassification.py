"""Compatibility entrypoint; implementation lives in eval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.confusionMatrixClassification import *

if __name__ == "__main__":
    main()
