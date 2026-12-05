import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (os.path.join(REPO, "analysis"), REPO,
             os.path.join(REPO, "3_ml_pipeline")):
    if path not in sys.path:
        sys.path.insert(0, path)
