import os
import sys
from pathlib import Path

os.environ["DB_ENABLED"] = "0"  # tests never need PostgreSQL
for key in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
    os.environ.pop(key, None)  # force offline mode unless a test injects an LLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def trained():
    import disease_prediction as dp

    dp.predictor.train_models()
    return dp
