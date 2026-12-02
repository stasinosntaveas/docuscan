import os
import shutil

import pytest

os.environ.setdefault("DOCUSCAN_SECRET_KEY", "test-secret")

HAS_TESSERACT = shutil.which("tesseract") is not None
needs_ocr = pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")


@pytest.fixture(scope="session")
def models():
    from docuscan.ml import registry

    return registry.train(n_docs=900, seed=3)


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    from docuscan.config import Settings

    s = Settings()
    base = tmp_path_factory.mktemp("docuscan")
    s.model_dir = str(base / "models")
    s.database_url = f"sqlite:///{base / 'test.db'}"
    s.storage_dir = str(base / "storage")
    s.admin_token = "admin-secret"
    s.rate_limit_per_minute = 0
    s.detect_orientation = False
    return s


@pytest.fixture(scope="session")
def scanner(models, settings):
    from docuscan.pipeline import DocuScanner

    return DocuScanner(settings, models=models)
