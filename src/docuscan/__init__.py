"""DocuScan: AI document scanner for invoices, receipts and other business documents."""

__version__ = "0.1.0"

__all__ = ["DocuScanner", "scan", "__version__"]


def __getattr__(name: str):  # lazy import keeps `import docuscan` cheap
    if name in ("DocuScanner", "scan"):
        from docuscan import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
