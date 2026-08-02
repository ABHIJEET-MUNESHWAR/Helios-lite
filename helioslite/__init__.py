"""HeliosLite — an agentic codebase knowledge harness.

The package is layered strictly, and imports may only point inward:

    api / worker  ->  app  ->  domain
    adapters      ->  app  ->  domain

``domain`` is pure: no I/O, no framework, no clock it did not receive as an
argument. Everything that makes an answer trustworthy — chunking, retrieval,
fusion, citation verification, the agent loop's control flow, the evaluation
metrics — lives there and is therefore testable without a network, a database
or a language model.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
