"""Application layer: use cases, ports and orchestration.

Depends on ``domain``. Depended on by ``adapters``, ``api`` and ``worker``.
Never imports from those.
"""

from .dto import AnswerResult, IndexRequest, IndexResult, SearchHit, SearchResult
from .ports import CachePort, ChunkRepository, EventPublisher, RepositoryReader
from .service import KnowledgeService

__all__ = [
    "AnswerResult",
    "IndexRequest",
    "IndexResult",
    "SearchHit",
    "SearchResult",
    "CachePort",
    "ChunkRepository",
    "EventPublisher",
    "RepositoryReader",
    "KnowledgeService",
]
