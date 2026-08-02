"""The GraphQL request context.

Holds the collaborators a resolver may reach and nothing else. Resolvers get the
application service and the event bus — not the container, not the settings, not
a database handle. A context that exposes everything is a context through which
every resolver eventually reaches for something it should not have.

It subclasses ``BaseContext`` because strawberry's FastAPI integration requires
either that or a raw dict. A dict would work and would keep strawberry out of
this file, but it would also throw away type checking on every
``info.context.…`` access in the resolvers — a bad trade for one import in the
outermost layer.
"""

from __future__ import annotations

from strawberry.fastapi import BaseContext

from ..app.bus import InProcessEventBus
from ..app.service import KnowledgeService

__all__ = ["GraphQLContext"]


class GraphQLContext(BaseContext):
    def __init__(
        self,
        service: KnowledgeService,
        events: InProcessEventBus,
        correlation_id: str = "",
    ) -> None:
        super().__init__()
        self.service = service
        self.events = events
        self.correlation_id = correlation_id
