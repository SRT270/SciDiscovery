"""Service container: wires settings, storage, vector store, LLM and sandbox.

Agents receive a ``Services`` object instead of constructing dependencies, so
tests can inject scripted LLMs, fake embedders and fake sandboxes.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import Settings, get_settings
from .literature import ArxivClient, PubMedClient
from .llm import GeminiClient, LLMClient
from .rag import VectorStore
from .sandbox import DockerSandbox
from .storage import ResearchDB


@dataclass
class Services:
    settings: Settings
    db: ResearchDB
    store: VectorStore
    sandbox: DockerSandbox
    arxiv: ArxivClient
    pubmed: PubMedClient
    llm_factory: Callable[[], LLMClient]
    _llms: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def llm(self, run_id: str) -> LLMClient:
        """Per-run LLM client whose usage is recorded against the run."""
        with self._lock:
            if run_id not in self._llms:
                client = self.llm_factory()
                client.set_usage_callback(lambda rec, rid=run_id: self.db.log_usage(rid, rec))
                self._llms[run_id] = client
            return self._llms[run_id]


_SERVICES: Optional[Services] = None
_SLOCK = threading.Lock()


def build_services(settings: Settings | None = None, **overrides) -> Services:
    s = settings or get_settings()
    db = overrides.pop("db", None) or ResearchDB(s.db_path)
    store = overrides.pop("store", None) or VectorStore(s.chroma_dir)
    return Services(
        settings=s,
        db=db,
        store=store,
        sandbox=overrides.pop("sandbox", None) or DockerSandbox.from_settings(s),
        arxiv=overrides.pop("arxiv", None) or ArxivClient(),
        pubmed=overrides.pop("pubmed", None) or PubMedClient(s.ncbi_api_key, s.ncbi_email),
        llm_factory=overrides.pop("llm_factory", None) or (lambda: GeminiClient.from_settings(s)),
    )


def get_services() -> Services:
    global _SERVICES
    with _SLOCK:
        if _SERVICES is None:
            _SERVICES = build_services()
        return _SERVICES


def set_services(svc: Services | None) -> None:
    global _SERVICES
    with _SLOCK:
        _SERVICES = svc
