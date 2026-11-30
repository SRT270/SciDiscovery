"""Shared LangGraph state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ResearchState(TypedDict, total=False):
    run_id: str
    topic: str
    params: dict
    papers: list[dict]
    literature_summary: str
    gaps: list[dict]
    hypotheses: list[dict]
    approved_ids: list[str]
    queue_index: int            # which approved hypothesis is being tested
    current: dict               # working memory for the hypothesis under test
    outcomes: list[dict]        # final per-hypothesis results
    report: dict
    status: str
    errors: Annotated[list[str], operator.add]
    llm_available: bool
    _halt: bool                 # set by a node to stop the run early (fatal error)
    _last: Any
