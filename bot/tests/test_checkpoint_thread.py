"""LangGraph checkpointer carries ``messages`` across invokes (same thread_id)."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.orchestrator import checkpointing
from app.orchestrator.graph import build_chat_graph
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

_REQUIRES_GRAPH = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


@_REQUIRES_GRAPH
def test_checkpoint_thread_accumulates_messages():
    graph = build_chat_graph()
    cfg = {"configurable": {"thread_id": "thread-mt-checkpoint"}}

    graph.invoke(
        {
            "session_id": "thread-mt-checkpoint",
            "messages": [HumanMessage(content="First turn.")],
        },
        cfg,
    )
    s1 = graph.get_state(cfg)
    assert len(s1.values["messages"]) == 2
    assert isinstance(s1.values["messages"][0], HumanMessage)
    assert isinstance(s1.values["messages"][1], AIMessage)

    graph.invoke(
        {
            "session_id": "thread-mt-checkpoint",
            "messages": [HumanMessage(content="Second turn.")],
        },
        cfg,
    )
    s2 = graph.get_state(cfg)
    assert len(s2.values["messages"]) == 4


def test_memory_checkpointer_does_not_create_file_on_disk(tmp_path: Path, monkeypatch):
    work_dir = tmp_path / "mem_cwd"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    checkpointing.close_checkpointer()
    monkeypatch.setattr(settings, "checkpoint_sqlite_path", ":memory:")

    saver = checkpointing.get_checkpointer()
    assert saver is not None
    assert not list(work_dir.iterdir())
    # Verify the in-memory SQLite connection actually works with SqliteSaver.
    saver.setup()
    checkpointing.close_checkpointer()

