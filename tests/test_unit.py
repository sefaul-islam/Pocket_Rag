import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.bm25 import BM25Index, tokenize
from src.calculator import safe_calculate
from src.formatters import format_source_label
from src.memory import recent_history


# --- Safe Calculator Tests ---

def test_safe_calculate_valid_expressions():
    assert safe_calculate("(125 * 32) + 50") == 4050
    assert safe_calculate("-5 + 3.5") == -1.5
    assert safe_calculate("10 / 4") == 2.5


def test_safe_calculate_blocks_unsafe_or_invalid_inputs():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hacked')")
    with pytest.raises(ValueError):
        safe_calculate("10 / 0")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 500")
    with pytest.raises(ValueError):
        safe_calculate("True + 1")


# --- BM25 & Tokenizer Tests ---

def test_tokenize_removes_stopwords():
    assert tokenize("What is the capital of France?") == ["capital", "france"]


def test_bm25_matches_exact_terms_and_abstains_on_unrelated():
    docs = [
        Document(page_content="A Pod is the smallest unit in Kubernetes.", metadata={"source": "k8s.txt", "chunk_index": 0}),
        Document(page_content="Docker Compose runs multi-container apps with docker compose up.", metadata={"source": "docker.md", "chunk_index": 0}),
    ]
    index = BM25Index(docs)

    hits = index.search("docker compose up", k=2)
    assert len(hits) == 1
    assert hits[0][0].metadata["source"] == "docker.md"

    # Out-of-scope query must return zero matches
    assert index.search("What is the capital of France?", k=2) == []


# --- Memory & Formatting Tests ---

def test_recent_history_strips_tool_messages():
    messages = [
        HumanMessage(content="Calculate 2+2"),
        AIMessage(content="", tool_calls=[{"name": "calculate", "args": {"expression": "2+2"}, "id": "1", "type": "tool_call"}]),
        ToolMessage(content="4", tool_call_id="1"),
        AIMessage(content="The answer is 4."),
    ]
    cleaned = recent_history(messages)
    assert len(cleaned) == 2
    assert isinstance(cleaned[0], HumanMessage)
    assert isinstance(cleaned[1], AIMessage)


def test_format_source_label_handles_pages_and_chunks():
    pdf_doc = Document(page_content="x", metadata={"source": "guide.pdf", "page": 3, "chunk_index": 7})
    txt_doc = Document(page_content="x", metadata={"source": "notes.md", "chunk_index": 2})

    assert format_source_label(pdf_doc) == "guide.pdf (page 3)"
    assert format_source_label(txt_doc) == "notes.md (chunk 2)"