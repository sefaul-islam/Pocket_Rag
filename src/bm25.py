import math
import re
from collections import Counter
from langchain_core.documents import Document

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "them", "they", "this", "to", "was", "we", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with common stopwords removed."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    """Lightweight Lucene-style BM25 keyword scorer over LangChain Documents."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.doc_freqs: list[Counter] = []
        self.doc_lengths: list[int] = []
        self.term_doc_counts: Counter = Counter()

        for doc in documents:
            tokens = tokenize(doc.page_content)
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lengths.append(len(tokens))
            for term in counts:
                self.term_doc_counts[term] += 1

        self.n_docs = len(documents)
        self.avg_dl = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 1.0

    def _idf(self, term: str) -> float:
        df = self.term_doc_counts.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Return top-k (Document, bm25_score) pairs with score > 0."""
        query_tokens = tokenize(query)
        if not query_tokens or self.n_docs == 0:
            return []

        scored: list[tuple[Document, float]] = []
        for idx, doc in enumerate(self.documents):
            freqs = self.doc_freqs[idx]
            dl = self.doc_lengths[idx]
            score = 0.0

            for term in query_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (tf * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]