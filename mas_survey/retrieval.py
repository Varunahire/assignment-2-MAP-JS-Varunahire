# mas_survey/retrieval.py
from __future__ import annotations
import json, os
from typing import Any, Dict, List, Tuple
from whoosh import index
from whoosh.fields import Schema, TEXT, ID
from whoosh.qparser import MultifieldParser
from whoosh.analysis import StemmingAnalyzer

class Retriever:
    def __init__(self, corpus_lookup: Dict[str, Dict[str, str]], cfg: Dict[str, Any]):
        self.cfg = cfg
        self.corpus_lookup = corpus_lookup
        self.index_dir = cfg["paths"]["index_dir"]
        if not os.path.exists(self.index_dir):
            os.makedirs(self.index_dir, exist_ok=True)
        self.ix = index.open_dir(self.index_dir)

    def predict_for_question(self, question: str, options: List[str], cfg: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
        """BM25-style retrieval: rank docs for each option and build a probability distribution."""
        qp = MultifieldParser(["title", "content"], schema=self.ix.schema)
        scores = {}
        supports = []
        with self.ix.searcher() as s:
            for opt in options:
                q = qp.parse(opt)
                results = s.search(q, limit=10)
                scores[opt] = sum(hit.score for hit in results)
                for hit in results:
                    if hit["id"] not in supports:
                        supports.append(hit["id"])
        # normalize
        total = sum(scores.values()) or 1.0
        dist = {k: v / total for k, v in scores.items()}
        # pad supports to 100 unique IDs
        while len(supports) < 100:
            supports.extend(list(self.corpus_lookup.keys()))
            supports = list(dict.fromkeys(supports))
        return dist, supports[:100]
