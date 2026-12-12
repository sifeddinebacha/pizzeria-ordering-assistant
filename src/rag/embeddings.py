import math
import re
from typing import List, Dict, Any

class SimpleEmbedder:
    """Lightweight TF-IDF / keyword-based vector representation for text matching without heavy ML dependencies."""

    def __init__(self):
        self.vocab = {}

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r'\w+', text)
        return [w for w in words if len(w) > 1]

    def fit_transform(self, documents: List[str]) -> List[Dict[str, float]]:
        # Compute term frequency vectors normalized by length
        vectors = []
        for doc in documents:
            tokens = self._tokenize(doc)
            if not tokens:
                vectors.append({})
                continue
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            # Normalize
            length = math.sqrt(sum(v ** 2 for v in tf.values()))
            vec = {k: v / length for k, v in tf.items()} if length > 0 else {}
            vectors.append(vec)
        return vectors

    def embed_query(self, query: str) -> Dict[str, float]:
        tokens = self._tokenize(query)
        if not tokens:
            return {}
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        length = math.sqrt(sum(v ** 2 for v in tf.values()))
        return {k: v / length for k, v in tf.items()} if length > 0 else {}

def cosine_similarity_dicts(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    """Compute cosine similarity between two sparse dictionary vectors."""
    intersection = set(vec1.keys()) & set(vec2.keys())
    dot_product = sum(vec1[k] * vec2[k] for k in intersection)
    return dot_product
