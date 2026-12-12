"""RAG Retriever for menu items, FAQs, and pizzeria details using TF-IDF embeddings."""

from src.corpus import corpus
from src.rag.embeddings import SimpleEmbedder, cosine_similarity_dicts
from typing import List, Dict, Any, Optional
import json


class MenuRetriever:
    """Retriever for pizza menu items across pizzerias."""

    def __init__(self):
        self.embedder = SimpleEmbedder()
        self.documents = []
        self.metadata = []
        self._build_index()

    def _build_index(self):
        """Build searchable index from all pizzeria menus."""
        for pizzeria in corpus.get_all_pizzerias():
            pizzeria_name = pizzeria["name"]
            for item in pizzeria.get("menu", []):
                # Create document text combining item details
                doc_text = f"{item['name']} {' '.join(item.get('ingredients', []))} {' '.join(item.get('sizes', {}).keys())}"
                self.documents.append(doc_text)
                self.metadata.append({
                    "type": "menu_item",
                    "pizzeria": pizzeria_name,
                    "item_name": item["name"],
                    "category": item.get("category", "pizza"),
                    "ingredients": item.get("ingredients", []),
                    "allergens": item.get("allergens", []),
                    "sizes": item.get("sizes", {}),
                    "vegetarian": item.get("vegetarian", False),
                    "spicy": item.get("spicy", False),
                })

        # Fit embedder on all documents
        self.vectors = self.embedder.fit_transform(self.documents)

    def search(self, query: str, pizzeria_name: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search menu items by query, optionally filtered by pizzeria."""
        query_vec = self.embedder.embed_query(query)
        if not query_vec:
            return []

        scores = []
        for i, vec in enumerate(self.vectors):
            # Filter by pizzeria if specified
            if pizzeria_name and self.metadata[i]["pizzeria"] != pizzeria_name:
                continue
            score = cosine_similarity_dicts(query_vec, vec)
            if score > 0:
                result = self.metadata[i].copy()
                result["score"] = score
                scores.append(result)

        # Sort by score descending
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]


class FAQRetriever:
    """Retriever for FAQ entries across pizzerias."""

    def __init__(self):
        self.embedder = SimpleEmbedder()
        self.documents = []
        self.metadata = []
        self._build_index()

    def _build_index(self):
        """Build searchable index from all pizzeria FAQs."""
        for pizzeria in corpus.get_all_pizzerias():
            pizzeria_name = pizzeria["name"]
            for faq in pizzeria.get("faqs", []):
                doc_text = f"{faq['question']} {faq['answer']}"
                self.documents.append(doc_text)
                self.metadata.append({
                    "type": "faq",
                    "pizzeria": pizzeria_name,
                    "question": faq["question"],
                    "answer": faq["answer"],
                })

        self.vectors = self.embedder.fit_transform(self.documents)

    def search(self, query: str, pizzeria_name: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search FAQs by query, optionally filtered by pizzeria."""
        query_vec = self.embedder.embed_query(query)
        if not query_vec:
            return []

        scores = []
        for i, vec in enumerate(self.vectors):
            if pizzeria_name and self.metadata[i]["pizzeria"] != pizzeria_name:
                continue
            score = cosine_similarity_dicts(query_vec, vec)
            if score > 0:
                result = self.metadata[i].copy()
                result["score"] = score
                scores.append(result)

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]


class PizzeriaRetriever:
    """Retriever for pizzeria details (hours, delivery zones, promotions, etc.)."""

    def __init__(self):
        self.embedder = SimpleEmbedder()
        self.documents = []
        self.metadata = []
        self._build_index()

    def _build_index(self):
        """Build searchable index from pizzeria details."""
        for pizzeria in corpus.get_all_pizzerias():
            pizzeria_name = pizzeria["name"]

            # Opening hours
            hours_text = " ".join([f"{k} {v}" for k, v in pizzeria.get("opening_hours", {}).items()])
            self.documents.append(f"{pizzeria_name} heures ouverture {hours_text}")
            self.metadata.append({
                "type": "hours",
                "pizzeria": pizzeria_name,
                "data": pizzeria.get("opening_hours", {}),
            })

            # Delivery zones
            for zone in pizzeria.get("delivery_zones", []):
                zone_text = f"{zone['zone']} {zone.get('charge', 0)}DA"
                self.documents.append(f"{pizzeria_name} livraison {zone_text}")
                self.metadata.append({
                    "type": "delivery",
                    "pizzeria": pizzeria_name,
                    "zone": zone["zone"],
                    "charge": zone.get("charge", 0),
                    "min_order": zone.get("min_order", 0),
                })

            # Promotions
            for promo in pizzeria.get("promotions", []):
                promo_text = f"{promo['name']} {promo['description']} {promo.get('code', '')}"
                self.documents.append(f"{pizzeria_name} promo {promo_text}")
                self.metadata.append({
                    "type": "promotion",
                    "pizzeria": pizzeria_name,
                    "name": promo["name"],
                    "description": promo["description"],
                    "code": promo.get("code", ""),
                })

        self.vectors = self.embedder.fit_transform(self.documents)

    def search(self, query: str, pizzeria_name: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search pizzeria details by query, optionally filtered by pizzeria."""
        query_vec = self.embedder.embed_query(query)
        if not query_vec:
            return []

        scores = []
        for i, vec in enumerate(self.vectors):
            if pizzeria_name and self.metadata[i]["pizzeria"] != pizzeria_name:
                continue
            score = cosine_similarity_dicts(query_vec, vec)
            if score > 0:
                result = self.metadata[i].copy()
                result["score"] = score
                scores.append(result)

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]


class UnifiedRetriever:
    """Unified retriever combining menu, FAQ, and pizzeria details."""

    def __init__(self):
        self.menu_retriever = MenuRetriever()
        self.faq_retriever = FAQRetriever()
        self.pizzeria_retriever = PizzeriaRetriever()

    def search(self, query: str, pizzeria_name: Optional[str] = None, top_k: int = 5) -> Dict[str, List[Dict[str, Any]]]:
        """Search across all retrievers and return categorized results."""
        return {
            "menu_items": self.menu_retriever.search(query, pizzeria_name, top_k),
            "faqs": self.faq_retriever.search(query, pizzeria_name, top_k),
            "pizzeria_details": self.pizzeria_retriever.search(query, pizzeria_name, top_k),
        }

    def get_menu_item(self, item_name: str, pizzeria_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get exact menu item details by name (exact match)."""
        for pizzeria in corpus.get_all_pizzerias():
            if pizzeria_name and pizzeria["name"] != pizzeria_name:
                continue
            for item in pizzeria.get("menu", []):
                if item["name"].lower() == item_name.lower():
                    return {
                        "pizzeria": pizzeria["name"],
                        "item_name": item["name"],
                        "category": item.get("category", "pizza"),
                        "ingredients": item.get("ingredients", []),
                        "allergens": item.get("allergens", []),
                        "sizes": item.get("sizes", {}),
                        "vegetarian": item.get("vegetarian", False),
                        "spicy": item.get("spicy", False),
                    }
        return None

    def get_pizzeria_info(self, pizzeria_name: str) -> Optional[Dict[str, Any]]:
        """Get full pizzeria information by name."""
        return corpus.get_pizzeria(pizzeria_name)


# Global instance
retriever = UnifiedRetriever()