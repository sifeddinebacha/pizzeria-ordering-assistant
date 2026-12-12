import json
from src.config import RESTAURANTS_FILE

class PizzaCorpus:
    def __init__(self):
        self.pizzerias = self._load_corpus()
        self.index = {p["name"]: p for p in self.pizzerias}

    def _load_corpus(self):
        with open(RESTAURANTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("pizzerias", [])

    def get_all_pizzerias(self):
        return self.pizzerias

    def get_pizzeria(self, name):
        return self.index.get(name)

# Singleton instance
corpus = PizzaCorpus()
