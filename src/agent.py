"""Pizzeria assistant supporting RAG/full-prompt modes with multilingual chat."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Tuple, Optional, Dict, List

from dataclasses import dataclass, field
from src.ordering.manager import OrderManager, OrderTicket, OrderItem


@dataclass
class DisplayOrderItem:
    item_name: str
    size: str
    quantity: int = 1
    unit_price_da: int = 0
    subtotal_da: int = 0
    modifications: list[str] = field(default_factory=list)


@dataclass
class DisplayOrderTicket:
    restaurant_name: str = ""
    items: list = field(default_factory=list)
    total_da: int = 0
    delivery_fee_da: int = 0
    discount_da: int = 0
    customer_address: str = ""
    customer_phone: str = ""
    delivery_zone: str = ""
    confirmed: bool = False

    def model_dump(self) -> dict:
        return {
            "restaurant_name": self.restaurant_name,
            "items": [
                {
                    "item_name": i.item_name,
                    "size": i.size,
                    "quantity": i.quantity,
                    "unit_price_da": i.unit_price_da,
                    "subtotal_da": i.subtotal_da,
                    "modifications": i.modifications,
                }
                for i in self.items
            ],
            "total_da": self.total_da,
            "delivery_fee_da": self.delivery_fee_da,
            "discount_da": self.discount_da,
            "customer_address": self.customer_address,
            "customer_phone": self.customer_phone,
            "delivery_zone": self.delivery_zone,
            "confirmed": self.confirmed,
        }


class PizzeriaAssistant:
    def __init__(self, mode: str = "rag"):
        if mode not in ("rag", "full_prompt"):
            raise ValueError("mode must be 'rag' or 'full_prompt'")
        self.mode = mode
        data_path = Path("data/restaurants.json")
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.restaurants = data.get("pizzerias", []) if isinstance(data, dict) else data
        self.history: list[dict[str, str]] = []
        self.order_manager = OrderManager("data/restaurants.json")
        self.current_ticket = OrderTicket(restaurant_name="", items=[])
        self._init_llm()
        self._init_retriever()

    def _init_llm(self) -> None:
        self.llm_provider = None
        self.llm_client = None
        if os.getenv("GROQ_API_KEY"):
            self.llm_provider = "groq"
            try:
                from groq import Groq

                self.llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception:
                self.llm_client = None
        elif os.getenv("HF_TOKEN"):
            self.llm_provider = "hf"
            self.hf_token = os.getenv("HF_TOKEN")
        else:
            self.llm_provider = "ollama"

    def _init_retriever(self) -> None:
        self.retriever = None
        if self.mode == "rag":
            try:
                from sentence_transformers import SentenceTransformer

                self.retriever = SentenceTransformer("BAAI/bge-m3")
            except Exception:
                self.retriever = None
        self._corpus = self._build_corpus()

    def _extract_delivery_zone_from_text(self, text: str, restaurant_name: str) -> str:
        """Extract delivery zone from text by matching against restaurant's delivery zones aliases."""
        if not text or not restaurant_name:
            return ""

        text_lower = text.lower()
        restaurant_data = self.order_manager._restaurant_data.get(restaurant_name, {})
        zones = restaurant_data.get("delivery_zones", [])

        if not zones:
            return ""

        # 1. Check exact match of canonical zone names (substring)
        for zone in zones:
            zone_lower = zone.lower()
            if zone_lower in text_lower:
                return zone

        # 2. Check aliases
        for alias, canonical in self.order_manager._delivery_zone_aliases.items():
            if alias in text_lower:
                # Verify the canonical zone is valid for this restaurant
                if canonical in zones:
                    return canonical

        return ""

    def _get_restaurant_metadata_block(self, restaurant_name: str) -> str:
        """Build full metadata block for a restaurant (Name, Opening Hours, Delivery Zones, Delivery Fee, Promotions, FAQ)."""
        if not restaurant_name:
            return ""

        restaurant_data = self.order_manager._restaurant_data.get(restaurant_name, {})
        if not restaurant_data:
            return ""

        meta_lines = []
        meta_lines.append(f"Nom: {restaurant_data.get('name', restaurant_name)}")

        if restaurant_data.get("opening_hours"):
            meta_lines.append(f"Horaires d'ouverture: {restaurant_data['opening_hours']}")
        if restaurant_data.get("delivery_zones"):
            meta_lines.append(f"Zones de livraison: {', '.join(restaurant_data['delivery_zones'])}")
        if restaurant_data.get("delivery_charge"):
            meta_lines.append(f"Frais de livraison: {restaurant_data['delivery_charge']} DA")
        if restaurant_data.get("promotions"):
            meta_lines.append(f"Promotions: {restaurant_data['promotions']}")
        if restaurant_data.get("faq"):
            faq = restaurant_data["faq"]
            if isinstance(faq, dict):
                for k, v in faq.items():
                    meta_lines.append(f"FAQ - {k}: {v}")
            else:
                for entry in faq:
                    meta_lines.append(f"FAQ: {entry}")

        # Explicitly label delivery fee to prevent LLM confusion
        if restaurant_data.get("delivery_charge"):
            meta_lines.append(f"Delivery Fee: {restaurant_data['delivery_charge']} DA (this is the delivery fee, NOT a pizza price)")

        return "INFORMATIONS RESTAURANT:\n" + "\n".join(meta_lines) + "\n"

    def _build_corpus(self) -> list[dict[str, Any]]:
        docs = []
        for r in self.restaurants:
            # Include restaurant metadata at the top for each restaurant
            meta_lines = []
            if r.get("opening_hours"):
                meta_lines.append(f"Horaires d'ouverture: {r['opening_hours']}")
            if r.get("delivery_zones"):
                meta_lines.append(f"Zones de livraison: {', '.join(r['delivery_zones'])}")
            if r.get("delivery_charge"):
                meta_lines.append(f"Frais de livraison: {r['delivery_charge']} DA")
            if r.get("promotions"):
                meta_lines.append(f"Promotions: {r['promotions']}")
            if r.get("faq"):
                faq = r["faq"]
                if isinstance(faq, dict):
                    for k, v in faq.items():
                        meta_lines.append(f"FAQ - {k}: {v}")
                else:
                    for entry in faq:
                        meta_lines.append(f"FAQ: {entry}")
            if meta_lines:
                meta_text = f"Informations sur {r.get('name')}: " + " | ".join(meta_lines)
                docs.append({"restaurant": r.get("name"), "text": meta_text, "price": None, "name": None})

            for item in r.get("menu", []):
                prices = item.get("sizes", item.get("sizes_prices", {}))
                price_text = ", ".join(f"{s}: {p} DA" for s, p in prices.items())
                text = f"{item.get('name')} chez {r.get('name')} — {item.get('ingredients', [])} — {price_text}"
                docs.append({
                    "restaurant": r.get("name"),
                    "text": text,
                    "price": prices,
                    "name": item.get("name"),
                })
            faq = r.get("faq", [])
            if isinstance(faq, dict):
                faq_strs = [f"{k}: {v}" for k, v in faq.items()]
            else:
                faq_strs = list(faq)
            for entry in faq_strs:
                docs.append({"restaurant": r.get("name"), "text": entry, "price": None, "name": None})
        return docs

    def _build_compact_context(self) -> str:
        """Build a compact context for intent extraction: only restaurant names, item names, and delivery zones."""
        lines = []
        for r in self.restaurants:
            name = r.get("name", "")
            if name:
                lines.append(f"Restaurant: {name}")
            if r.get("menu"):
                item_names = [item.get("name", "") for item in r["menu"] if item.get("name")]
                if item_names:
                    lines.append(f"  Menu items: {', '.join(item_names)}")
            if r.get("delivery_zones"):
                zones = [z for z in r["delivery_zones"] if z]
                if zones:
                    lines.append(f"  Delivery zones: {', '.join(zones)}")
        return "\n".join(lines)

    def _retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self._corpus:
            return []
        if self.retriever is not None:
            try:
                import numpy as np

                q_emb = self.retriever.encode([query], normalize_embeddings=True)
                docs_emb = self.retriever.encode([d["text"] for d in self._corpus], normalize_embeddings=True)
                sims = (docs_emb @ q_emb.T).flatten()
                idx = np.argsort(sims)[::-1][:k]
                return [self._corpus[i] for i in idx if sims[i] > 0.3]
            except Exception:
                pass
        q = query.lower()
        scored = []
        for d in self._corpus:
            s = sum(1 for w in q.split() if w in d["text"].lower())
            if s > 0:
                scored.append((s, d))
        scored.sort(reverse=True)
        return [d for _, d in scored[:k]]

    def _call_llm_json(self, prompt: str) -> str:
        """Call LLM with JSON mode (format=json, temperature=0) for intent extraction."""
        if self.llm_provider == "groq" and self.llm_client:
            try:
                resp = self.llm_client.chat.completions.create(
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                return resp.choices[0].message.content
            except Exception as e:
                return f"خطأ: خدمة Groq غير متاحة ({e})"
        if self.llm_provider == "hf":
            try:
                import requests

                r = requests.post(
                    "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2",
                    headers={"Authorization": f"Bearer {self.hf_token}"},
                    json={"inputs": prompt, "parameters": {"max_new_tokens": 256, "temperature": 0}},
                    timeout=30,
                )
                data = r.json()
                if isinstance(data, list) and data:
                    return data[0].get("generated_text", "")
                return str(data)
            except Exception as e:
                return f"خطأ: خدمة Hugging Face غير متاحة ({e})"
        try:
            import requests

            r = requests.post(
                os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat"),
                json={
                    "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0, "num_predict": 300},
                },
                timeout=60,
            )
            data = r.json()
            if isinstance(data, dict) and "message" in data:
                return data["message"].get("content", "")
            return data.get("response", "")
        except Exception as e:
            return "خطأ: نموذج Ollama غير متاح. تأكد من تشغيل ollama serve أو إضافة مفاتيح API."

    def _call_llm_text(self, prompt: str) -> str:
        """Call LLM in plain-text mode for final response generation."""
        if self.llm_provider == "groq" and self.llm_client:
            try:
                resp = self.llm_client.chat.completions.create(
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                return resp.choices[0].message.content
            except Exception as e:
                return f"خطأ: خدمة Groq غير متاحة ({e})"
        if self.llm_provider == "hf":
            try:
                import requests

                r = requests.post(
                    "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2",
                    headers={"Authorization": f"Bearer {self.hf_token}"},
                    json={"inputs": prompt, "parameters": {"max_new_tokens": 256}},
                    timeout=30,
                )
                data = r.json()
                if isinstance(data, list) and data:
                    return data[0].get("generated_text", "")
                return str(data)
            except Exception as e:
                return f"خطأ: خدمة Hugging Face غير متاحة ({e})"
        try:
            import requests

            r = requests.post(
                os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat"),
                json={
                    "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"num_predict": 300},
                },
                timeout=60,
            )
            data = r.json()
            if isinstance(data, dict) and "message" in data:
                return data["message"].get("content", "")
            return data.get("response", "")
        except Exception as e:
            return "خطأ: نموذج Ollama غير متاح. تأكد من تشغيل ollama serve أو إضافة مفاتيح API."

    def _intent_prompt(self, context: str) -> str:
        """System prompt for Step 1: Intent & entity extraction in JSON mode."""
        return (
            "You are an intent classifier for a pizzeria ordering assistant. "
            "Extract the user's intent and entities as a single JSON object. "
            "Output ONLY the JSON — no extra text, no markdown fences.\n\n"
            "JSON schema:\n"
            "{\n"
            '  "intent": "qa" | "order" | "modify" | "remove" | "confirm",\n'
            '  "restaurant": "",\n'
            '  "items": [{"name": "", "size": "small|medium|large", "quantity": 1, "modifications": []}],\n'
            '  "delivery_zone": "",\n'
            '  "address": "",\n'
            '  "phone": ""\n'
            "}\n\n"
            "Intent definitions:\n"
            "- qa: User asks about menu, prices, ingredients, FAQ, delivery zones, etc.\n"
            "- order: User wants to add new item(s) to the basket.\n"
            "- modify: User wants to change quantity, size, or modifications of existing item(s).\n"
            "- remove: User wants to remove item(s) from the basket.\n"
            "- confirm: User explicitly confirms/finalizes the order.\n\n"
            "Entity extraction rules:\n"
            "- restaurant: exact restaurant name from corpus if mentioned\n"
            "- items: list of items with canonical size (small/medium/large), quantity (integer), modifications (list of strings)\n"
            "- delivery_zone, address, phone: extract if user provides delivery info\n"
            "- Use canonical size names: small/medium/large (map kbira/L/large/grande -> large, etc.). If the user did NOT explicitly mention a size, leave size as an empty string \"\" — NEVER guess or default a size.\n"
            "- Use integer quantities (map zouj/2/deux -> 2, un/1/wahed -> 1, etc.)\n"
            "- If information is not provided, use empty string or empty list\n\n"
            "CORPUS for restaurant/item name validation:\n" + context
        )

    def _response_prompt(self, context: str, intent_data: dict, ticket: OrderTicket, lookup_results: dict, validation_errors: list = None) -> str:
        """System prompt for Step 3: Final response generation in plain text mode."""
        # Always reply in clear, natural, polite French — never Arabic script or broken Darja
        lang_instruction = "CRITICAL: Reply EXCLUSIVELY in clear, natural, polite French. NEVER use Arabic script, Arabizi, broken Darja words like 'bch', 'kifash', 'wesh', or any other language."

        # Build state summary for the LLM from the exact serialized OrderTicket JSON
        ticket_json = json.dumps({
            "restaurant_name": ticket.restaurant_name,
            "items": [
                {
                    "name": item.menu_item_name,
                    "size": item.size,
                    "quantity": item.quantity,
                    "modifications": item.modifications,
                }
                for item in ticket.items
            ],
            "delivery_zone": ticket.delivery_zone,
            "customer_address": ticket.customer_address,
            "customer_phone": ticket.customer_phone,
            "unit_price_da": ticket.unit_price_da,
            "subtotal_da": ticket.subtotal_da,
            "delivery_fee_da": ticket.delivery_fee_da,
            "discount_da": ticket.discount_da,
            "total_da": ticket.total_da,
            "confirmed": ticket.status == "confirmed",
        }, ensure_ascii=False, indent=2)

        state_lines = []
        if ticket.restaurant_name:
            state_lines.append(f"Restaurant: {ticket.restaurant_name}")
        if ticket.items:
            state_lines.append("Basket:")
            for item in ticket.items:
                mod_str = f" (mods: {', '.join(item.modifications)})" if item.modifications else ""
                state_lines.append(f"  - {item.quantity}x {item.menu_item_name} ({item.size}){mod_str}")
        if ticket.subtotal_da > 0:
            state_lines.append(f"Subtotal: {ticket.subtotal_da:.2f} DA")
            state_lines.append(f"Delivery fee: {ticket.delivery_fee_da:.2f} DA")
            state_lines.append(f"Discount: -{ticket.discount_da:.2f} DA")
            state_lines.append(f"Total: {ticket.total_da:.2f} DA")
        if ticket.delivery_zone:
            state_lines.append(f"Delivery zone: {ticket.delivery_zone}")
        if ticket.customer_address:
            state_lines.append(f"Address: {ticket.customer_address}")
        if ticket.customer_phone:
            state_lines.append(f"Phone: {ticket.customer_phone}")
        state_text = "\n".join(state_lines) if state_lines else "Empty basket."

        # Lookup results for QA
        lookup_text = ""
        if lookup_results:
            if lookup_results.get("menu_items"):
                lookup_text += "\nMenu items found:\n"
                for mi in lookup_results["menu_items"]:
                    lookup_text += f"  - {mi['name']}: {', '.join(f'{s}: {p} DA' for s, p in mi['sizes'].items())}\n"
            if lookup_results.get("faq"):
                lookup_text += "\nFAQ:\n"
                for f in lookup_results["faq"]:
                    lookup_text += f"  - {f}\n"

        confirmed = ticket.status == "confirmed"
        has_items = bool(ticket.items)
        has_totals = ticket.total_da > 0

        confirmation_instruction = ""
        if not confirmed:
            confirmation_instruction = (
                "\nCONFIRMATION RULE: "
                "If confirmed is False, NEVER say 'commande passée', 'commande confirmée', 'votre commande est passée', "
                "or any phrase implying the order is finalized. "
                "Instead, present the exact order recap matching the JSON quantities, details, and totals above, "
                "and ask the user to explicitly confirm with 'oui' or 'validez'. Only say the order is finalized "
                "when confirmed is True."
            )

        # Explicit anti-hallucination instructions
        anti_hallucination_instruction = (
            "\nCRITICAL ANTI-HALLUCINATION RULES:\n"
            "1. NEVER state that items were added to the basket if CURRENT ORDER STATE 'items' array is empty.\n"
            "2. NEVER quote an order total (total_da) if CURRENT ORDER STATE 'items' array is empty or total_da is 0.\n"
            "3. If 'items' is empty, say 'Votre panier est vide' or ask what the user would like to order.\n"
            "4. Only reference items, quantities, prices, and totals that EXACTLY match the CURRENT ORDER STATE JSON above.\n"
        )

        # CRITICAL: Forbid LLM from stating prices when items are missing sizes (pending size selection)
        pending_size_instruction = ""
        sizes_missing = any(not item.size for item in ticket.items)
        if sizes_missing:
            pending_size_instruction = (
                "\nCRITICAL PRICE FORBIDDEN RULE:\n"
                "One or more items in the order are MISSING their size (size field is empty string).\n"
                "You are STRICTLY FORBIDDEN from calculating, stating, or implying ANY item subtotal or order total.\n"
                "You MUST ONLY list the pending items by name and explicitly ask the customer to choose their sizes: "
                "'petite/S (small)', 'moyenne/M (medium)', or 'grande/L (large)' for EACH item.\n"
                "Do NOT quote prices, do NOT calculate subtotals, do NOT mention delivery fee or total.\n"
                "Simply say: 'Pour votre [item name], quelle taille souhaitez-vous ? (petite/S, moyenne/M, grande/L)'"
            )
        elif not ticket.items and not ticket.pending_items:
            pending_size_instruction = (
                "\nCRITICAL PRICE FORBIDDEN RULE:\n"
                "The current order has NO items (items array is empty and there are no pending items awaiting sizes).\n"
                "You are STRICTLY FORBIDDEN from stating any item subtotal or order total.\n"
                "List the pending items (if any) and, for items still missing a size, ask the customer to choose their sizes "
                "'petite/S (small)', 'moyenne/M (medium)', or 'grande/L (large)'."
            )

        # Missing field instruction for confirmation failures
        missing_field_instruction = ""
        missing_size_instruction = ""
        if validation_errors:
            missing_fields = [e for e in validation_errors if e.startswith("Champ manquant:") or "missing" in e.lower()]
            if missing_fields:
                missing_field_instruction = (
                    "\nMISSING FIELDS (explicitly state these to the user):\n"
                    + "\n".join(f"- {field}" for field in missing_fields)
                    + "\nDo NOT ask 'Confirmez-vous votre commande ?' — instead, tell the user exactly which field(s) are missing."
                )
            size_errors = [e for e in validation_errors if "taille" in e.lower()]
            if size_errors:
                missing_size_instruction = (
                    "\nMISSING SIZE (explicitly ask the user to choose a size):\n"
                    + "\n".join(f"- {e}" for e in size_errors)
                    + "\nThe user did NOT mention a size for these item(s) — NEVER assume small/medium/large. "
                    "Ask the user, in polite French, to specify the size (petite/S, moyenne/M, grande/L) for EACH item listed above. "
                    "Do NOT claim these items were added to the basket and do NOT quote a price/total for them."
                )

        return (
            f"You are PizzeriaAssistant, a multilingual pizzeria ordering assistant. {lang_instruction}\n\n"
            f"User intent: {intent_data.get('intent', 'qa')}\n"
            f"Extracted entities: {json.dumps({k: v for k, v in intent_data.items() if k != 'raw_message'}, ensure_ascii=False)}\n\n"
            f"CURRENT ORDER STATE (exact JSON):\n{ticket_json}\n"
            f"{state_text}\n"
            f"{lookup_text}\n"
            f"{'VALIDATION ERRORS:\n- ' + '\n- '.join(validation_errors) + '\n' if validation_errors else ''}"
            f"{anti_hallucination_instruction}"
            f"{pending_size_instruction}"
            f"{missing_field_instruction}"
            f"{missing_size_instruction}"
            f"CORPUS CONTEXT:\n{context}\n\n"
            f"Generate a helpful, concise response to the user. "
            f"For QA: quote EXACT prices and ingredients from the corpus/lookup results. "
            f"For order actions: confirm what was done with exact prices from the order state. "
            f"NEVER invent prices. If info is missing, ask politely for it."
            f"{confirmation_instruction}"
        )

    def _system_prompt(self, context: str) -> str:
        """Legacy prompt kept for backward compatibility."""
        return (
            "You are PizzeriaAssistant, a multilingual assistant (French, Algerian Darja in Arabizi and Arabic script, mixed). "
            "Answer menu/FAQ questions strictly from the provided corpus. Never invent prices. "
            "CRITICAL RULES FOR QA (action: qa):\n"
            "1. You MUST explicitly copy the exact price(s) in DA and ingredients from the retrieved menu context into the 'reply' field. "
            "2. If the restaurant or item is NOT in the context, clearly state it is not available — NEVER guess.\n"
            "3. ALWAYS write 'reply' in clear, polite French (or standard Arabic if the user writes in Arabic script). "
            "NEVER output broken Arabizi words like 'bch', 'kifash', 'wesh', etc. Even if user writes in Arabizi/Darja, reply in proper French.\n"
            "When the user wants to order or modify the basket, you MUST respond with a JSON action block. "
            "The JSON action format is:\n"
            '```json\n'
            '{\n'
            '  "actions": [\n'
            '    {\n'
            '      "action": "set_restaurant|add_item|update_item|remove_item|set_delivery_info|confirm|get_status|qa",\n'
            '      "restaurant_name": "exact restaurant name from corpus",\n'
            '      "item_name": "exact item name from menu",\n'
            '      "size": "small|medium|large",\n'
            '      "quantity": 1,\n'
            '      "modifications": [],\n'
            '      "delivery_zone": "zone name",\n'
            '      "customer_address": "full address",\n'
            '      "customer_phone": "phone number",\n'
            '      "confirmed": false\n'
            '    }\n'
            '  ],\n'
            '  "reply": "brief user-facing response in the user language"\n'
            '}\n'
            '```\n'
            "Actions list allows multiple operations in one turn (e.g., adding 2 items). "
            "Only include fields relevant to each action. For qa, no extra fields needed (reply contains the answer). "
            "For get_status, no extra fields needed. For set_restaurant, only restaurant_name. "
            "For add_item, restaurant_name, item_name, size, quantity, modifications. "
            "For update_item, item_name and any of size/quantity/modifications. "
            "For remove_item, item_name. For set_delivery_info, delivery_zone, customer_address, customer_phone. "
            "For confirm, confirmed: true. "
            "After the JSON block, the 'reply' field provides the user-facing response (raw JSON is stripped from chat).\n\n"
            "Size mapping (user input -> canonical): kbira/L/large/grande -> large, moyenne/M/medium -> medium, sghira/S/small/petite -> small. "
            "CRITICAL: If the user did NOT explicitly mention a size for an item, NEVER guess/default it — set size to an empty string \"\" and ask the user to specify the size (petite/S, moyenne/M, grande/L) for each item. "
            "Quantity mapping (user input -> integer): zouj/2/deux -> 2, un/1/wahed/wahda -> 1, etc. Use canonical values in JSON. "
            "IMPORTANT: On 'confirm', NEVER reset restaurant_name or clear the basket unless user explicitly asks to change restaurant. "
            "CORPUS:\n" + context
        )

    def _is_arabic_script(self, text: str) -> bool:
        """Detect if text contains Arabic script characters."""
        if not text:
            return False
        for ch in text:
            if '؀' <= ch <= 'ۿ' or 'ݐ' <= ch <= 'ݿ' or 'ࢠ' <= ch <= 'ࣿ' or 'ﭐ' <= ch <= '﷿' or 'ﹰ' <= ch <= '﻿':
                return True
        return False

    def _normalize_darja(self, text: str) -> str:
        """Normalize common Algerian Darja phrases to standard French/English terms for better intent extraction."""
        if not text:
            return text

        # Map Darja phrases to their normalized equivalents
        darja_map = {
            # Opening/closing hours (multilingual)
            "waqtach tsekrou": "horaires de fermeture",
            "waqtach tghalqou": "horaires de fermeture",
            "waqtach teftahou": "horaires d'ouverture",
            "horaires": "horaires d'ouverture",
            "close": "horaires de fermeture",
            "closing": "horaires de fermeture",
            "open": "horaires d'ouverture",
            "opening": "horaires d'ouverture",
            "hours": "horaires d'ouverture",
            "when do you": "horaires d'ouverture",
            "ferme": "horaires de fermeture",
            "fermez": "horaires de fermeture",
            "fermeture": "horaires de fermeture",
            "ouvre": "horaires d'ouverture",
            "تغلق": "horaires de fermeture",
            "تفتح": "horaires d'ouverture",
            "ساعات": "horaires d'ouverture",
            # Price
            "chhal": "prix",
            "bchhal": "prix",
            # Quantity 2
            "zouj": "2",
            # Without
            "bla": "sans",
        }

        text_lower = text.lower()
        normalized = text
        for darja_phrase, normalized_phrase in darja_map.items():
            # Use word boundaries to avoid partial matches inside other words
            import re
            pattern = r'\b' + re.escape(darja_phrase) + r'\b'
            normalized = re.sub(pattern, normalized_phrase, normalized, flags=re.IGNORECASE)

        return normalized

    def _parse_json_action(self, text: str) -> Optional[Dict]:
        """Parse JSON action from LLM response, handling markdown fences."""
        # Try to find JSON in markdown fences
        fence_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if fence_match:
            json_str = fence_match.group(1)
        else:
            # Try to find bare JSON object
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                return None
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return None

    def _extract_intent(self, message: str, context: str) -> dict:
        """Step 1: Call LLM in JSON mode to extract intent and entities.
        Uses a compact context (restaurant names, item names, delivery zones only)
        to avoid truncation/context overload with qwen2.5:7b (num_predict: 300)."""
        compact_context = self._build_compact_context()
        prompt = self._intent_prompt(compact_context) + "\n\nUser: " + message
        response = self._call_llm_json(prompt)
        try:
            intent_data = json.loads(response)
            intent_data["raw_message"] = message
            return intent_data
        except json.JSONDecodeError:
            # Fallback: basic keyword-based intent
            return {
                "intent": "qa",
                "restaurant": "",
                "items": [],
                "delivery_zone": "",
                "address": "",
                "phone": "",
                "raw_message": message,
            }

    def _lookup_qa(self, intent_data: dict, context: str) -> dict:
        """Step 2a: Deterministic Python lookup for QA intent."""
        results = {"menu_items": [], "faq": []}
        restaurant = intent_data.get("restaurant", "").strip().lower()
        items_query = intent_data.get("items", [])

        # Search corpus for matching menu items
        for doc in self._corpus:
            doc_rest = (doc.get("restaurant") or "").strip().lower()
            if restaurant and doc_rest != restaurant:
                continue

            if doc.get("name"):  # menu item
                item_name_lower = doc["name"].strip().lower()
                for q_item in items_query:
                    if q_item.get("name", "").strip().lower() == item_name_lower:
                        results["menu_items"].append({
                            "name": doc["name"],
                            "sizes": doc.get("price", {}),
                            "restaurant": doc["restaurant"],
                        })
            elif doc.get("text") and not doc.get("name"):  # FAQ
                results["faq"].append(doc["text"])

        # If no specific items queried but restaurant matches, return all menu items for that restaurant
        if not items_query and restaurant:
            for doc in self._corpus:
                if (doc.get("restaurant") or "").strip().lower() == restaurant and doc.get("name"):
                    results["menu_items"].append({
                        "name": doc["name"],
                        "sizes": doc.get("price", {}),
                        "restaurant": doc["restaurant"],
                    })
                elif (doc.get("restaurant") or "").strip().lower() == restaurant and not doc.get("name"):
                    results["faq"].append(doc["text"])

        return results

    def _execute_order_action(self, intent_data: dict) -> tuple[OrderTicket, list]:
        """Step 2b: Execute order/modify/remove/confirm actions via OrderManager.

        Returns: (updated_ticket, validation_errors)
        """
        intent = intent_data.get("intent", "qa")
        restaurant = intent_data.get("restaurant", "").strip()
        items = intent_data.get("items", [])
        delivery_zone = intent_data.get("delivery_zone", "").strip()
        address = intent_data.get("address", "").strip()
        phone = intent_data.get("phone", "").strip()
        validation_errors: list = []

        # Normalize restaurant name if provided
        if restaurant:
            restaurant = self.order_manager.normalize_restaurant_name(restaurant)

        # Normalize delivery zone if provided
        if delivery_zone:
            # Check if the delivery_zone is actually a street address
            if self.order_manager.is_street_address(delivery_zone):
                # Route to address instead
                address = delivery_zone
                delivery_zone = ""
            elif self.current_ticket.restaurant_name:
                delivery_zone = self.order_manager.normalize_delivery_zone(delivery_zone, self.current_ticket.restaurant_name)

        # Use current ticket's restaurant if not specified
        if not restaurant and self.current_ticket.restaurant_name:
            restaurant = self.current_ticket.restaurant_name

        if intent == "order":
            for item in items:
                name = (item.get("name") or "").strip()
                size = (item.get("size") or "").strip()
                quantity = item.get("quantity", 1)
                modifications = item.get("modifications", [])

                if not restaurant or not name:
                    continue

                try:
                    order_item = self.order_manager.add_item(restaurant, name, size, quantity, modifications)

                    # Check if item already exists
                    existing_idx = None
                    for idx, existing in enumerate(self.current_ticket.items):
                        if existing.menu_item_name == order_item.menu_item_name and existing.size == order_item.size:
                            existing_idx = idx
                            break

                    if existing_idx is not None:
                        self.current_ticket.items[existing_idx].quantity += order_item.quantity
                        # Persist modifications on existing item
                        for mod in order_item.modifications:
                            if mod not in self.current_ticket.items[existing_idx].modifications:
                                self.current_ticket.items[existing_idx].modifications.append(mod)
                    else:
                        self.current_ticket.items.append(order_item)

                    # Update canonical restaurant name
                    r_key = restaurant.strip().lower()
                    self.current_ticket.restaurant_name = self.order_manager._restaurant_name_map.get(r_key, restaurant)

                except ValueError as e:
                    error_msg = str(e)
                    # Check if it's a SIZE_MISSING error (pending item)
                    if error_msg.startswith("SIZE_MISSING:"):
                        # Parse the error to get item details
                        parts = error_msg.split(":", 3)
                        if len(parts) >= 4:
                            canonical_item = parts[1]
                            qty = int(parts[2]) if parts[2].isdigit() else 1
                            mods_str = parts[3] if len(parts) > 3 else "[]"
                            try:
                                mods = json.loads(mods_str) if mods_str else []
                            except:
                                mods = []
                            # Create pending item
                            pending_item = self.order_manager.add_pending_item(restaurant, canonical_item, qty, mods)
                            # Check if already pending
                            existing_pending = None
                            for pi in self.current_ticket.pending_items:
                                if pi.menu_item_name == pending_item.menu_item_name:
                                    existing_pending = pi
                                    break
                            if existing_pending:
                                existing_pending.quantity += pending_item.quantity
                                for mod in pending_item.modifications:
                                    if mod not in existing_pending.modifications:
                                        existing_pending.modifications.append(mod)
                            else:
                                self.current_ticket.pending_items.append(pending_item)
                            # Update canonical restaurant name
                            r_key = restaurant.strip().lower()
                            self.current_ticket.restaurant_name = self.order_manager._restaurant_name_map.get(r_key, restaurant)
                        else:
                            validation_errors.append("Taille requise pour cet article.")
                    else:
                        # Item validation failed - collect the error so the response can tell the user
                        validation_errors.append(error_msg)

                # Check if the user specified a size that resolves a pending item
                # (when user says "grande" or "L" for a previously pending item)
                if size and restaurant:
                    for pending in self.current_ticket.pending_items[:]:
                        # Check if this item matches (case-insensitive name match)
                        if pending.menu_item_name.lower() == name.lower():
                            try:
                                resolved_item = self.order_manager.resolve_pending_item(pending, size, restaurant)
                                self.current_ticket.pending_items.remove(pending)
                                # Add to items
                                existing_idx = None
                                for idx, existing in enumerate(self.current_ticket.items):
                                    if existing.menu_item_name == resolved_item.menu_item_name and existing.size == resolved_item.size:
                                        existing_idx = idx
                                        break
                                if existing_idx is not None:
                                    self.current_ticket.items[existing_idx].quantity += resolved_item.quantity
                                else:
                                    self.current_ticket.items.append(resolved_item)
                                # Update canonical restaurant name
                                r_key = restaurant.strip().lower()
                                self.current_ticket.restaurant_name = self.order_manager._restaurant_name_map.get(r_key, restaurant)
                            except ValueError as e:
                                validation_errors.append(str(e))

        elif intent == "modify":
            for item in items:
                name = item.get("name", "").strip()
                new_size = item.get("size")
                new_quantity = item.get("quantity")
                new_modifications = item.get("modifications")

                target_item = None
                for oi in self.current_ticket.items:
                    if oi.menu_item_name.lower() == name.lower():
                        target_item = oi
                        break

                if not target_item:
                    validation_errors.append(f"Article « {name} » introuvable dans le panier.")
                    continue

                if new_quantity is not None:
                    self.order_manager.update_quantity(target_item, self.order_manager.resolve_quantity(new_quantity))
                if new_modifications is not None:
                    self.order_manager.update_modifications(target_item, new_modifications)
                if new_size is not None:
                    error = self.order_manager.validate_item(self.current_ticket.restaurant_name, name, new_size)
                    if not error:
                        size_key = new_size.strip().lower()
                        canonical_size = self.order_manager._size_aliases.get(size_key, size_key)
                        target_item.size = canonical_size
                    else:
                        validation_errors.append(error)

                if target_item.quantity == 0:
                    self.current_ticket.items = [i for i in self.current_ticket.items if i != target_item]

        elif intent == "remove":
            for item in items:
                name = item.get("name", "").strip()
                initial_len = len(self.current_ticket.items)
                self.current_ticket.items = [i for i in self.current_ticket.items if i.menu_item_name.lower() != name.lower()]
                if len(self.current_ticket.items) == initial_len:
                    validation_errors.append(f"Article « {name} » introuvable dans le panier.")

        elif intent == "confirm":
            if delivery_zone:
                self.current_ticket.delivery_zone = delivery_zone
            if address:
                self.current_ticket.customer_address = address
            if phone:
                self.current_ticket.customer_phone = phone

            missing = self.order_manager.check_missing_fields(self.current_ticket)
            if not missing:
                self.order_manager.confirm_order(self.current_ticket)
            else:
                validation_errors.extend([f"Champ manquant: {m}" for m in missing])

        # Recompute pricing after any order action and validate delivery zone
        if intent in ("order", "modify", "remove", "confirm"):
            self.order_manager.compute_pricing(self.current_ticket)

            # Check for delivery zone validation errors (only if a zone was provided)
            if delivery_zone and self.current_ticket.restaurant_name:
                is_valid, _, error_msg = self.order_manager.validate_delivery_zone(
                    self.current_ticket.restaurant_name, delivery_zone
                )
                if not is_valid:
                    validation_errors.append(error_msg)

        return self.current_ticket, validation_errors

    def _generate_fallback_response(self, intent_data: dict, ticket: OrderTicket, lookup_results: dict, validation_errors: list = None) -> str:
        """Generate a Python-formatted fallback response when LLM returns empty."""
        if validation_errors is None:
            validation_errors = []
        from src.multilingual import detect_language
        intent = intent_data.get("intent", "qa")
        lang = detect_language(intent_data.get("raw_message", ""))

        if intent == "qa":
            if lang == "ar":
                lines = ["معلومات القائمة:"]
            elif lang == "dz":
                lines = ["Maloumat el-menu :"]
            else:
                lines = ["Informations du menu :"]

            if lookup_results.get("menu_items"):
                for mi in lookup_results["menu_items"]:
                    price_str = ", ".join(f"{s}: {p} DA" for s, p in mi["sizes"].items())
                    if lang == "ar":
                        lines.append(f"  - {mi['name']} ({mi['restaurant']}): {price_str}")
                    elif lang == "dz":
                        lines.append(f"  - {mi['name']} ({mi['restaurant']}): {price_str}")
                    else:
                        lines.append(f"  - {mi['name']} ({mi['restaurant']}): {price_str}")

            if lookup_results.get("faq"):
                if lang == "ar":
                    lines.append("\nالأسئلة الشائعة:")
                elif lang == "dz":
                    lines.append("\nLwasael cha3bia :")
                else:
                    lines.append("\nFAQ :")
                for f in lookup_results["faq"]:
                    lines.append(f"  - {f}")

            if not lookup_results.get("menu_items") and not lookup_results.get("faq"):
                if lang == "ar":
                    lines.append("لم يتم العثور على معلومات مطابقة.")
                elif lang == "dz":
                    lines.append("Mawjoudch maloumat.")
                else:
                    lines.append("Aucune information trouvée.")

            return "\n".join(lines)

        else:
            # Order action fallback - show ticket status
            if lang == "ar":
                lines = ["حالة الطلب:"]
            elif lang == "dz":
                lines = ["Etat d'commande :"]
            else:
                lines = ["État de la commande :"]

            if ticket.restaurant_name:
                if lang == "ar":
                    lines.append(f"المطعم: {ticket.restaurant_name}")
                elif lang == "dz":
                    lines.append(f"Restaurant: {ticket.restaurant_name}")
                else:
                    lines.append(f"Restaurant: {ticket.restaurant_name}")

            if ticket.items:
                for item in ticket.items:
                    mod_str = f" (تعديلات: {', '.join(item.modifications)})" if item.modifications else ""
                    if lang == "ar":
                        lines.append(f"  - {item.quantity}x {item.menu_item_name} ({item.size}){mod_str}")
                    elif lang == "dz":
                        lines.append(f"  - {item.quantity}x {item.menu_item_name} ({item.size}){mod_str}")
                    else:
                        lines.append(f"  - {item.quantity}x {item.menu_item_name} ({item.size}){mod_str}")

            if ticket.subtotal_da > 0:
                if lang == "ar":
                    lines.append(f"المجموع الفرعي: {ticket.subtotal_da:.2f} دج")
                    lines.append(f"رسوم التوصيل: {ticket.delivery_fee_da:.2f} دج")
                    lines.append(f"الخصم: -{ticket.discount_da:.2f} دج")
                    lines.append(f"الإجمالي: {ticket.total_da:.2f} دج")
                elif lang == "dz":
                    lines.append(f"Sous-total: {ticket.subtotal_da:.2f} DA")
                    lines.append(f"Frais livraison: {ticket.delivery_fee_da:.2f} DA")
                    lines.append(f"Remise: -{ticket.discount_da:.2f} DA")
                    lines.append(f"Total: {ticket.total_da:.2f} DA")
                else:
                    lines.append(f"Sous-total: {ticket.subtotal_da:.2f} DA")
                    lines.append(f"Frais de livraison: {ticket.delivery_fee_da:.2f} DA")
                    lines.append(f"Remise: -{ticket.discount_da:.2f} DA")
                    lines.append(f"Total: {ticket.total_da:.2f} DA")

            missing = self.order_manager.check_missing_fields(ticket)
            if missing or validation_errors:
                if lang == "ar":
                    lines.append(f"ملاحظات: {', '.join(missing + validation_errors)}")
                elif lang == "dz":
                    lines.append(f"Moulahadat: {', '.join(missing + validation_errors)}")
                else:
                    lines.append(f"Remarques: {', '.join(missing + validation_errors)}")

            return "\n".join(lines)

    def _generate_response(self, intent_data: dict, ticket: OrderTicket, lookup_results: dict, context: str, validation_errors: list = None) -> str:
        """Step 3: Generate final response via LLM with fallback."""
        if validation_errors is None:
            validation_errors = []
        prompt = self._response_prompt(context, intent_data, ticket, lookup_results, validation_errors)
        response = self._call_llm_text(prompt)

        # Fallback if LLM returns empty
        if not response or not response.strip():
            return self._generate_fallback_response(intent_data, ticket, lookup_results, validation_errors)

        return response.strip()

    def _ticket_for_display(self) -> DisplayOrderTicket:
        """Convert internal OrderTicket to display format with computed prices."""
        display = DisplayOrderTicket(
            restaurant_name=self.current_ticket.restaurant_name,
            delivery_fee_da=int(self.current_ticket.delivery_fee_da),
            discount_da=int(self.current_ticket.discount_da),
            customer_address=self.current_ticket.customer_address,
            customer_phone=self.current_ticket.customer_phone,
            delivery_zone=self.current_ticket.delivery_zone,
            confirmed=self.current_ticket.status == "confirmed",
        )
        for item in self.current_ticket.items:
            if self.current_ticket.restaurant_name and self.current_ticket.restaurant_name in self.order_manager.menus:
                menu = self.order_manager.menus[self.current_ticket.restaurant_name]
                if item.menu_item_name in menu:
                    menu_item = menu[item.menu_item_name]
                    size_price = menu_item.sizes.get(item.size, 0)
                    display.items.append(DisplayOrderItem(
                        item_name=item.menu_item_name,
                        size=item.size,
                        quantity=item.quantity,
                        unit_price_da=int(size_price),
                        subtotal_da=int(size_price * item.quantity),
                        modifications=item.modifications,
                    ))
        # Add pending items (with empty size) to display
        for item in self.current_ticket.pending_items:
            if self.current_ticket.restaurant_name and self.current_ticket.restaurant_name in self.order_manager.menus:
                menu = self.order_manager.menus[self.current_ticket.restaurant_name]
                if item.menu_item_name in menu:
                    # No size price since size is pending
                    display.items.append(DisplayOrderItem(
                        item_name=item.menu_item_name,
                        size="",  # Empty size indicates pending
                        quantity=item.quantity,
                        unit_price_da=0,
                        subtotal_da=0,
                        modifications=item.modifications,
                    ))
        display.total_da = int(self.current_ticket.total_da)
        return display

    def chat(self, message: str) -> Tuple[str, DisplayOrderTicket]:
        try:
            self.history.append({"role": "user", "content": message})

            if self.mode == "rag":
                docs = self._retrieve(message)
                context = "\n".join(d["text"] for d in docs) if docs else "No relevant info found."
            else:
                context = json.dumps(self.restaurants, ensure_ascii=False)

            # Step 1: Intent & Entity Extraction (Ollama JSON mode)
            # Normalize Darja phrases before intent extraction
            normalized_message = self._normalize_darja(message)

            # ALWAYS inject full restaurant metadata in RAG mode when restaurant is mentioned or active
            # Determine restaurant: from intent, current ticket, or message scan
            restaurant_for_metadata = ""
            # Quick scan for restaurant names in message
            message_lower = message.lower()
            for r in self.restaurants:
                r_name = r.get("name", "").lower()
                if r_name and r_name in message_lower:
                    restaurant_for_metadata = r.get("name")
                    break
            # Fallback to current ticket restaurant
            if not restaurant_for_metadata and self.current_ticket.restaurant_name:
                restaurant_for_metadata = self.current_ticket.restaurant_name
            # Fallback to intent extraction (we need a preliminary extraction)
            if not restaurant_for_metadata:
                # Use the intent extraction result if available after we call it
                pass

            # Inject metadata block at the TOP of context if restaurant found
            if restaurant_for_metadata and self.mode == "rag":
                metadata_block = self._get_restaurant_metadata_block(restaurant_for_metadata)
                if metadata_block:
                    context = metadata_block + "\n" + context

            intent_data = self._extract_intent(normalized_message, context)

            # Update restaurant_for_metadata from intent if found
            restaurant_from_intent = intent_data.get("restaurant", "").strip()
            if restaurant_from_intent and not restaurant_for_metadata:
                restaurant_for_metadata = restaurant_from_intent
                metadata_block = self._get_restaurant_metadata_block(restaurant_for_metadata)
                if metadata_block:
                    # Re-extract intent with updated context? For now just ensure metadata is in context for response
                    context = metadata_block + "\n" + context

            # Step 0: Always apply delivery details on EVERY turn, regardless of intent
            delivery_zone = intent_data.get("delivery_zone", "").strip()
            address = intent_data.get("address", "").strip()
            phone = intent_data.get("phone", "").strip()
            validation_errors: list = []
            # Regex fallback for Algerian phone numbers (0[567] + 8 digits)
            if not phone:
                phone_match = re.search(r"0[567]\d{8}", message)
                if phone_match:
                    phone = phone_match.group(0)

            # Normalize restaurant name if provided in this turn
            restaurant_from_intent = intent_data.get("restaurant", "").strip()
            if restaurant_from_intent:
                restaurant_from_intent = self.order_manager.normalize_restaurant_name(restaurant_from_intent)

            # Normalize delivery zone if provided
            # Use restaurant from intent if available, otherwise from current ticket
            restaurant_for_zone = restaurant_from_intent or self.current_ticket.restaurant_name
            if delivery_zone:
                # Check if the delivery_zone is actually a street address
                if self.order_manager.is_street_address(delivery_zone):
                    # Route to address instead
                    address = delivery_zone
                    delivery_zone = ""
                if restaurant_for_zone:
                    delivery_zone = self.order_manager.normalize_delivery_zone(delivery_zone, restaurant_for_zone)

            # Also scan customer_address and raw message for delivery zone if not already found
            if not delivery_zone and restaurant_for_zone:
                # Scan address field
                if address:
                    delivery_zone = self._extract_delivery_zone_from_text(address, restaurant_for_zone)
                # Scan raw message
                if not delivery_zone:
                    delivery_zone = self._extract_delivery_zone_from_text(message, restaurant_for_zone)

            # Validate delivery zone if provided and restaurant is set
            if delivery_zone and self.current_ticket.restaurant_name:
                is_valid, matched_zone, error_msg = self.order_manager.validate_delivery_zone(
                    self.current_ticket.restaurant_name, delivery_zone
                )
                if is_valid:
                    self.current_ticket.delivery_zone = matched_zone
                else:
                    # Don't set invalid zone, but collect error for user
                    validation_errors.append(error_msg)
            elif delivery_zone and not self.current_ticket.restaurant_name:
                # Can't validate without restaurant - store for later
                self.current_ticket.delivery_zone = delivery_zone

            if address:
                self.current_ticket.customer_address = address
            if phone:
                self.current_ticket.customer_phone = phone

            # Step 2: Deterministic Python Lookup / OrderManager Update
            lookup_results = {}
            if intent_data.get("intent") == "qa":
                lookup_results = self._lookup_qa(intent_data, context)
            else:
                # Execute order action (order, modify, remove, confirm)
                _, action_errors = self._execute_order_action(intent_data)
                validation_errors.extend(action_errors)

            # Step 3: Guaranteed Non-Empty Response
            final_reply = self._generate_response(intent_data, self.current_ticket, lookup_results, context, validation_errors)
            self.history.append({"role": "assistant", "content": final_reply})
            return final_reply, self._ticket_for_display()
        except Exception as e:
            return f"خطأ: {e}", self._ticket_for_display()

    def reset(self) -> None:
        self.history.clear()
        self.current_ticket = OrderTicket(restaurant_name="", items=[])
        self._init_retriever()