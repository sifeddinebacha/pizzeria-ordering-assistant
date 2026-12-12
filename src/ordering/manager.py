"""Order manager for restaurant ordering system."""

import json
import difflib
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MenuItem:
    """Represents a menu item from a restaurant's menu."""
    name: str
    sizes: Dict[str, float]  # size name -> price in DA
    modifications: List[str] = field(default_factory=list)


@dataclass
class OrderItem:
    """Represents an item in a customer's order."""
    menu_item_name: str
    size: str
    quantity: int = 1
    modifications: List[str] = field(default_factory=list)


@dataclass
class OrderTicket:
    """Represents a complete order ticket."""
    restaurant_name: str
    items: List[OrderItem] = field(default_factory=list)
    pending_items: List[OrderItem] = field(default_factory=list)  # Items waiting for size
    delivery_zone: str = ""
    customer_address: str = ""
    customer_phone: str = ""
    unit_price_da: float = 0.0
    subtotal_da: float = 0.0
    delivery_fee_da: float = 0.0
    discount_da: float = 0.0
    total_da: float = 0.0
    status: str = "pending"


class OrderManager:
    """Manages restaurant orders with validation and deterministic pricing.

    Loads restaurant menus from data/restaurants.json at runtime and handles:
    - Validating items and sizes against the restaurant's menu
    - Adding items, updating quantities and modifications, removing items
    - Computing pricing fields deterministically in Python
    - Checking missing required fields
    - Generating recapitulation summaries and confirming orders
    """

    def __init__(self, restaurants_path: str = "data/restaurants.json"):
        self.restaurants_path = restaurants_path
        self.menus: Dict[str, Dict[str, MenuItem]] = {}
        self._restaurant_data: Dict[str, dict] = {}
        self._load_menus()

    def _load_menus(self):
        """Load restaurant menus from JSON file at the given path."""
        try:
            with open(self.restaurants_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            pizzerias = data.get("pizzerias", []) if isinstance(data, dict) else data
            if isinstance(pizzerias, list):
                for restaurant in pizzerias:
                    name = restaurant.get("name", "")
                    if name:
                        self._restaurant_data[name] = restaurant
            if isinstance(pizzerias, dict):
                for restaurant_name, items in pizzerias.items():
                    self.menus[restaurant_name] = {}
                    for item_name, item_data in items.items():
                        self.menus[restaurant_name][item_name] = MenuItem(
                            name=item_name,
                            sizes=item_data.get("sizes", item_data.get("sizes_prices", {})),
                            modifications=item_data.get("modifications", []),
                        )
            else:
                for restaurant in pizzerias:
                    restaurant_name = restaurant.get("name", "")
                    if not restaurant_name:
                        continue
                    self.menus[restaurant_name] = {}
                    for item_data in restaurant.get("menu", []):
                        item_name = item_data.get("name", "")
                        if not item_name:
                            continue
                        self.menus[restaurant_name][item_name] = MenuItem(
                            name=item_name,
                            sizes=item_data.get("sizes", item_data.get("sizes_prices", {})),
                            modifications=item_data.get("modifications", []),
                        )
        except FileNotFoundError:
            # If the file doesn't exist yet, start with empty menus
            self.menus = {}

        # Build case-insensitive lookup maps and size aliases
        self._restaurant_name_map: Dict[str, str] = {}
        self._item_name_map: Dict[str, Dict[str, str]] = {}
        self._size_aliases = {
            "l": "large", "large": "large", "grande": "large", "kbira": "large",
            "m": "medium", "medium": "medium", "moyenne": "medium",
            "s": "small", "small": "small", "petite": "small", "sghira": "small",
        }
        self._quantity_aliases = {
            "un": 1, "une": 1, "1": 1, "wahed": 1, "wahda": 1,
            "deux": 2, "2": 2, "zouj": 2, "zuj": 2,
            "trois": 3, "3": 3, "tlata": 3,
            "quatre": 4, "4": 4, "rb3a": 4, "rebaa": 4,
            "cinq": 5, "5": 5, "khamsa": 5,
        }

        # Delivery zone aliases (normalized to canonical zone names from restaurant data)
        self._delivery_zone_aliases: Dict[str, str] = {
            # For Pizza Batna Centre: "Batna Centre", "Bouakal"
            "batna": "Batna Centre",
            "batna center": "Batna Centre",
            "batna centre": "Batna Centre",
            "batna city center": "Batna City Center",  # For Pizza Fesdis
            "bqtnq": "Batna Centre",  # Keyboard typo
            "bqtnq city center": "Batna City Center",
            "بqtnq": "Batna Centre",
            "بqtnq city center": "Batna City Center",
            "باتنة": "Batna Centre",
            "باتنة سيتي سنتر": "Batna City Center",
            "باتنة سيتي سونتر": "Batna City Center",
            "سيتي سونتر": "Batna City Center",
            "سيتس سونتر": "Batna City Center",
            # For Pizza Fesdis: "Fesdis", "Batna City Center"
            "fesdis": "Fesdis",
            "فيسديس": "Fesdis",
            # For Pizza Nord: "North Batna", "Kechida"
            "north batna": "North Batna",
            "شمال باتنة": "North Batna",
            "kechida": "Kechida",
            "قشيدة": "Kechida",
            "kchida": "Kechida",
            # For Pizza Batna Centre: "Bouakal"
            "bouakal": "Bouakal",
            "بواكال": "Bouakal",
        }

        # Item name aliases (multilingual + fuzzy)
        self._item_name_aliases: Dict[str, str] = {
            # Thon / تونة / thon -> Thon
            "thon": "Thon",
            "تونة": "Thon",
            "tuna": "Thon",
            # Add more as needed
        }

        # Build lookup maps after menus are loaded
        for restaurant_name in self.menus:
            self._restaurant_name_map[restaurant_name.lower()] = restaurant_name
            self._item_name_map[restaurant_name] = {}
            for item_name in self.menus[restaurant_name]:
                self._item_name_map[restaurant_name][item_name.lower()] = item_name

        # Build lists for fuzzy matching
        self._all_zones: List[str] = []
        for rdata in self._restaurant_data.values():
            self._all_zones.extend(rdata.get("delivery_zones", []))
        self._all_zones = list(set(self._all_zones))  # deduplicate
        self._all_item_names: Dict[str, List[str]] = {}
        for restaurant_name, menu in self.menus.items():
            self._all_item_names[restaurant_name] = list(menu.keys())

    def _fuzzy_match(self, query: str, candidates: List[str], cutoff: float = 0.75) -> Optional[str]:
        """Find the closest match using difflib.get_close_matches."""
        if not query or not candidates:
            return None
        matches = difflib.get_close_matches(query.lower(), [c.lower() for c in candidates], n=1, cutoff=cutoff)
        if matches:
            # Return the original case version
            matched_lower = matches[0]
            for c in candidates:
                if c.lower() == matched_lower:
                    return c
        return None

    def normalize_item_name(self, item_name: str, restaurant_name: str = "") -> str:
        """Normalize item name using aliases and fuzzy matching."""
        if not item_name or not item_name.strip():
            return item_name

        item_lower = item_name.strip().lower()

        # Check explicit aliases first
        if item_lower in self._item_name_aliases:
            return self._item_name_aliases[item_lower]

        # If restaurant specified, use its menu for fuzzy matching
        if restaurant_name and restaurant_name in self._all_item_names:
            candidates = self._all_item_names[restaurant_name]
            fuzzy = self._fuzzy_match(item_name, candidates)
            if fuzzy:
                return fuzzy

        # Fallback: check all item names across all restaurants
        all_items = []
        for items in self._all_item_names.values():
            all_items.extend(items)
        fuzzy = self._fuzzy_match(item_name, all_items)
        if fuzzy:
            return fuzzy

        return item_name

    def normalize_delivery_zone(self, zone: str, restaurant_name: str = "") -> str:
        """Normalize delivery zone alias to canonical zone name.

        Args:
            zone: Raw user input for delivery zone
            restaurant_name: Optional restaurant name to validate against its delivery zones

        Returns:
            Canonical zone name if recognized, otherwise original zone
        """
        if not zone or not zone.strip():
            return zone

        zone_lower = zone.strip().lower()

        # First check explicit aliases
        if zone_lower in self._delivery_zone_aliases:
            canonical = self._delivery_zone_aliases[zone_lower]
            # If restaurant specified, validate this zone is valid for that restaurant
            if restaurant_name and restaurant_name in self._restaurant_data:
                zones = self._restaurant_data[restaurant_name].get("delivery_zones", [])
                if canonical in zones:
                    return canonical
            # No restaurant or zone is valid for restaurant
            return canonical

        # Check if the zone matches a canonical zone directly (case-insensitive)
        if restaurant_name and restaurant_name in self._restaurant_data:
            zones = self._restaurant_data[restaurant_name].get("delivery_zones", [])
            for z in zones:
                if zone_lower == z.lower():
                    return z

        # Fuzzy match against all zones
        fuzzy = self._fuzzy_match(zone, self._all_zones)
        if fuzzy:
            # If restaurant specified, verify it's valid for that restaurant
            if restaurant_name and restaurant_name in self._restaurant_data:
                zones = self._restaurant_data[restaurant_name].get("delivery_zones", [])
                if fuzzy in zones:
                    return fuzzy
            # No restaurant or zone is valid for restaurant
            return fuzzy

        # Return original if no match
        return zone

    def normalize_restaurant_name(self, restaurant: str) -> str:
        """Normalize restaurant name to canonical name from loaded restaurants."""
        if not restaurant or not restaurant.strip():
            return restaurant

        restaurant_lower = restaurant.strip().lower()

        # Check exact match (case-insensitive) against loaded restaurants
        if restaurant_lower in self._restaurant_name_map:
            return self._restaurant_name_map[restaurant_lower]

        # Check partial match against restaurant names
        for canonical_name in self._restaurant_name_map.values():
            if restaurant_lower in canonical_name.lower() or canonical_name.lower() in restaurant_lower:
                return canonical_name

        return restaurant

    def is_street_address(self, text: str) -> bool:
        """Check if text appears to be a street address (rue ..., حي ..., etc.)"""
        if not text:
            return False
        text_lower = text.strip().lower()
        street_indicators = ["rue ", "avenue ", "av ", "blvd ", "boulevard ", "حي ", "quartier ", "cité ", "cite "]
        return any(text_lower.startswith(indicator) for indicator in street_indicators)

    def resolve_quantity(self, quantity: str | int) -> int:
        """Resolve quantity from string alias (Darja/French/English) to integer."""
        if isinstance(quantity, int):
            return max(1, quantity)
        key = str(quantity).strip().lower()
        return self._quantity_aliases.get(key, 1)

    def validate_item(self, restaurant_name: str, item_name: str, size: str) -> Optional[str]:
        """Validate that an item and size exist for the given restaurant.

        Returns a French/Darja-friendly error message if validation fails, or None if valid.
        Case-insensitive and accepts common size aliases.
        """
        if not restaurant_name or restaurant_name.strip() == "":
            return "Nom du restaurant manquant."

        # Case-insensitive restaurant lookup
        r_key = restaurant_name.strip().lower()
        if r_key not in self._restaurant_name_map:
            return f"Restaurant « {restaurant_name} » introuvable dans nos registres."

        canonical_restaurant = self._restaurant_name_map[r_key]

        menu = self.menus[canonical_restaurant]
        # Normalize item name using aliases and fuzzy matching
        canonical_item = self.normalize_item_name(item_name, canonical_restaurant)
        item_key = canonical_item.strip().lower()
        if item_key not in self._item_name_map[canonical_restaurant]:
            return f"L'article « {item_name} » n'est pas disponible chez « {canonical_restaurant} »."

        item = menu[canonical_item]
        # Size alias lookup
        if not size or not size.strip():
            available = ", ".join(item.sizes.keys())
            return f"Veuillez préciser la taille pour « {canonical_item} ». Tailles disponibles : {available}."
        size_key = size.strip().lower()
        canonical_size = self._size_aliases.get(size_key, size_key)
        if canonical_size not in item.sizes:
            available = ", ".join(item.sizes.keys())
            return f"Taille « {size} » introuvable pour « {canonical_item} ». Disponibles : {available}."

        return None

    def add_item(
        self,
        restaurant_name: str,
        item_name: str,
        size: str,
        quantity: int = 1,
        modifications: List[str] | None = None,
    ) -> OrderItem:
        """Add an item to the order basket after validation.

        Returns a new OrderItem instance with canonical names.
        Raises ValueError if size is empty (item becomes pending) or validation fails.
        """
        if modifications is None:
            modifications = []

        # If size is empty, raise a specific error to indicate pending status
        if not size or not size.strip():
            # Validate restaurant and item exist, but don't validate size
            r_key = restaurant_name.strip().lower()
            if r_key not in self._restaurant_name_map:
                raise ValueError(f"Restaurant « {restaurant_name} » introuvable dans nos registres.")
            canonical_restaurant = self._restaurant_name_map[r_key]
            canonical_item = self.normalize_item_name(item_name, canonical_restaurant)
            item_key = canonical_item.strip().lower()
            if item_key not in self._item_name_map[canonical_restaurant]:
                raise ValueError(f"L'article « {item_name} » n'est pas disponible chez « {canonical_restaurant} ».")
            raise ValueError(f"SIZE_MISSING:{canonical_item}:{quantity}:{modifications}")

        error = self.validate_item(restaurant_name, item_name, size)
        if error:
            raise ValueError(error)

        # Get canonical names (validate_item already did the normalization)
        r_key = restaurant_name.strip().lower()
        canonical_restaurant = self._restaurant_name_map[r_key]
        canonical_item = self.normalize_item_name(item_name, canonical_restaurant)
        size_key = size.strip().lower()
        canonical_size = self._size_aliases.get(size_key, size_key)

        return OrderItem(
            menu_item_name=canonical_item,
            size=canonical_size,
            quantity=quantity,
            modifications=modifications,
        )

    def add_pending_item(
        self,
        restaurant_name: str,
        item_name: str,
        quantity: int = 1,
        modifications: List[str] | None = None,
    ) -> OrderItem:
        """Create a pending order item (no size specified yet).

        Returns an OrderItem with empty size to be stored in ticket.pending_items.
        """
        if modifications is None:
            modifications = []

        # Validate restaurant and item exist
        r_key = restaurant_name.strip().lower()
        if r_key not in self._restaurant_name_map:
            raise ValueError(f"Restaurant « {restaurant_name} » introuvable dans nos registres.")
        canonical_restaurant = self._restaurant_name_map[r_key]
        canonical_item = self.normalize_item_name(item_name, canonical_restaurant)
        item_key = canonical_item.strip().lower()
        if item_key not in self._item_name_map[canonical_restaurant]:
            raise ValueError(f"L'article « {item_name} » n'est pas disponible chez « {canonical_restaurant} ».")

        return OrderItem(
            menu_item_name=canonical_item,
            size="",  # Empty size indicates pending
            quantity=quantity,
            modifications=modifications,
        )

    def resolve_pending_item(self, pending_item: OrderItem, size: str, restaurant_name: str) -> OrderItem:
        """Resolve a pending item by providing its size."""
        if not size or not size.strip():
            raise ValueError("Taille requise pour résoudre l'article en attente.")

        # Validate the size for this item
        if not pending_item.menu_item_name:
            raise ValueError("Article invalide.")
        if restaurant_name and restaurant_name in self.menus:
            menu = self.menus[restaurant_name]
            # Use the pending item's menu_item_name directly (already canonical from add_pending_item)
            if pending_item.menu_item_name in menu:
                item = menu[pending_item.menu_item_name]
                size_key = size.strip().lower()
                canonical_size = self._size_aliases.get(size_key, size_key)
                if canonical_size not in item.sizes:
                    available = ", ".join(item.sizes.keys())
                    raise ValueError(f"Taille « {size} » introuvable pour « {pending_item.menu_item_name} ». Disponibles : {available}.")

        # Return resolved item with size
        return OrderItem(
            menu_item_name=pending_item.menu_item_name,
            size=canonical_size,
            quantity=pending_item.quantity,
            modifications=pending_item.modifications,
        )

    def update_quantity(self, order_item: OrderItem, new_quantity: int) -> OrderItem:
        """Update the quantity of an order item (e.g., 'actually make it two')."""
        order_item.quantity = max(0, new_quantity)
        return order_item

    def update_modifications(self, order_item: OrderItem, new_modifications: List[str]) -> OrderItem:
        """Update the modifications of an order item (e.g., 'no onions')."""
        order_item.modifications = new_modifications
        return order_item

    def remove_item(self, order_item: OrderItem) -> None:
        """Mark an item for removal from the basket."""
        pass  # The caller should filter OrderItem objects with quantity == 0

    def validate_delivery_zone(self, restaurant_name: str, delivery_zone: str) -> tuple[bool, str, Optional[str]]:
        """Validate a delivery zone against the restaurant's delivery zones.

        Returns: (is_valid, matched_zone, error_message)
        - is_valid: True if zone matches (case-insensitive, partial match allowed)
        - matched_zone: the canonical zone name from the restaurant's list, or empty string
        - error_message: explanation if invalid, None if valid
        """
        if not restaurant_name or restaurant_name not in self._restaurant_data:
            return False, "", "Restaurant non trouvé."

        if not delivery_zone or delivery_zone.strip() == "":
            return True, "", None  # No zone provided - valid for pickup

        # First normalize the zone using aliases
        normalized_zone = self.normalize_delivery_zone(delivery_zone, restaurant_name)

        zones = self._restaurant_data[restaurant_name].get("delivery_zones", [])
        if not zones:
            return False, "", f"Ce restaurant ne propose pas de livraison."

        zone_lower = normalized_zone.strip().lower()

        # 1. Check exact match (case-insensitive) against canonical zone names
        for zone in zones:
            if zone_lower == zone.lower():
                return True, zone, None

        # 2. Check substring match: does any canonical zone appear as substring in the user input?
        # e.g., "Batna City Center, Bouzourane" contains "Batna City Center"
        for zone in zones:
            zone_lower_canonical = zone.lower()
            if zone_lower_canonical in zone_lower:
                return True, zone, None

        # 3. Check substring match: does the normalized zone appear as substring in any canonical zone?
        # e.g., user says "Batna" which is contained in "Batna City Center"
        for zone in zones:
            zone_lower_canonical = zone.lower()
            if zone_lower in zone_lower_canonical:
                return True, zone, None

        # No match found - build helpful error message
        zone_list = ", ".join(zones)
        return False, "", (
            f"Zone de livraison « {delivery_zone} » non desservie par « {restaurant_name} ». "
            f"Zones disponibles : {zone_list}. "
            f"Choisissez une zone valide ou optez pour le retrait sur place (à emporter)."
        )

    def compute_pricing(self, ticket: OrderTicket) -> OrderTicket:
        """Compute all pricing fields deterministically in Python (never by the LLM).

        Computes: unit_price_da, subtotal_da, delivery_fee_da, discount_da, total_da
        """
        subtotal = 0.0
        total_quantity = 0

        for item in ticket.items:
            if not ticket.restaurant_name or ticket.restaurant_name not in self.menus:
                continue
            menu = self.menus[ticket.restaurant_name]
            if item.menu_item_name not in menu:
                continue

            menu_item = menu[item.menu_item_name]
            size_price = menu_item.sizes.get(item.size, 0.0)
            subtotal += size_price * item.quantity
            total_quantity += item.quantity

        # Unit price: average price per item
        unit_price = round(subtotal / max(1, total_quantity), 2) if total_quantity > 0 else 0.0

        # Deterministic delivery fee: use the restaurant's configured delivery charge
        # (from data/restaurants.json). Orders without a restaurant default to no delivery.
        delivery_fee = 0.0
        if ticket.restaurant_name and ticket.restaurant_name in self._restaurant_data:
            if ticket.delivery_zone:
                is_valid, matched_zone, _ = self.validate_delivery_zone(ticket.restaurant_name, ticket.delivery_zone)
                if is_valid:
                    # Use the canonical zone name
                    ticket.delivery_zone = matched_zone
                    if subtotal > 0:
                        delivery_fee = float(self._restaurant_data[ticket.restaurant_name].get("delivery_charge", 0))
                else:
                    # Invalid zone - clear it and don't charge delivery fee
                    ticket.delivery_zone = ""
            # If no delivery_zone provided, it's pickup - no delivery fee

        # Deterministic discount: none (real DA prices mean a 10% rule over 30 DA is wrong)
        discount = 0.0

        ticket.unit_price_da = unit_price
        ticket.subtotal_da = round(subtotal, 2)
        ticket.delivery_fee_da = delivery_fee
        ticket.discount_da = discount
        ticket.total_da = round(subtotal + delivery_fee - discount, 2)

        return ticket

    def check_missing_fields(self, ticket: OrderTicket) -> List[str]:
        """Check for missing required fields and return a list of missing field names.

        Required fields: restaurant_name, items, delivery_zone or pickup,
        customer_address, customer_phone.
        """
        missing: List[str] = []

        if not ticket.restaurant_name or ticket.restaurant_name.strip() == "":
            missing.append("restaurant_name")

        if not ticket.items:
            missing.append("items")

        # delivery_zone or pickup — if delivery_zone is empty and no pickup indicator, flag it
        has_delivery_zone = bool(ticket.delivery_zone and ticket.delivery_zone.strip() != "")
        has_pickup_indicator = (
            hasattr(ticket, "is_pickup") and ticket.is_pickup
        )
        if not has_delivery_zone and not has_pickup_indicator:
            missing.append("delivery_zone or pickup")

        if not ticket.customer_address:
            missing.append("customer_address")

        if not ticket.customer_phone:
            missing.append("customer_phone")

        return missing

    def generate_recapitulation(self, ticket: OrderTicket) -> str:
        """Generate a clear recapitulation summary text for the order."""
        lines: List[str] = [
            f"Résumé de la commande – {ticket.restaurant_name}",
            "=" * 40,
        ]

        for item in ticket.items:
            mod_str = (
                f" – Modifications: {', '.join(item.modifications)}"
                if item.modifications
                else ""
            )
            lines.append(
                f"- {item.menu_item_name} ({item.size}), qty: {item.quantity}{mod_str}"
            )

        lines.extend(
            [
                "",
                f"Sous-total : {ticket.subtotal_da:.2f} DA",
                f"Frais de livraison : {ticket.delivery_fee_da:.2f} DA",
                f"Remise : -{ticket.discount_da:.2f} DA",
                f"Total : {ticket.total_da:.2f} DA",
                "",
                f"Adresse : {ticket.customer_address}",
                f"Téléphone : {ticket.customer_phone}",
            ]
        )

        return "\n".join(lines)

    def confirm_order(self, ticket: OrderTicket) -> OrderTicket:
        """Confirm the order (status = 'confirmed') once the user explicitly confirms."""
        ticket.status = "confirmed"
        return ticket
