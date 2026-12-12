from pydantic import BaseModel
from typing import list, dict


class MenuItem(BaseModel):
    id: str
    name: str
    category: str
    ingredients: list[str]
    allergens: list[str]
    sizes_prices: dict[str, int]


class OrderItem(BaseModel):
    item_name: str
    size: str
    quantity: int
    modifications: list[str] = []
    unit_price_da: int
    subtotal_da: int


class OrderTicket(BaseModel):
    restaurant_name: str
    items: list[OrderItem]
    delivery_zone: str | None = None
    delivery_fee_da: int = 0
    discount_da: int = 0
    total_da: int = 0
    customer_address: str = ""
    customer_phone: str = ""
    status: str = "draft"