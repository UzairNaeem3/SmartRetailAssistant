from datetime import date
from typing import Literal

from pydantic import BaseModel

OrderStatus = Literal["processing", "shipped", "delivered", "cancelled"]


class OrderItem(BaseModel):
    product_id: str
    quantity: int


class Order(BaseModel):
    order_id: str
    customer_name: str
    status: OrderStatus
    items: list[OrderItem]
    delivery_date: date | None = None


class OrderItemView(BaseModel):
    product_id: str
    name: str | None = None
    quantity: int


class OrderView(BaseModel):
    """Order joined with product names, returned by the tool."""

    order_id: str
    customer_name: str
    status: OrderStatus
    items: list[OrderItemView]
    delivery_date: date | None = None


class ReturnRecord(BaseModel):
    return_id: str
    order_id: str
    reason: str
    idempotency_key: str
    refund_eta_days: int
    created_at: str  # ISO 8601
