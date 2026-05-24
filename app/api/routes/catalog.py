from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import OrdersDep, ProductsDep
from app.api.auth import require_api_key
from app.repositories.base import OrderRepository, ProductRepository

router = APIRouter(prefix="/v1", tags=["catalog"], dependencies=[Depends(require_api_key)])


@router.get("/products")
async def list_products(products: ProductRepository = ProductsDep):
    items = await products.list_all()
    return {"count": len(items), "products": [p.model_dump(mode="json") for p in items]}


@router.get("/orders/{order_id}")
async def get_order(order_id: str, orders: OrderRepository = OrdersDep):
    order = await orders.get(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="order not found")
    return order.model_dump(mode="json")
