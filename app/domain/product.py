from pydantic import BaseModel, Field


class Product(BaseModel):
    id: str
    name: str
    description: str
    price: float
    stock_count: int = Field(ge=0)


class ProductRef(BaseModel):
    """Lightweight reference safe to keep in working memory."""

    id: str
    name: str
    price: float
