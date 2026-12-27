from pydantic import BaseModel, Field


class PairPredictRequest(BaseModel):
    dataset: str = Field(..., description="Tên bộ dữ liệu: 'cora' hoặc 'facebook'")
    u: int = Field(..., ge=0, description="ID nút nguồn u")
    v: int = Field(..., ge=0, description="ID nút đích v")

