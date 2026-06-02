from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .constants import ARTIFACT_DIR, STATIC_DIR
from .modeling import load_model, predict_probability


def _risk_band(probability: float) -> str:
    if probability >= 0.65:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def _action(probability: float) -> str:
    if probability >= 0.65:
        return "Escalate to Customer Success"
    if probability >= 0.35:
        return "Review account health"
    return "Monitor"


class PredictionRequest(BaseModel):
    country: str = Field(default="United States")
    region: str = Field(default="West")
    industry: str = Field(default="Software")
    company_size_band: str = Field(default="Mid-Market")
    customer_segment: str = Field(default="Mid-Market")
    contract_type: str = Field(default="Annual")
    plan_tier: str = Field(default="Growth")
    pricing_model: str = Field(default="Per Seat")
    support_tier: str = Field(default="Priority")
    acquisition_channel: str = Field(default="Inbound")
    seat_utilization_pct: float = Field(default=76.0)
    feature_adoption_pct: float = Field(default=62.0)
    weekly_logins: float = Field(default=24.0)
    api_calls_30d: float = Field(default=900.0)
    support_tickets_90d: float = Field(default=2.0)
    escalations_90d: float = Field(default=0.0)
    invoice_delay_days: float = Field(default=1.0)
    payment_failures_12m: float = Field(default=0.0)
    csat_score: float = Field(default=4.1)
    nps_score: float = Field(default=20.0)
    usage_drop_pct: float = Field(default=8.0)
    product_health_score: float = Field(default=76.0)
    renewal_months_left: float = Field(default=5.0)
    discount_pct: float = Field(default=10.0)
    mrr_usd: float = Field(default=2500.0)
    annual_contract_value_usd: float = Field(default=30000.0)
    integrations_active: float = Field(default=2.0)
    unresolved_tickets: float = Field(default=0.0)


def heuristic_probability(payload: PredictionRequest) -> float:
    """Fallback score used when the trained artifact is not available."""

    probability = 0.14
    probability += max(0.0, (80 - payload.product_health_score) / 250)
    probability += max(0.0, (100 - payload.feature_adoption_pct) / 260)
    probability += max(0.0, payload.support_tickets_90d / 40)
    probability += max(0.0, payload.escalations_90d / 18)
    probability += max(0.0, payload.invoice_delay_days / 40)
    probability += max(0.0, payload.payment_failures_12m / 12)
    probability += max(0.0, payload.usage_drop_pct / 250)
    probability += max(0.0, (4.5 - payload.csat_score) / 30)
    probability += max(0.0, (30 - payload.nps_score) / 250)
    if payload.contract_type.lower() == "monthly":
        probability += 0.03
    return float(min(max(probability, 0.02), 0.95))


def build_app() -> FastAPI:
    app = FastAPI(title="B2B SaaS Churn Demo", version="2.0.0")
    model = load_model()
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": model is not None}

    @app.get("/", response_class=HTMLResponse)
    def home():
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return HTMLResponse(index_path.read_text(encoding="utf-8"))
        return HTMLResponse("<!doctype html><html><body><h1>B2B SaaS Churn Demo</h1></body></html>")

    @app.post("/api/predict")
    def predict(payload: PredictionRequest):
        if model is None:
            probability = heuristic_probability(payload)
            source = "heuristic"
        else:
            probability = predict_probability(model, payload.model_dump())
            source = "trained_model"
        probability = float(np.clip(probability, 0.0, 1.0))
        return {
            "churn_probability": round(probability, 4),
            "risk_band": _risk_band(probability),
            "recommended_action": _action(probability),
            "model_source": source,
        }

    return app


app = build_app()
