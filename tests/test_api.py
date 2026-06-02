from __future__ import annotations

from fastapi.testclient import TestClient

from b2b_saas_ml.api import app


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"


def test_homepage_and_static_assets():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "B2B SaaS Churn Demo" in response.text

    static_response = client.get("/static/styles.css")
    assert static_response.status_code == 200
    assert "background" in static_response.text


def test_predict_endpoint():
    client = TestClient(app)
    response = client.post(
        "/api/predict",
        json={
            "country": "United States",
            "region": "West",
            "industry": "Software",
            "company_size_band": "Mid-Market",
            "customer_segment": "Mid-Market",
            "contract_type": "Annual",
            "plan_tier": "Growth",
            "pricing_model": "Per Seat",
            "support_tier": "Priority",
            "acquisition_channel": "Inbound",
            "seat_utilization_pct": 76,
            "feature_adoption_pct": 62,
            "weekly_logins": 24,
            "api_calls_30d": 900,
            "support_tickets_90d": 2,
            "escalations_90d": 0,
            "invoice_delay_days": 1,
            "payment_failures_12m": 0,
            "csat_score": 4.1,
            "nps_score": 20,
            "usage_drop_pct": 8,
            "product_health_score": 76,
            "renewal_months_left": 5,
            "discount_pct": 10,
            "mrr_usd": 2500,
            "annual_contract_value_usd": 30000,
            "integrations_active": 2,
            "unresolved_tickets": 0,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert 0.0 <= payload["churn_probability"] <= 1.0
    assert payload["risk_band"] in {"Low Risk", "Medium Risk", "High Risk"}
