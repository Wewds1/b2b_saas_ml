from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "b2b_saas_health.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
STATIC_DIR = PROJECT_ROOT / "static"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

TARGET_COLUMN = "churn_next_90d"

MODEL_CATEGORICAL_COLUMNS = [
    "country",
    "region",
    "industry",
    "company_size_band",
    "customer_segment",
    "contract_type",
    "plan_tier",
    "pricing_model",
    "support_tier",
    "acquisition_channel",
]

MODEL_NUMERIC_COLUMNS = [
    "seat_utilization_pct",
    "feature_adoption_pct",
    "weekly_logins",
    "api_calls_30d",
    "support_tickets_90d",
    "escalations_90d",
    "invoice_delay_days",
    "payment_failures_12m",
    "csat_score",
    "nps_score",
    "usage_drop_pct",
    "product_health_score",
    "renewal_months_left",
    "discount_pct",
    "mrr_usd",
    "annual_contract_value_usd",
    "integrations_active",
    "unresolved_tickets",
]

INDICATOR_COLUMNS = MODEL_NUMERIC_COLUMNS.copy()

DERIVED_NUMERIC_COLUMNS = [
    "billing_pressure",
    "support_intensity",
    "usage_gap",
    "health_gap",
    "renewal_pressure",
    "log_mrr",
    "log_api_calls",
]

FEATURE_NUMERIC_COLUMNS = MODEL_NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS + [
    f"{column}_missing" for column in INDICATOR_COLUMNS
]

COUNTRY_MAP = {
    "usa": "United States",
    "united states": "United States",
    "canada": "Canada",
    "uk": "United Kingdom",
    "united kingdom": "United Kingdom",
    "brazil": "Brazil",
    "brasil": "Brazil",
    "india": "India",
    "australia": "Australia",
    "south africa": "South Africa",
    "south_africa": "South Africa",
    "mexico": "Mexico",
    "sg": "Singapore",
    "singapore": "Singapore",
}

CONTRACT_MAP = {
    "monthly": "Monthly",
    "month-to-month": "Monthly",
    "month to month": "Monthly",
    "mtm": "Monthly",
    "annual": "Annual",
    "1 year": "Annual",
    "12 month": "Annual",
    "24 month": "Multi-Year",
    "multi-year": "Multi-Year",
    "multi_year": "Multi-Year",
}

PLAN_MAP = {
    "starter": "Starter",
    "basic": "Starter",
    "entry": "Starter",
    "growth": "Growth",
    "pro": "Growth",
    "scale": "Scale",
    "business": "Scale",
    "enterprise": "Enterprise",
    "elite": "Enterprise",
    "custom": "Enterprise",
}

PRICING_MAP = {
    "per seat": "Per Seat",
    "seat based": "Per Seat",
    "user-based": "Per Seat",
    "usage based": "Usage-Based",
    "usage-based": "Usage-Based",
    "metered": "Usage-Based",
    "hybrid": "Hybrid",
    "flat fee": "Flat Fee",
    "subscription": "Flat Fee",
}

CHANNEL_MAP = {
    "inbound": "Inbound",
    "organic": "Inbound",
    "seo": "Inbound",
    "outbound": "Outbound",
    "sales led": "Outbound",
    "cold outreach": "Outbound",
    "partner": "Partner",
    "channel": "Partner",
    "referral": "Partner",
    "marketplace": "Marketplace",
    "app store": "Marketplace",
    "customer success": "Customer Success",
    "cs": "Customer Success",
    "expansion": "Customer Success",
}

SUPPORT_MAP = {
    "standard": "Standard",
    "bronze": "Standard",
    "priority": "Priority",
    "silver": "Priority",
    "premium": "Premium",
    "gold": "Premium",
    "dedicated": "Dedicated",
    "platinum": "Dedicated",
}

