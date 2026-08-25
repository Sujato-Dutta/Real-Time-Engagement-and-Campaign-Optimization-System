import pandas as pd
import numpy as np

def compute_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute instant row-level behavioral and temporal features."""
    res = df.copy()

    # Time features
    if "timestamp" in res.columns:
        ts = pd.to_datetime(res["timestamp"])
        res["hour_of_day"] = ts.dt.hour
        res["day_of_week"] = ts.dt.dayofweek
        res["is_weekend"] = (res["day_of_week"] >= 5).astype(int)
    else:
        res["hour_of_day"] = 12
        res["day_of_week"] = 2
        res["is_weekend"] = 0

    # Pricing features
    price = res["product_price"] if "product_price" in res.columns else 50.0
    discount = res["discount_pct"] if "discount_pct" in res.columns else 0.0
    res["effective_price"] = price * (1.0 - discount / 100.0)

    # Session engagement signals
    session_depth = res["session_depth"] if "session_depth" in res.columns else 1.0
    prior_views = res["prior_page_views"] if "prior_page_views" in res.columns else 0.0
    res["engagement_depth_ratio"] = session_depth / (prior_views + 1.0)

    # Quality interaction
    ad_q = res["ad_quality_score"] if "ad_quality_score" in res.columns else 0.5
    camp_q = res["campaign_quality_score"] if "campaign_quality_score" in res.columns else 0.5
    res["quality_interaction"] = ad_q * camp_q

    # Category match
    pref_cat = res["preferred_category"] if "preferred_category" in res.columns else ""
    prod_cat = res["product_category"] if "product_category" in res.columns else ""
    res["is_preferred_category_match"] = (pref_cat == prod_cat).astype(int)

    return res
