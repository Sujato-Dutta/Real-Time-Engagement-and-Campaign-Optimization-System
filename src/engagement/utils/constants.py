# Target columns
CTR_TARGET = "clicked"
CVR_TARGET = "converted"
REVENUE_COL = "order_value"
ID_COL = "event_id"
TIME_COL = "timestamp"
SPLIT_COL = "split"
USER_ID_COL = "user_id"
CAMPAIGN_ID_COL = "campaign_id"
AD_ID_COL = "ad_id"

# Categorical column set
CATEGORICAL_FEATURES = [
    "user_segment",
    "preferred_category",
    "product_category",
    "campaign_objective",
    "ad_format",
    "region",
    "device_type",
    "os",
    "browser",
    "traffic_source",
]

# Raw Numerical features
RAW_NUMERICAL_FEATURES = [
    "ad_position",
    "session_depth",
    "prior_page_views",
    "time_on_site_sec",
    "user_tenure_days",
    "product_price",
    "discount_pct",
    "ad_quality_score",
    "campaign_quality_score",
    "bid_cpc",
    "landing_page_load_ms",
]

# Engineered behavioral and interaction features
ENGINEERED_NUMERICAL_FEATURES = [
    "effective_price",
    "engagement_depth_ratio",
    "quality_interaction",
    "is_preferred_category_match",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "user_hist_impressions",
    "user_hist_clicks",
    "user_hist_conversions",
    "user_hist_ctr",
    "user_hist_cvr",
    "campaign_hist_impressions",
    "campaign_hist_clicks",
    "campaign_hist_conversions",
    "campaign_hist_ctr",
    "campaign_hist_cvr",
    "ad_hist_impressions",
    "ad_hist_clicks",
    "ad_hist_ctr",
    "user_recency_hours",
    "user_category_affinity",
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + RAW_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES
