-- Schema for Real-Time Engagement & Campaign Optimization System
-- Compatible with Supabase PostgreSQL and SQLite

CREATE TABLE IF NOT EXISTS prediction_logs (
    id SERIAL PRIMARY KEY,
    event_id VARCHAR(100),
    user_id VARCHAR(100),
    campaign_id VARCHAR(100),
    ad_id VARCHAR(100),
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    predicted_ctr DOUBLE PRECISION NOT NULL,
    predicted_cvr DOUBLE PRECISION NOT NULL,
    expected_value DOUBLE PRECISION NOT NULL,
    model_version VARCHAR(50) DEFAULT 'production',
    latency_ms DOUBLE PRECISION,
    features JSONB
);

CREATE INDEX IF NOT EXISTS idx_pred_event ON prediction_logs(event_id);
CREATE INDEX IF NOT EXISTS idx_pred_user ON prediction_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_pred_campaign ON prediction_logs(campaign_id);
CREATE INDEX IF NOT EXISTS idx_pred_time ON prediction_logs(timestamp);

CREATE TABLE IF NOT EXISTS campaign_decisions (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(100) UNIQUE,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    strategy VARCHAR(50) NOT NULL,
    total_budget DOUBLE PRECISION NOT NULL,
    total_spent DOUBLE PRECISION NOT NULL,
    budget_utilization_pct DOUBLE PRECISION NOT NULL,
    impressions_served INTEGER NOT NULL,
    total_candidates INTEGER NOT NULL,
    expected_conversions DOUBLE PRECISION NOT NULL,
    total_expected_value DOUBLE PRECISION NOT NULL,
    cost_per_expected_conversion DOUBLE PRECISION NOT NULL,
    expected_roi DOUBLE PRECISION NOT NULL,
    decision_summary JSONB
);

CREATE TABLE IF NOT EXISTS model_version_records (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(50) NOT NULL,
    version VARCHAR(50) NOT NULL,
    status VARCHAR(20) DEFAULT 'active',
    registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    roc_auc DOUBLE PRECISION,
    pr_auc DOUBLE PRECISION,
    brier_score DOUBLE PRECISION,
    f1_score DOUBLE PRECISION,
    calibration_method VARCHAR(50),
    threshold DOUBLE PRECISION,
    metadata_json JSONB
);

CREATE TABLE IF NOT EXISTS drift_event_records (
    id SERIAL PRIMARY KEY,
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    feature_name VARCHAR(100) NOT NULL,
    psi_score DOUBLE PRECISION NOT NULL,
    ks_pvalue DOUBLE PRECISION NOT NULL,
    drift_status VARCHAR(50) NOT NULL,
    details JSONB
);
