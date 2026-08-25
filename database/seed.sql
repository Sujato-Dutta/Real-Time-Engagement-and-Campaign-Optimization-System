-- Initial Seed Data for Real-Time Engagement System
INSERT INTO model_version_records (model_name, version, status, roc_auc, pr_auc, brier_score, f1_score, calibration_method, threshold)
VALUES 
('ctr', 'production', 'active', 0.8150, 0.4520, 0.0895, 0.4680, 'sigmoid', 0.1850),
('cvr', 'production', 'active', 0.8320, 0.4910, 0.1120, 0.5120, 'isotonic', 0.2200)
ON CONFLICT DO NOTHING;
