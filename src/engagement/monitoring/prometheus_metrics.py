from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Prometheus Metrics Definitions
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP Requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP Request Latency in seconds",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5]
)

PREDICTION_CTR_HIST = Histogram(
    "prediction_ctr_distribution",
    "Distribution of predicted CTR values",
    buckets=[0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
)

PREDICTION_CVR_HIST = Histogram(
    "prediction_cvr_distribution",
    "Distribution of predicted CVR values",
    buckets=[0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
)

OPTIMIZATION_BUDGET_GAUGE = Gauge(
    "optimization_budget_spent_dollars",
    "Total dollars allocated in campaign optimization runs",
    ["strategy"]
)

OPTIMIZATION_ROI_GAUGE = Gauge(
    "optimization_expected_roi_ratio",
    "Expected ROI ratio for campaign optimizations",
    ["strategy"]
)

ACTIVE_MODEL_VERSION = Gauge(
    "active_model_info",
    "Currently loaded model version",
    ["model_name", "version", "calibration_method"]
)

DRIFT_PSI_GAUGE = Gauge(
    "feature_drift_psi",
    "Population Stability Index for monitored features",
    ["feature_name"]
)
