# Data Dictionary

This is a **synthetic but behaviorally structured** event-level dataset created for the
**Real-Time Engagement Prediction & Campaign Optimization** portfolio project.

## Targets
- `clicked`: CTR target (1 = impression clicked).
- `converted`: conversion target. A conversion can occur only after a click.
  For post-click CVR modeling, train/evaluate on `clicked == 1`.
- `order_value`: realized revenue after conversion. **Post-outcome leakage field — never use as a model feature.**

## Columns
| Column | Meaning | Modeling use |
|---|---|---|
| event_id | Unique impression/event identifier | ID only |
| timestamp | Event time | Temporal split / time features |
| split | Preassigned chronological split | Split control |
| user_id | Pseudonymous user ID | Historical/aggregate features |
| campaign_id | Campaign identifier | Aggregate/categorical features |
| ad_id | Creative/ad identifier | Aggregate/categorical features |
| user_segment | Coarse behavioral segment | Feature |
| preferred_category | User's preferred category | Feature |
| product_category | Campaign product category | Feature |
| campaign_objective | traffic/conversions/retargeting/awareness | Feature |
| ad_format | banner/native/carousel/video | Feature |
| region | Coarse region; small missingness | Feature |
| device_type | mobile/desktop/tablet | Feature |
| os | Device operating system | Feature |
| browser | Browser; small missingness | Feature |
| traffic_source | paid_search/social/display/affiliate/email | Feature |
| ad_position | Impression position 1–6 | Feature |
| session_depth | Current session depth | Feature |
| prior_page_views | Page views before impression in current session | Feature |
| time_on_site_sec | Time on site before impression | Feature |
| user_tenure_days | Account/customer tenure at event time | Feature |
| product_price | Advertised item/service price | Feature/value input |
| discount_pct | Discount visible at impression time | Feature |
| ad_quality_score | Precomputed creative-quality proxy | Feature |
| campaign_quality_score | Campaign quality proxy | Feature |
| bid_cpc | Campaign bid value | Feature/optimization input |
| campaign_daily_budget | Available daily campaign budget | Optimization input |
| impression_cost | Cost of serving the impression | Optimization input |
| landing_page_load_ms | Page performance signal; small missingness | Feature |
| clicked | CTR label | Target |
| converted | Conversion label | Target |
| order_value | Realized revenue only after conversion | Outcome/reporting only |

## Recommended modeling
1. CTR model: all impressions, target `clicked`.
2. CVR model: only clicked impressions, target `converted`.
3. Compute leakage-safe historical features separately inside each chronological split:
   expanding user/campaign/ad CTR, CVR, recency, frequency, category affinity, etc.
4. Fit preprocessing only on train data.
5. Tune on validation; touch test only once for final evaluation.

## Split
- Train: 23,100 rows
- Validation: 4,950 rows
- Test: 4,950 rows
- Total: 33,000 rows

The split is chronological, not random. The test period contains a mild traffic-mix shift,
which is intentional for drift-monitoring and retraining demonstrations.
