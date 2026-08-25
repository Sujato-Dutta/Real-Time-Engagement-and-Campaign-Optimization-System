import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from src.engagement.utils.logging import logger

class HistoricalFeatureExtractor:
    """Computes expanding historical aggregate signals without future leakage."""

    def __init__(self, prior_ctr: float = 0.133, prior_cvr: float = 0.177, smoothing_weight: float = 5.0):
        self.prior_ctr = prior_ctr
        self.prior_cvr = prior_cvr
        self.smoothing_weight = smoothing_weight
        self.user_stats: Dict[str, Dict[str, float]] = {}
        self.campaign_stats: Dict[str, Dict[str, float]] = {}
        self.ad_stats: Dict[str, Dict[str, float]] = {}
        self.user_cat_stats: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.user_last_ts: Dict[str, pd.Timestamp] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute expanding historical features strictly over chronological records."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        n = len(df)
        user_hist_imp = np.zeros(n, dtype=np.float32)
        user_hist_clk = np.zeros(n, dtype=np.float32)
        user_hist_cnv = np.zeros(n, dtype=np.float32)
        user_hist_ctr = np.zeros(n, dtype=np.float32)
        user_hist_cvr = np.zeros(n, dtype=np.float32)
        user_recency = np.zeros(n, dtype=np.float32)
        user_cat_aff = np.zeros(n, dtype=np.float32)

        camp_hist_imp = np.zeros(n, dtype=np.float32)
        camp_hist_clk = np.zeros(n, dtype=np.float32)
        camp_hist_cnv = np.zeros(n, dtype=np.float32)
        camp_hist_ctr = np.zeros(n, dtype=np.float32)
        camp_hist_cvr = np.zeros(n, dtype=np.float32)

        ad_hist_imp = np.zeros(n, dtype=np.float32)
        ad_hist_clk = np.zeros(n, dtype=np.float32)
        ad_hist_ctr = np.zeros(n, dtype=np.float32)

        # Reset dictionaries
        self.user_stats.clear()
        self.campaign_stats.clear()
        self.ad_stats.clear()
        self.user_cat_stats.clear()
        self.user_last_ts.clear()

        has_click = "clicked" in df.columns
        has_conv = "converted" in df.columns

        u_ids = df["user_id"].values
        c_ids = df["campaign_id"].values
        a_ids = df["ad_id"].values
        cat_ids = df["product_category"].values if "product_category" in df.columns else ["all"] * n
        ts_values = df["timestamp"].values
        clk_values = df["clicked"].values if has_click else np.zeros(n)
        cnv_values = df["converted"].values if has_conv else np.zeros(n)

        smooth_ctr_prior = self.prior_ctr * self.smoothing_weight
        smooth_cvr_prior = self.prior_cvr * self.smoothing_weight

        for i in range(n):
            uid = u_ids[i]
            cid = c_ids[i]
            aid = a_ids[i]
            cat = cat_ids[i]
            ts = pd.Timestamp(ts_values[i])

            # 1. User historical stats (prior to current event)
            ust = self.user_stats.get(uid)
            if ust is None:
                user_hist_imp[i] = 0.0
                user_hist_clk[i] = 0.0
                user_hist_cnv[i] = 0.0
                user_hist_ctr[i] = self.prior_ctr
                user_hist_cvr[i] = self.prior_cvr
                user_recency[i] = 168.0  # default 1 week
            else:
                user_hist_imp[i] = ust["imp"]
                user_hist_clk[i] = ust["clk"]
                user_hist_cnv[i] = ust["cnv"]
                user_hist_ctr[i] = (ust["clk"] + smooth_ctr_prior) / (ust["imp"] + self.smoothing_weight)
                user_hist_cvr[i] = (ust["cnv"] + smooth_cvr_prior) / (ust["clk"] + self.smoothing_weight)
                last_t = self.user_last_ts.get(uid, ts)
                diff_hours = max(0.0, (ts - last_t).total_seconds() / 3600.0)
                user_recency[i] = diff_hours

            # Category affinity
            ucat_st = self.user_cat_stats.get((uid, cat))
            if ucat_st is None or ust is None or ust["imp"] == 0:
                user_cat_aff[i] = 0.0
            else:
                user_cat_aff[i] = ucat_st["imp"] / (ust["imp"] + 1e-5)

            # 2. Campaign historical stats
            cst = self.campaign_stats.get(cid)
            if cst is None:
                camp_hist_imp[i] = 0.0
                camp_hist_clk[i] = 0.0
                camp_hist_cnv[i] = 0.0
                camp_hist_ctr[i] = self.prior_ctr
                camp_hist_cvr[i] = self.prior_cvr
            else:
                camp_hist_imp[i] = cst["imp"]
                camp_hist_clk[i] = cst["clk"]
                camp_hist_cnv[i] = cst["cnv"]
                camp_hist_ctr[i] = (cst["clk"] + smooth_ctr_prior) / (cst["imp"] + self.smoothing_weight)
                camp_hist_cvr[i] = (cst["cnv"] + smooth_cvr_prior) / (cst["clk"] + self.smoothing_weight)

            # 3. Ad historical stats
            ast = self.ad_stats.get(aid)
            if ast is None:
                ad_hist_imp[i] = 0.0
                ad_hist_clk[i] = 0.0
                ad_hist_ctr[i] = self.prior_ctr
            else:
                ad_hist_imp[i] = ast["imp"]
                ad_hist_clk[i] = ast["clk"]
                ad_hist_ctr[i] = (ast["clk"] + smooth_ctr_prior) / (ast["imp"] + self.smoothing_weight)

            # Update historical state for future events
            clk = float(clk_values[i])
            cnv = float(cnv_values[i])

            if ust is None:
                self.user_stats[uid] = {"imp": 1.0, "clk": clk, "cnv": cnv}
            else:
                ust["imp"] += 1.0
                ust["clk"] += clk
                ust["cnv"] += cnv
            self.user_last_ts[uid] = ts

            if ucat_st is None:
                self.user_cat_stats[(uid, cat)] = {"imp": 1.0, "clk": clk}
            else:
                ucat_st["imp"] += 1.0
                ucat_st["clk"] += clk

            if cst is None:
                self.campaign_stats[cid] = {"imp": 1.0, "clk": clk, "cnv": cnv}
            else:
                cst["imp"] += 1.0
                cst["clk"] += clk
                cst["cnv"] += cnv

            if ast is None:
                self.ad_stats[aid] = {"imp": 1.0, "clk": clk}
            else:
                ast["imp"] += 1.0
                ast["clk"] += clk

        df["user_hist_impressions"] = user_hist_imp
        df["user_hist_clicks"] = user_hist_clk
        df["user_hist_conversions"] = user_hist_cnv
        df["user_hist_ctr"] = user_hist_ctr
        df["user_hist_cvr"] = user_hist_cvr
        df["campaign_hist_impressions"] = camp_hist_imp
        df["campaign_hist_clicks"] = camp_hist_clk
        df["campaign_hist_conversions"] = camp_hist_cnv
        df["campaign_hist_ctr"] = camp_hist_ctr
        df["campaign_hist_cvr"] = camp_hist_cvr
        df["ad_hist_impressions"] = ad_hist_imp
        df["ad_hist_clicks"] = ad_hist_clk
        df["ad_hist_ctr"] = ad_hist_ctr
        df["user_recency_hours"] = user_recency
        df["user_category_affinity"] = user_cat_aff

        return df

    def transform(self, df: pd.DataFrame, update_state: bool = False) -> pd.DataFrame:
        """Apply learned historical state to new dataframe (e.g. validation, test, or inference)."""
        df = df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("timestamp").reset_index(drop=True)

        n = len(df)
        user_hist_imp = np.zeros(n, dtype=np.float32)
        user_hist_clk = np.zeros(n, dtype=np.float32)
        user_hist_cnv = np.zeros(n, dtype=np.float32)
        user_hist_ctr = np.zeros(n, dtype=np.float32)
        user_hist_cvr = np.zeros(n, dtype=np.float32)
        user_recency = np.zeros(n, dtype=np.float32)
        user_cat_aff = np.zeros(n, dtype=np.float32)

        camp_hist_imp = np.zeros(n, dtype=np.float32)
        camp_hist_clk = np.zeros(n, dtype=np.float32)
        camp_hist_cnv = np.zeros(n, dtype=np.float32)
        camp_hist_ctr = np.zeros(n, dtype=np.float32)
        camp_hist_cvr = np.zeros(n, dtype=np.float32)

        ad_hist_imp = np.zeros(n, dtype=np.float32)
        ad_hist_clk = np.zeros(n, dtype=np.float32)
        ad_hist_ctr = np.zeros(n, dtype=np.float32)

        smooth_ctr_prior = self.prior_ctr * self.smoothing_weight
        smooth_cvr_prior = self.prior_cvr * self.smoothing_weight

        u_ids = df["user_id"].values if "user_id" in df.columns else ["u_default"] * n
        c_ids = df["campaign_id"].values if "campaign_id" in df.columns else ["c_default"] * n
        a_ids = df["ad_id"].values if "ad_id" in df.columns else ["a_default"] * n
        cat_ids = df["product_category"].values if "product_category" in df.columns else ["all"] * n
        ts_values = df["timestamp"].values if "timestamp" in df.columns else [pd.Timestamp.now()] * n
        has_click = "clicked" in df.columns
        has_conv = "converted" in df.columns
        clk_values = df["clicked"].values if has_click else np.zeros(n)
        cnv_values = df["converted"].values if has_conv else np.zeros(n)

        for i in range(n):
            uid = str(u_ids[i])
            cid = str(c_ids[i])
            aid = str(a_ids[i])
            cat = str(cat_ids[i])
            ts = pd.Timestamp(ts_values[i])

            ust = self.user_stats.get(uid)
            if ust is None:
                user_hist_imp[i] = 0.0
                user_hist_clk[i] = 0.0
                user_hist_cnv[i] = 0.0
                user_hist_ctr[i] = self.prior_ctr
                user_hist_cvr[i] = self.prior_cvr
                user_recency[i] = 168.0
            else:
                user_hist_imp[i] = ust["imp"]
                user_hist_clk[i] = ust["clk"]
                user_hist_cnv[i] = ust["cnv"]
                user_hist_ctr[i] = (ust["clk"] + smooth_ctr_prior) / (ust["imp"] + self.smoothing_weight)
                user_hist_cvr[i] = (ust["cnv"] + smooth_cvr_prior) / (ust["clk"] + self.smoothing_weight)
                last_t = self.user_last_ts.get(uid, ts)
                diff_hours = max(0.0, (ts - last_t).total_seconds() / 3600.0)
                user_recency[i] = diff_hours

            ucat_st = self.user_cat_stats.get((uid, cat))
            if ucat_st is None or ust is None or ust["imp"] == 0:
                user_cat_aff[i] = 0.0
            else:
                user_cat_aff[i] = ucat_st["imp"] / (ust["imp"] + 1e-5)

            cst = self.campaign_stats.get(cid)
            if cst is None:
                camp_hist_imp[i] = 0.0
                camp_hist_clk[i] = 0.0
                camp_hist_cnv[i] = 0.0
                camp_hist_ctr[i] = self.prior_ctr
                camp_hist_cvr[i] = self.prior_cvr
            else:
                camp_hist_imp[i] = cst["imp"]
                camp_hist_clk[i] = cst["clk"]
                camp_hist_cnv[i] = cst["cnv"]
                camp_hist_ctr[i] = (cst["clk"] + smooth_ctr_prior) / (cst["imp"] + self.smoothing_weight)
                camp_hist_cvr[i] = (cst["cnv"] + smooth_cvr_prior) / (cst["clk"] + self.smoothing_weight)

            ast = self.ad_stats.get(aid)
            if ast is None:
                ad_hist_imp[i] = 0.0
                ad_hist_clk[i] = 0.0
                ad_hist_ctr[i] = self.prior_ctr
            else:
                ad_hist_imp[i] = ast["imp"]
                ad_hist_clk[i] = ast["clk"]
                ad_hist_ctr[i] = (ast["clk"] + smooth_ctr_prior) / (ast["imp"] + self.smoothing_weight)

            if update_state and has_click:
                clk = float(clk_values[i])
                cnv = float(cnv_values[i])
                if ust is None:
                    self.user_stats[uid] = {"imp": 1.0, "clk": clk, "cnv": cnv}
                else:
                    ust["imp"] += 1.0
                    ust["clk"] += clk
                    ust["cnv"] += cnv
                self.user_last_ts[uid] = ts

                if ucat_st is None:
                    self.user_cat_stats[(uid, cat)] = {"imp": 1.0, "clk": clk}
                else:
                    ucat_st["imp"] += 1.0
                    ucat_st["clk"] += clk

                if cst is None:
                    self.campaign_stats[cid] = {"imp": 1.0, "clk": clk, "cnv": cnv}
                else:
                    cst["imp"] += 1.0
                    cst["clk"] += clk
                    cst["cnv"] += cnv

                if ast is None:
                    self.ad_stats[aid] = {"imp": 1.0, "clk": clk}
                else:
                    ast["imp"] += 1.0
                    ast["clk"] += clk

        df["user_hist_impressions"] = user_hist_imp
        df["user_hist_clicks"] = user_hist_clk
        df["user_hist_conversions"] = user_hist_cnv
        df["user_hist_ctr"] = user_hist_ctr
        df["user_hist_cvr"] = user_hist_cvr
        df["campaign_hist_impressions"] = camp_hist_imp
        df["campaign_hist_clicks"] = camp_hist_clk
        df["campaign_hist_conversions"] = camp_hist_cnv
        df["campaign_hist_ctr"] = camp_hist_ctr
        df["campaign_hist_cvr"] = camp_hist_cvr
        df["ad_hist_impressions"] = ad_hist_imp
        df["ad_hist_clicks"] = ad_hist_clk
        df["ad_hist_ctr"] = ad_hist_ctr
        df["user_recency_hours"] = user_recency
        df["user_category_affinity"] = user_cat_aff

        return df
