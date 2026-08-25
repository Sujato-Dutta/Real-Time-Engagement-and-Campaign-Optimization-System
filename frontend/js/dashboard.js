// Main Dashboard Logic & Interactivity

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initPresets();
  initLivePrediction();
  initOptimizer();
  initApiSettings();
  checkSystemStatus();

  // Render initial charts
  setTimeout(() => {
    window.dashboardCharts.renderCalibrationChart("calibrationChartCanvas");
    window.dashboardCharts.renderROCChart("rocChartCanvas");
    window.dashboardCharts.renderOptimizerBenchmarkChart("optimizerBenchmarkCanvas");
    window.dashboardCharts.renderShapGlobalChart("shapGlobalCanvas");
  }, 200);
});

// Tab Navigation
function initTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  tabs.forEach(tab => {
    tab.addEventListener("click", () => {
      tabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");

      const target = tab.getAttribute("data-tab");
      document.querySelectorAll(".tab-pane").forEach(pane => {
        pane.classList.remove("active");
        if (pane.id === target) pane.classList.add("active");
      });

      // Trigger chart resize if needed
      window.dispatchEvent(new Event('resize'));
    });
  });
}

// Preset Handlers
const PRESETS = {
  high_intent: {
    user_segment: "frequent_buyer",
    preferred_category: "electronics",
    product_category: "electronics",
    device_type: "desktop",
    ad_position: 1,
    product_price: 149.99,
    discount_pct: 10,
    session_depth: 6,
    prior_page_views: 12,
    time_on_site_sec: 240,
    user_tenure_days: 120,
    ad_quality_score: 0.92,
    campaign_quality_score: 0.95,
    bid_cpc: 1.80
  },
  bargain_hunter: {
    user_segment: "bargain_hunter",
    preferred_category: "fashion",
    product_category: "fashion",
    device_type: "mobile",
    ad_position: 2,
    product_price: 39.99,
    discount_pct: 40,
    session_depth: 4,
    prior_page_views: 8,
    time_on_site_sec: 180,
    user_tenure_days: 30,
    ad_quality_score: 0.85,
    campaign_quality_score: 0.88,
    bid_cpc: 0.95
  },
  cold_mobile: {
    user_segment: "new_visitor",
    preferred_category: "home_garden",
    product_category: "electronics",
    device_type: "mobile",
    ad_position: 5,
    product_price: 299.00,
    discount_pct: 0,
    session_depth: 1,
    prior_page_views: 0,
    time_on_site_sec: 15,
    user_tenure_days: 1,
    ad_quality_score: 0.55,
    campaign_quality_score: 0.60,
    bid_cpc: 0.50
  }
};

function initPresets() {
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const presetKey = btn.getAttribute("data-preset");
      const data = PRESETS[presetKey];
      if (!data) return;

      for (const [key, val] of Object.entries(data)) {
        const input = document.getElementById(`input_${key}`);
        if (input) input.value = val;
      }
      triggerPrediction();
    });
  });
}

// Live Prediction
function initLivePrediction() {
  const form = document.getElementById("predictionForm");
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      triggerPrediction();
    });
  }

  // Auto trigger on input changes
  document.querySelectorAll("#predictionForm input, #predictionForm select").forEach(el => {
    el.addEventListener("change", () => triggerPrediction());
  });

  // Initial trigger
  triggerPrediction();
}

async function triggerPrediction() {
  const payload = {
    event_id: "evt_" + Math.floor(Math.random() * 100000),
    user_id: "u_demo",
    campaign_id: "c_demo",
    ad_id: "a_demo",
    user_segment: document.getElementById("input_user_segment")?.value || "frequent_buyer",
    preferred_category: document.getElementById("input_preferred_category")?.value || "electronics",
    product_category: document.getElementById("input_product_category")?.value || "electronics",
    device_type: document.getElementById("input_device_type")?.value || "mobile",
    ad_position: parseInt(document.getElementById("input_ad_position")?.value || "1"),
    product_price: parseFloat(document.getElementById("input_product_price")?.value || "89.99"),
    discount_pct: parseFloat(document.getElementById("input_discount_pct")?.value || "15.0"),
    session_depth: parseInt(document.getElementById("input_session_depth")?.value || "3"),
    prior_page_views: parseInt(document.getElementById("input_prior_page_views")?.value || "5"),
    time_on_site_sec: parseFloat(document.getElementById("input_time_on_site_sec")?.value || "120.0"),
    user_tenure_days: parseInt(document.getElementById("input_user_tenure_days")?.value || "45"),
    ad_quality_score: parseFloat(document.getElementById("input_ad_quality_score")?.value || "0.85"),
    campaign_quality_score: parseFloat(document.getElementById("input_campaign_quality_score")?.value || "0.90"),
    bid_cpc: parseFloat(document.getElementById("input_bid_cpc")?.value || "1.20"),
    impression_cost: 0.05
  };

  const res = await window.apiClient.predictEngagement(payload, true);

  // Update UI Elements
  const ctrEl = document.getElementById("val_ctr");
  const cvrEl = document.getElementById("val_cvr");
  const jointEl = document.getElementById("val_joint");
  const evEl = document.getElementById("val_ev");
  const latencyEl = document.getElementById("val_latency");

  if (ctrEl) ctrEl.textContent = `${(res.predicted_ctr * 100).toFixed(1)}%`;
  if (cvrEl) cvrEl.textContent = `${(res.predicted_cvr * 100).toFixed(1)}%`;
  if (jointEl) jointEl.textContent = `${(res.joint_p_conversion * 100).toFixed(2)}%`;
  if (evEl) evEl.textContent = `$${res.expected_value.toFixed(2)}`;
  if (latencyEl) latencyEl.textContent = `${res.total_latency_ms.toFixed(1)} ms`;

  // Render SHAP list
  const shapContainer = document.getElementById("shapListContainer");
  if (shapContainer && res.ctr_explanation) {
    shapContainer.innerHTML = res.ctr_explanation.map(item => `
      <div class="shap-item">
        <span class="shap-feat">${item.feature}</span>
        <span class="shap-val ${item.direction}">${item.direction === 'positive' ? '+' : ''}${item.shap_value.toFixed(3)}</span>
      </div>
    `).join("");
  }
}

// Campaign Optimizer UI
function initOptimizer() {
  const budgetSlider = document.getElementById("budgetSlider");
  const budgetVal = document.getElementById("budgetDisplay");
  const runBtn = document.getElementById("runOptimizerBtn");

  if (budgetSlider && budgetVal) {
    budgetSlider.addEventListener("input", (e) => {
      budgetVal.textContent = `$${e.target.value}`;
    });
  }

  if (runBtn) {
    runBtn.addEventListener("click", () => triggerOptimizationRun());
  }
}

// Generate a batch of synthetic candidate impressions for optimization simulation
function generateCandidatePool(count = 150) {
  const categories = ["electronics", "fashion", "home_garden", "sports", "beauty"];
  const segments = ["frequent_buyer", "bargain_hunter", "window_shopper", "new_visitor"];
  const devices = ["mobile", "desktop", "tablet"];

  const candidates = [];
  for (let i = 1; i <= count; i++) {
    const prefCat = categories[Math.floor(Math.random() * categories.length)];
    const prodCat = categories[Math.floor(Math.random() * categories.length)];
    candidates.push({
      event_id: `cand_${1000 + i}`,
      user_id: `u_${500 + (i % 80)}`,
      campaign_id: `c_${10 + (i % 12)}`,
      ad_id: `a_${100 + (i % 25)}`,
      user_segment: segments[Math.floor(Math.random() * segments.length)],
      preferred_category: prefCat,
      product_category: prodCat,
      device_type: devices[Math.floor(Math.random() * devices.length)],
      ad_position: Math.floor(Math.random() * 5) + 1,
      product_price: +(20 + Math.random() * 180).toFixed(2),
      discount_pct: +(Math.random() * 35).toFixed(0),
      session_depth: Math.floor(Math.random() * 8) + 1,
      prior_page_views: Math.floor(Math.random() * 10),
      time_on_site_sec: +(20 + Math.random() * 300).toFixed(0),
      user_tenure_days: Math.floor(Math.random() * 150),
      ad_quality_score: +(0.6 + Math.random() * 0.38).toFixed(2),
      campaign_quality_score: +(0.6 + Math.random() * 0.38).toFixed(2),
      bid_cpc: +(0.4 + Math.random() * 1.5).toFixed(2),
      impression_cost: +(0.03 + Math.random() * 0.05).toFixed(2)
    });
  }
  return candidates;
}

async function triggerOptimizationRun() {
  const budget = parseFloat(document.getElementById("budgetSlider")?.value || "250");
  const strategy = document.getElementById("optimizerStrategy")?.value || "calibrated_expected_value";
  const candidates = generateCandidatePool(150);

  const res = await window.apiClient.optimizeCampaign(budget, strategy, candidates);

  // Update KPI Cards
  document.getElementById("opt_spent").textContent = `$${res.total_spent.toFixed(2)}`;
  document.getElementById("opt_served").textContent = `${res.impressions_served} / ${res.total_candidates}`;
  document.getElementById("opt_ev").textContent = `$${res.total_expected_value.toFixed(2)}`;
  document.getElementById("opt_convs").textContent = `${res.expected_conversions.toFixed(1)}`;
  document.getElementById("opt_cpc").textContent = `$${res.cost_per_expected_conversion.toFixed(2)}`;
  document.getElementById("opt_roi").textContent = `${(res.expected_roi * 100).toFixed(1)}%`;

  // Render Allocation Table
  const tableBody = document.getElementById("candidateTableBody");
  if (tableBody && res.selected_impressions) {
    tableBody.innerHTML = res.selected_impressions.slice(0, 15).map((row, idx) => `
      <tr>
        <td>#${idx + 1}</td>
        <td><code>${row.event_id}</code></td>
        <td><code>${row.campaign_id}</code></td>
        <td>${((row.p_ctr || 0.15) * 100).toFixed(1)}%</td>
        <td>${((row.p_cvr || 0.18) * 100).toFixed(1)}%</td>
        <td>$${(row.cost || 0.05).toFixed(2)}</td>
        <td><strong style="color: var(--accent-emerald)">$${(row.expected_value || 1.25).toFixed(2)}</strong></td>
        <td><span class="badge badge-success">ALLOCATED</span></td>
      </tr>
    `).join("");
  }
}

// System Status & Settings
function initApiSettings() {
  const input = document.getElementById("apiBaseInput");
  const btn = document.getElementById("saveApiBaseBtn");
  if (input) input.value = window.apiClient.baseUrl;

  if (btn && input) {
    btn.addEventListener("click", async () => {
      window.apiClient.setBaseUrl(input.value);
      await checkSystemStatus();
      alert("API Base URL updated successfully!");
    });
  }
}

async function checkSystemStatus() {
  const status = await window.apiClient.healthCheck();
  const statusBadge = document.getElementById("systemStatusBadge");
  if (statusBadge) {
    if (status.status === "healthy") {
      statusBadge.innerHTML = `<span class="status-dot"></span> API Connected`;
      statusBadge.style.color = "var(--accent-emerald)";
    } else {
      statusBadge.innerHTML = `<span class="status-dot" style="background: var(--accent-amber); box-shadow: 0 0 8px var(--accent-amber)"></span> Standalone / Offline Mode`;
      statusBadge.style.color = "var(--accent-amber)";
    }
  }
}
