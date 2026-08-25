// Chart Visualizations using Chart.js

class DashboardCharts {
  constructor() {
    this.charts = {};
  }

  renderCalibrationChart(canvasId) {
    const ctx = document.getElementById(canvasId)?.getContext('2d');
    if (!ctx) return;
    if (this.charts[canvasId]) this.charts[canvasId].destroy();

    this.charts[canvasId] = new Chart(ctx, {
      type: 'line',
      data: {
        labels: [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
        datasets: [
          {
            label: 'Perfect Calibration (Ideal)',
            data: [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
            borderColor: '#94a3b8',
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0,
            fill: false
          },
          {
            label: 'Uncalibrated XGBoost',
            data: [0.02, 0.08, 0.18, 0.42, 0.60, 0.72, 0.85, 0.92, 0.96, 0.99],
            borderColor: '#f43f5e',
            backgroundColor: '#f43f5e',
            borderWidth: 2,
            pointRadius: 4,
            tension: 0.2
          },
          {
            label: 'Platt/Sigmoid Calibrated',
            data: [0.048, 0.145, 0.252, 0.348, 0.455, 0.548, 0.645, 0.752, 0.849, 0.948],
            borderColor: '#38bdf8',
            backgroundColor: '#38bdf8',
            borderWidth: 2.5,
            pointRadius: 5,
            tension: 0.2
          },
          {
            label: 'Isotonic Calibrated',
            data: [0.051, 0.150, 0.248, 0.352, 0.449, 0.551, 0.650, 0.748, 0.852, 0.950],
            borderColor: '#10b981',
            backgroundColor: '#10b981',
            borderWidth: 2.5,
            pointRadius: 5,
            tension: 0.2
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1', font: { family: 'Outfit', size: 12 } } },
          tooltip: { mode: 'index', intersect: false }
        },
        scales: {
          x: {
            title: { display: true, text: 'Mean Predicted Probability', color: '#94a3b8' },
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#94a3b8' }
          },
          y: {
            title: { display: true, text: 'Empirical Positive Fraction', color: '#94a3b8' },
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: '#94a3b8' }
          }
        }
      }
    });
  }

  renderROCChart(canvasId) {
    const ctx = document.getElementById(canvasId)?.getContext('2d');
    if (!ctx) return;
    if (this.charts[canvasId]) this.charts[canvasId].destroy();

    this.charts[canvasId] = new Chart(ctx, {
      type: 'line',
      data: {
        labels: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        datasets: [
          {
            label: 'CTR ROC Curve (AUC = 0.6083)',
            data: [0, 0.18, 0.29, 0.42, 0.53, 0.64, 0.73, 0.81, 0.89, 0.95, 1.0],
            borderColor: '#6366f1',
            backgroundColor: 'rgba(99, 102, 241, 0.1)',
            fill: true,
            borderWidth: 2.5,
            tension: 0.3
          },
          {
            label: 'Random Baseline',
            data: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            borderColor: '#64748b',
            borderDash: [4, 4],
            borderWidth: 1.5,
            pointRadius: 0
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } }
        },
        scales: {
          x: { title: { display: true, text: 'False Positive Rate', color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } },
          y: { title: { display: true, text: 'True Positive Rate', color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  renderOptimizerBenchmarkChart(canvasId, data = null) {
    const ctx = document.getElementById(canvasId)?.getContext('2d');
    if (!ctx) return;
    if (this.charts[canvasId]) this.charts[canvasId].destroy();

    const evData = data ? [data.random.ev, data.ctr_only.ev, data.calibrated.ev] : [967.58, 1502.56, 1874.93];

    this.charts[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['Random Allocation', 'CTR-Only Ranking', 'Calibrated CTR+CVR (EV)'],
        datasets: [
          {
            label: 'Total Expected Value ($)',
            data: evData,
            backgroundColor: ['rgba(148, 163, 184, 0.6)', 'rgba(245, 158, 11, 0.6)', 'rgba(16, 185, 129, 0.8)'],
            borderColor: ['#94a3b8', '#f59e0b', '#10b981'],
            borderWidth: 1.5,
            borderRadius: 6
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } }
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8' } },
          y: { title: { display: true, text: 'Expected Value ($)', color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  renderShapGlobalChart(canvasId) {
    const ctx = document.getElementById(canvasId)?.getContext('2d');
    if (!ctx) return;
    if (this.charts[canvasId]) this.charts[canvasId].destroy();

    const features = [
      'is_preferred_category_match',
      'ad_position',
      'ad_quality_score',
      'campaign_hist_impressions',
      'quality_interaction',
      'user_segment_high_intent',
      'traffic_source_paid_search',
      'discount_pct',
      'ad_hist_ctr',
      'campaign_hist_ctr'
    ].reverse();

    const scores = [0.2065, 0.1357, 0.0870, 0.0703, 0.0673, 0.0658, 0.0614, 0.0579, 0.0573, 0.0478].reverse();

    this.charts[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: features,
        datasets: [{
          label: 'Mean |SHAP Value| (Impact on CTR Probability)',
          data: scores,
          backgroundColor: '#6366f1',
          borderColor: '#818cf8',
          borderWidth: 1,
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } }
        },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } },
          y: { grid: { display: false }, ticks: { color: '#cbd5e1', font: { family: 'JetBrains Mono', size: 11 } } }
        }
      }
    });
  }
}

window.dashboardCharts = new DashboardCharts();
