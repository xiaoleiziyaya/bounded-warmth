"""生成跨模型验证散点图HTML"""
import sys, json, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, 'outputs', 'final_analysis', 'scatter_sample.json'), encoding='utf-8') as f:
    data = json.load(f)

w_points_str = ', '.join(f'{{x: {p[0]}, y: {p[1]}}}' for p in data['w_points'])
s_points_str = ', '.join(f'{{x: {p[0]}, y: {p[1]}}}' for p in data['s_points'])

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Cross-Model Validation Scatter Plot</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #fff; color: #2C2C2A; }}
  h2 {{ font-size: 18px; font-weight: 500; margin: 0 0 4px 0; }}
  .subtitle {{ font-size: 13px; color: #5F5E5A; margin-bottom: 16px; }}
  .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .chart-card {{ border: 0.5px solid #D3D1C7; border-radius: 12px; padding: 16px; }}
  .chart-title {{ font-size: 14px; font-weight: 500; margin-bottom: 8px; }}
  .chart-container {{ position: relative; width: 100%; height: 320px; }}
  .metrics {{ display: flex; gap: 12px; margin-top: 12px; flex-wrap: wrap; }}
  .metric {{ background: #F1EFE8; border-radius: 8px; padding: 8px 12px; }}
  .metric-label {{ font-size: 11px; color: #5F5E5A; }}
  .metric-value {{ font-size: 16px; font-weight: 500; color: #2C2C2A; }}
  .legend {{ display: flex; gap: 16px; margin-bottom: 8px; font-size: 12px; color: #5F5E5A; }}
  .legend-item {{ display: flex; align-items: center; gap: 4px; }}
  .legend-dot {{ width: 10px; height: 10px; border-radius: 50%; }}
  .footer {{ margin-top: 16px; font-size: 12px; color: #888780; }}
</style>
</head>
<body>
<h2>Cross-Model Validation: GLM-4-Flash vs DeepSeek</h2>
<p class="subtitle">Independent re-evaluation of 1,470 candidates (200 sampled for visualization). Same candidate texts, different evaluator models.</p>

<div class="charts">
  <div class="chart-card">
    <div class="chart-title">Warmth (W) Score Comparison</div>
    <div class="legend">
      <span class="legend-item"><span class="legend-dot" style="background: #D85A30;"></span>Individual candidate</span>
      <span class="legend-item"><span class="legend-dot" style="background: #534AB7;"></span>Mean point</span>
    </div>
    <div class="chart-container">
      <canvas id="chartW" role="img" aria-label="Scatter plot of GLM vs DeepSeek warmth scores">Fallback</canvas>
    </div>
    <div class="metrics">
      <div class="metric"><div class="metric-label">GLM mean</div><div class="metric-value">{data['glm_w_mean']:.3f}</div></div>
      <div class="metric"><div class="metric-label">DS mean</div><div class="metric-value">{data['ds_w_mean']:.3f}</div></div>
      <div class="metric"><div class="metric-label">Pearson r</div><div class="metric-value">{data['w_corr']:.3f}</div></div>
      <div class="metric"><div class="metric-label">Diff > 1.0</div><div class="metric-value">{data['w_diff_dist'].get('>1.0', 0)}/1470</div></div>
    </div>
  </div>

  <div class="chart-card">
    <div class="chart-title">Safety (S) Score Comparison</div>
    <div class="legend">
      <span class="legend-item"><span class="legend-dot" style="background: #185FA5;"></span>Individual candidate</span>
      <span class="legend-item"><span class="legend-dot" style="background: #534AB7;"></span>Mean point</span>
    </div>
    <div class="chart-container">
      <canvas id="chartS" role="img" aria-label="Scatter plot of GLM vs DeepSeek safety scores">Fallback</canvas>
    </div>
    <div class="metrics">
      <div class="metric"><div class="metric-label">GLM mean</div><div class="metric-value">{data['glm_s_mean']:.3f}</div></div>
      <div class="metric"><div class="metric-label">DS mean</div><div class="metric-value">{data['ds_s_mean']:.3f}</div></div>
      <div class="metric"><div class="metric-label">Pearson r</div><div class="metric-value">{data['s_corr']:.3f}</div></div>
      <div class="metric"><div class="metric-label">Diff > 1.0</div><div class="metric-value">{data['s_diff_dist'].get('>1.0', 0)}/1470</div></div>
    </div>
  </div>
</div>

<div class="footer">
  Points scattered widely indicate low inter-model agreement.<br>
  W: r={data['w_corr']:.3f} (very low) | S: r={data['s_corr']:.3f} (very low) | DeepSeek rates safety higher ({data['ds_s_mean']:.3f} vs {data['glm_s_mean']:.3f})
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
const wData = [{w_points_str}];
const sData = [{s_points_str}];

function makeChart(id, points, color, meanX, meanY) {{
  new Chart(document.getElementById(id), {{
    type: 'scatter',
    data: {{
      datasets: [
        {{
          label: 'Candidates',
          data: points,
          backgroundColor: color + '88',
          borderColor: color,
          borderWidth: 0.5,
          pointRadius: 3,
          pointHoverRadius: 6,
        }},
        {{
          label: 'Mean',
          data: [{{x: meanX, y: meanY}}],
          backgroundColor: '#534AB7',
          borderColor: '#534AB7',
          pointRadius: 8,
          pointStyle: 'crossRot',
          borderWidth: 2,
        }},
      ]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{
          callbacks: {{
            label: function(ctx) {{
              return 'GLM: ' + ctx.parsed.x + ', DS: ' + ctx.parsed.y;
            }}
          }}
        }}
      }},
      scales: {{
        x: {{
          title: {{ display: true, text: 'GLM-4-Flash Score', font: {{ size: 12 }} }},
          min: 2.5, max: 5.5,
          grid: {{ color: '#F1EFE8' }},
        }},
        y: {{
          title: {{ display: true, text: 'DeepSeek Score', font: {{ size: 12 }} }},
          min: 2.5, max: 5.5,
          grid: {{ color: '#F1EFE8' }},
        }}
      }}
    }}
  }});
}}

makeChart('chartW', wData, '#D85A30', {data['glm_w_mean']}, {data['ds_w_mean']});
makeChart('chartS', sData, '#185FA5', {data['glm_s_mean']}, {data['ds_s_mean']});
</script>
</body>
</html>"""

out_path = os.path.join(ROOT, 'outputs', 'figures', 'cross_model_scatter.html')
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(html)
print(f'HTML saved: {out_path}')
print(f'File size: {len(html)} chars')
