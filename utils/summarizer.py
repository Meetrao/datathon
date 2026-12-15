import re
from html import escape
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone
from typing import Optional
from utils.rag_engine import DatasetRAGEngine

def generate_executive_summary(
    df: pd.DataFrame,
    col_types: dict,
    cleaning_report: dict,
    ml_results: dict,
    batch_telemetry: Optional[dict] = None,
    rag_engine: Optional[DatasetRAGEngine] = None
) -> dict:
    """
    Generates structured AI Executive Brief cards matching enterprise design,
    grounded with RAG context vectors when available.
    """
    if rag_engine is None:
        rag_engine = DatasetRAGEngine()
        rag_engine.build_knowledge_base(df, col_types, cleaning_report, ml_results, batch_telemetry)

    rag_brief = rag_engine.generate_rag_executive_brief("Executive")

    n_rows, n_cols = cleaning_report['final_shape']
    
    # 1. Main Brief Narrative
    main_narrative = rag_brief.get('main_narrative', (
        f"The automated pipeline has analyzed **{n_rows:,} records** across **{n_cols} feature schemas**. "
    ))

    # 2. Ingestion & Velocity
    ingestion_box = rag_brief.get('ingestion', (
        f"Ingested in **{cleaning_report.get('execution_ms', 'N/A')}**. "
        f"Schema normalization evicted **{cleaning_report.get('duplicates_removed', 0):,} unkeyed duplicates**. "
        f"Reconciled **{cleaning_report.get('total_nulls_imputed', 0):,} missing cells**."
    ))

    # 3. Primary Driver
    driver_box = rag_brief.get('driver', (
        "No correlation analysis available."
    ))

    # 4. Behavioral Segmentation
    seg_box = rag_brief.get('segmentation', (
        "Unsupervised K-Means behavioral clustering partitioned records into distinct cohorts."
    ))

    # 5. Outlier Flag
    outlier_box = rag_brief.get('outlier', (
        "Isolation Forest recursive tree partitioning isolated anomalous records."
    ))

    # 6. Strategic Guidance
    strategy_box = rag_brief.get('strategy', (
        "Strategic action levers grounded in multi-variate telemetry."
    ))

    return {
        'main_narrative': main_narrative,
        'ingestion': ingestion_box,
        'driver': driver_box,
        'segmentation': seg_box,
        'outlier': outlier_box,
        'strategy': strategy_box,
        'retrieved_citations': rag_brief.get('retrieved_citations', []),
        'total_knowledge_chunks': rag_brief.get('total_knowledge_chunks', len(rag_engine.chunks))
    }

_LOGO_MARK_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo-mark.svg"


def _logo_mark(size: int = 28) -> str:
    """The logo mark as inline SVG, so the dossier stays a single self-contained file."""
    try:
        svg = _LOGO_MARK_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""
    return svg.replace('width="64" height="64"', f'width="{size}" height="{size}"', 1)


# Series colours match utils/theme.py so segments look the same in the app and the dossier
_SERIES = ["#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647"]


def _md(text) -> str:
    """Escapes text, then turns **bold** and `code` into HTML."""
    text = escape(str(text), quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def _tone(score_str) -> tuple:
    """(label, css tone) for a hygiene score such as '98.3%'."""
    try:
        score = float(str(score_str).rstrip('%'))
    except ValueError:
        return "Unrated", "neutral", 0.0
    if score >= 95:
        return "Excellent", "good", score
    if score >= 85:
        return "Good", "accent", score
    return "Needs attention", "warning", score


_DOSSIER_CSS = """
:root {
  --bg: #F6F7F9; --surface: #FFFFFF; --surface-2: #F9FAFB;
  --border: #E6E8EC; --ink: #0F172A; --ink-2: #475569; --ink-3: #94A3B8;
  --accent: #4F46E5; --accent-soft: #EEF2FF; --accent-ink: #3730A3;
  --good: #0AAC23; --good-ink: #006C10; --good-soft: #ECFDF3;
  --critical: #DC3C3D; --critical-ink: #B42318; --critical-soft: #FEF2F2;
  --warning: #FBB315; --warning-ink: #8A5A00; --warning-soft: #FFF8E6;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  font-size: 14px; line-height: 1.6; -webkit-font-smoothing: antialiased;
}
code, .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
code { background: var(--surface-2); border: 1px solid var(--border); border-radius: 5px; padding: 1px 5px; }
.page { max-width: 1040px; margin: 0 auto; padding: 48px 32px 64px; }

.masthead { display: flex; justify-content: space-between; align-items: flex-start; gap: 24px; flex-wrap: wrap; margin-bottom: 32px; }
.brand { display: flex; align-items: center; gap: 10px; font-size: 13px; font-weight: 600; color: var(--ink-2); margin-bottom: 18px; }
.brand svg { flex-shrink: 0; display: block; }
.brand { color: var(--ink); font-size: 14px; font-weight: 700; letter-spacing: -.01em; }
.brand-ai { color: var(--accent); }
.eyebrow { font-size: 12px; font-weight: 600; color: var(--ink-3); text-transform: uppercase; letter-spacing: .08em; }
h1 { font-size: 30px; line-height: 1.2; letter-spacing: -.03em; margin: 6px 0 8px; }
.dataset { font-size: 15px; color: var(--ink-2); word-break: break-all; }
.meta { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }

.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500; line-height: 1;
  padding: 6px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--surface); color: var(--ink-2);
  white-space: nowrap; font-variant-numeric: tabular-nums; }
.chip b { color: var(--ink); font-weight: 600; }
.chip .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ink-3); }
.chip.good { background: var(--good-soft); border-color: #C9F2D4; color: var(--good-ink); } .chip.good .dot { background: var(--good); }
.chip.accent { background: var(--accent-soft); border-color: #E0E7FF; color: var(--accent-ink); } .chip.accent .dot { background: var(--accent); }
.chip.warning { background: var(--warning-soft); border-color: #FDE7B0; color: var(--warning-ink); } .chip.warning .dot { background: var(--warning); }
.chip.critical { background: var(--critical-soft); border-color: #FBD5D5; color: var(--critical-ink); } .chip.critical .dot { background: var(--critical); }

.health { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; min-width: 240px; }
.health-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; font-size: 13px; color: var(--ink-2); font-weight: 500; }
.meter { height: 6px; border-radius: 999px; background: #EEF0F3; overflow: hidden; margin: 12px 0 8px; }
.meter span { display: block; height: 100%; border-radius: 999px; background: var(--accent); }
.meter.good span { background: var(--good); } .meter.warning span { background: var(--warning); }
.health-value { font-size: 28px; font-weight: 700; letter-spacing: -.03em; }

.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 36px; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
.kpi-label { font-size: 13px; color: var(--ink-2); font-weight: 500; }
.kpi-value { font-size: 26px; font-weight: 700; letter-spacing: -.03em; margin-top: 6px; font-variant-numeric: tabular-nums; }
.kpi-value small { font-size: 13px; font-weight: 500; color: var(--ink-3); margin-left: 4px; letter-spacing: 0; }
.kpi-note { font-size: 12.5px; color: var(--ink-2); margin-top: 8px; }

section { margin-bottom: 36px; break-inside: avoid-page; }
h2 { font-size: 18px; letter-spacing: -.02em; margin: 0 0 4px; }
.section-sub { font-size: 13px; color: var(--ink-2); margin: 0 0 16px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px 22px; }

.brief { position: relative; overflow: hidden; }
.brief::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: linear-gradient(90deg, #6366F1, #8B5CF6, #06B6D4); }
.brief-text { font-size: 15px; line-height: 1.7; color: #1E293B; margin: 4px 0 18px; }
.brief-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.brief-item { background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
.brief-item-label { display: flex; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 600; margin-bottom: 6px; }
.brief-item-text { font-size: 13px; color: var(--ink-2); line-height: 1.6; }
.sw { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }

table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
th { text-align: left; font-weight: 600; font-size: 12px; color: var(--ink-2); background: var(--surface-2);
  padding: 10px 14px; border-bottom: 1px solid var(--border); }
td { padding: 10px 14px; border-bottom: 1px solid var(--border); vertical-align: top; }
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.status-ok { color: var(--good-ink); } .status-warn { color: var(--warning-ink); }

.two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.seg { display: flex; gap: 12px; align-items: flex-start; padding: 12px 0; border-bottom: 1px solid var(--border); }
.seg:last-child { border-bottom: none; padding-bottom: 0; } .seg:first-child { padding-top: 0; }
.seg .sw { margin-top: 7px; }
.seg-main { flex: 1; min-width: 0; }
.seg-title { font-weight: 600; font-size: 13.5px; }
.seg-meta { font-size: 12px; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.bar { height: 6px; border-radius: 999px; background: #EEF0F3; margin-top: 8px; overflow: hidden; }
.bar span { display: block; height: 100%; border-radius: 999px; }
.pair { display: flex; justify-content: space-between; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 13px; }
.pair:last-child { border-bottom: none; padding-bottom: 0; } .pair:first-child { padding-top: 0; }
.pair-val { font-weight: 500; white-space: nowrap; }

.steps { list-style: none; margin: 0; padding: 0; }
.step { display: flex; justify-content: space-between; align-items: center; gap: 16px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; margin-bottom: 8px; break-inside: avoid; }
.step-main { display: flex; align-items: center; gap: 14px; min-width: 0; }
.step-num { width: 30px; height: 30px; border-radius: 9px; background: var(--accent-soft); color: var(--accent-ink);
  font-weight: 700; font-size: 13px; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }
.step-title { font-weight: 600; font-size: 13.5px; }
.step-desc { font-size: 12.5px; color: var(--ink-2); }
.step-side { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
.latency { color: var(--ink-3); }

footer { margin-top: 48px; padding-top: 16px; border-top: 1px solid var(--border); font-size: 12px; color: var(--ink-3);
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; }

@media (max-width: 760px) {
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .brief-grid, .two-col { grid-template-columns: 1fr; }
  .page { padding: 32px 18px 48px; }
}
@media print {
  @page { margin: 14mm; }
  body { background: #fff; font-size: 12px; }
  .page { padding: 0; max-width: none; }
  .kpi, .card, .health, table, .step { box-shadow: none; }
  .kpis { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
  .brief-grid, .two-col { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
}
"""


def generate_html_dossier(
    df: pd.DataFrame,
    col_types: dict,
    cleaning_report: dict,
    ml_results: dict,
    executive_brief: dict,
    dataset_name: str = ""
) -> str:
    """Generates a standalone, print-friendly HTML dossier for offline sharing."""
    n_rows, n_cols = cleaning_report['final_shape']
    raw_rows = cleaning_report.get('initial_shape', (n_rows, n_cols))[0] or n_rows
    generated_at = datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')
    health_label, health_tone, health_score = _tone(cleaning_report.get('hygiene_score', 'N/A'))

    def chip(text, tone="neutral", dot=True):
        return f"<span class='chip {tone}'>{'<span class=dot></span>' if dot else ''}<span>{text}</span></span>"

    # --- KPIs
    n_num = len(col_types.get('numeric', []))
    n_cat = len(col_types.get('categorical', []))
    n_date = len(col_types.get('date', []))
    outliers = ml_results.get('outliers') or {}
    out_cnt = outliers.get('count', 0)
    out_pct = outliers.get('percentage', 0.0)
    dups = cleaning_report.get('duplicates_removed', 0)
    kpis = [
        ("Clean rows", f"{n_rows:,}", "", f"{n_rows / raw_rows * 100:.1f}% of {raw_rows:,} raw rows kept"),
        ("Columns", f"{n_cols}", "", f"{n_num} numeric · {n_cat} categorical · {n_date} date"),
        ("Cells filled in", f"{cleaning_report.get('total_nulls_imputed', 0):,}", "",
         f"{dups:,} duplicate{'s' if dups != 1 else ''} removed"),
        ("Outliers", f"{out_cnt:,}", "row" if out_cnt == 1 else "rows", f"{out_pct:.1f}% of rows flagged"),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}{f'<small>{unit}</small>' if unit else ''}</div>"
        f"<div class='kpi-note'>{note}</div></div>"
        for label, value, unit, note in kpis
    )

    # --- Brief
    brief_items = [
        ("Ingestion & speed", executive_brief.get('ingestion', ''), _SERIES[0]),
        ("Main driver", executive_brief.get('driver', ''), _SERIES[2]),
        ("Segments", executive_brief.get('segmentation', ''), _SERIES[6]),
        ("Outlier risk", executive_brief.get('outlier', ''), _SERIES[1]),
    ]
    brief_grid = "".join(
        f"<div class='brief-item'><div class='brief-item-label'><span class='sw' style='background:{color}'></span>{label}</div>"
        f"<div class='brief-item-text'>{_md(text)}</div></div>"
        for label, text, color in brief_items if text
    )

    # --- Column overview
    imputed = cleaning_report.get('nulls_imputed', {})
    details = col_types.get('details', {})
    col_rows = []
    for col in df.columns:
        nulls_after = int(df[col].isnull().sum())
        status = ("<span class='status-ok'>✓ Complete</span>" if nulls_after == 0
                  else f"<span class='status-warn'>⚠ {nulls_after:,} missing</span>")
        col_rows.append(
            f"<tr><td><code>{escape(str(col))}</code></td><td>{escape(str(details.get(col, 'general')))}</td>"
            f"<td class='num'>{imputed.get(col, 0):,}</td><td>{status}</td></tr>"
        )
    columns_html = (
        "<table><thead><tr><th>Column</th><th>Detected type</th><th class='num'>Cells filled</th><th>Status</th></tr></thead>"
        f"<tbody>{''.join(col_rows)}</tbody></table>"
    )

    # --- Segments and correlations
    clustering = ml_results.get('clustering') or {}
    personas = clustering.get('persona_titles') or []
    counts = clustering.get('cluster_counts') or {}
    total = max(sum(counts.values()), 1)
    seg_html = "".join(
        f"<div class='seg'><span class='sw' style='background:{_SERIES[i % len(_SERIES)]}'></span><div class='seg-main'>"
        f"<div class='seg-title'>Cluster {i} · {escape(str(title))}</div>"
        f"<div class='seg-meta'>{counts.get(f'Cluster {i}', 0):,} rows · {counts.get(f'Cluster {i}', 0) / total * 100:.1f}%</div>"
        f"<div class='bar'><span style='width:{counts.get(f'Cluster {i}', 0) / total * 100:.1f}%;background:{_SERIES[i % len(_SERIES)]}'></span></div>"
        f"</div></div>"
        for i, title in enumerate(personas)
    )
    pairs = ((ml_results.get('correlation') or {}).get('top_pairs') or [])[:5]
    pairs_html = "".join(
        f"<div class='pair'><span><code>{escape(str(p['col1']))}</code> ↔ <code>{escape(str(p['col2']))}</code></span>"
        f"<span class='pair-val mono'>{p['corr']:+.2f} · {'positive' if p['corr'] > 0 else 'negative'}</span></div>"
        for p in pairs
    )
    ml_cards = []
    if seg_html:
        sub = f"K-means · silhouette {escape(str(clustering.get('silhouette', 'N/A')))}"
        ml_cards.append(f"<div class='card'><h2>Segments</h2><p class='section-sub'>{sub}</p>{seg_html}</div>")
    if pairs_html:
        ml_cards.append(f"<div class='card'><h2>Strongest correlations</h2><p class='section-sub'>Pearson r between numeric columns</p>{pairs_html}</div>")
    ml_html = f"<section><div class='two-col'>{''.join(ml_cards)}</div></section>" if ml_cards else ""

    # --- Pipeline steps
    steps_html = "".join(
        f"<li class='step'><div class='step-main'><span class='step-num'>{step.get('step_num', i + 1)}</span><div>"
        f"<div class='step-title'>{escape(str(step['title']))}</div><div class='step-desc'>{_md(step['desc'])}</div></div></div>"
        f"<div class='step-side'>{chip(escape(str(step.get('badge', 'Done'))), 'good')}<span class='latency mono'>{escape(str(step['latency']))}</span></div></li>"
        for i, step in enumerate(cleaning_report.get('dag_steps', []))
    )

    title_name = escape(dataset_name) if dataset_name else "Dataset"
    dataset_line = f"<div class='dataset'>{escape(dataset_name)}</div>" if dataset_name else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Executive dossier · {title_name}</title>
<style>{_DOSSIER_CSS}</style>
</head>
<body>
<div class="page">
  <header class="masthead">
    <div>
      <div class="brand">{_logo_mark(28)}<span>InsightAnalyst <span class="brand-ai">AI</span></span></div>
      <div class="eyebrow">Executive dossier</div>
      <h1>Data diagnostics report</h1>
      {dataset_line}
      <div class="meta">
        {chip(f"<b>{n_rows:,}</b> rows · <b>{n_cols}</b> columns", dot=False)}
        {chip(f"Generated {generated_at}", dot=False)}
      </div>
    </div>
    <div class="health">
      <div class="health-row"><span>Dataset health</span>{chip(health_label, health_tone)}</div>
      <div class="meter {health_tone}"><span style="width:{max(min(health_score, 100), 0):.0f}%"></span></div>
      <div class="health-value">{escape(str(cleaning_report.get('hygiene_score', 'N/A')))}</div>
    </div>
  </header>

  <div class="kpis">{kpi_html}</div>

  <section>
    <div class="card brief">
      <h2>AI executive brief</h2>
      <p class="brief-text">{_md(executive_brief.get('main_narrative', ''))}</p>
      <div class="brief-grid">{brief_grid}</div>
    </div>
  </section>

  {ml_html}

  <section>
    <h2>Column overview</h2>
    <p class="section-sub">Type detected for each column, cells filled in during cleaning, and what is still missing.</p>
    {columns_html}
  </section>

  <section>
    <h2>Cleaning steps</h2>
    <p class="section-sub">Ran in {escape(str(cleaning_report.get('execution_ms', 'N/A')))}.</p>
    <ol class="steps">{steps_html}</ol>
  </section>

  <footer>
    <span>Generated by InsightAnalyst AI</span>
    <span>{generated_at}</span>
  </footer>
</div>
</body>
</html>
"""
