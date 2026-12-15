import streamlit as st
import pandas as pd
import numpy as np
import os
import time

from utils.type_detector import detect_column_types
from utils.cleaner import detect_and_clean
from utils.batch_processor import process_dataset_in_batches, stream_file_to_disk, safe_read_csv
from utils.rag_engine import DatasetRAGEngine
from utils.ai_assistant import AIAssistantEngine
from utils.ml_engine import run_ml_analysis
from utils.dashboard import (
    plot_numeric_distribution,
    plot_categorical_counts,
    plot_date_trend,
    plot_correlation_heatmap,
    plot_cluster_scatter,
    plot_outlier_scatter,
    plot_custom_user_chart
)
from utils.summarizer import generate_executive_summary, generate_html_dossier
from utils.query_engine import filter_dataset_by_nl
from utils.theme import SERIES
from utils.ui import inject_css, html, chip, md_inline, plural, section_header, subhead, kpi_row, score_tone

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'assets')

st.set_page_config(
    page_title="InsightAnalyst AI",
    page_icon=os.path.join(ASSETS_DIR, "favicon.png"),
    layout="wide",
    # "auto" opens the sidebar on desktop and keeps it closed on phones, where it would cover the page
    initial_sidebar_state="auto"
)

# Styles live in styles/app.css
inject_css()

# ---------------------------------------------------------
# Sidebar Controls & Decluttered Navigation
# ---------------------------------------------------------
# Full logo in the sidebar; the mark alone shows when the sidebar is collapsed
st.logo(os.path.join(ASSETS_DIR, "logo.svg"), icon_image=os.path.join(ASSETS_DIR, "logo-mark.svg"), size="large")
# Anchor for the back-to-top button
html("<div id='ia-top'></div>")
html("<div class='ia-brand-sub'>Data diagnostics · v4.0.0</div>", target=st.sidebar)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), 'sample_data')
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), 'uploaded_datasets')
os.makedirs(UPLOAD_DIR, exist_ok=True)
PERSISTENT_FILE = os.path.join(UPLOAD_DIR, "last_uploaded_dataset.csv")
PERSISTENT_META = os.path.join(UPLOAD_DIR, "last_uploaded_meta.txt")
PERSISTENT_SOURCE = os.path.join(UPLOAD_DIR, "last_source.txt")

# ---------------------------------------------------------
# Caching: Streamlit reruns this whole script on every click. File loading and the analysis
# pipeline are cached on the file's identity (path + modification time + size) and on the
# settings that affect their output, so ordinary clicks reuse earlier results.
# - Loading/merging use st.cache_data (shared across sessions; these functions draw nothing).
# - The pipeline uses a small per-session cache (PIPELINE_CACHE_SIZE results in session_state),
#   because it drives a live progress bar, and Streamlit replays UI calls made inside
#   st.cache_data functions, which breaks the page when a cached result is reused.
#   Cached results are shared by reference across reruns, so code below must not mutate them.
# ---------------------------------------------------------
PIPELINE_CACHE_SIZE = 3

def file_signature(path: str) -> tuple:
    """Changes whenever the file is rewritten, so a stale cache entry is never served."""
    stat = os.stat(path)
    return (stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner=False, max_entries=8)
def load_dataset(path: str, signature: tuple) -> pd.DataFrame:
    lower = path.lower()
    if lower.endswith('.parquet'):
        return pd.read_parquet(path)
    if lower.endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    return safe_read_csv(path)


@st.cache_data(show_spinner=False, max_entries=4)
def merge_uploads(paths: tuple, names: tuple, signatures: tuple) -> dict:
    """Concatenates several uploads into one CSV on disk; returns its path and any parse errors."""
    dfs, errors = [], []
    for f_path, f_name, sig in zip(paths, names, signatures):
        try:
            temp_df = load_dataset(f_path, sig).copy()
            temp_df['_source_file'] = f_name
            dfs.append(temp_df)
        except Exception as ex:
            errors.append(f"Could not parse {f_name}: {ex}")
    if not dfs:
        return {'path': None, 'rows': 0, 'files': 0, 'errors': errors}
    merged = pd.concat(dfs, ignore_index=True)
    combined_path = os.path.join(UPLOAD_DIR, "merged_multi_upload.csv")
    merged.to_csv(combined_path, index=False)
    return {'path': combined_path, 'rows': len(merged), 'files': len(dfs), 'errors': errors}


def run_pipeline(file_path: str, signature: tuple, use_batch: bool, batch_size: int, impute_policy: str,
                 n_clusters: int, contamination: float, progress=None) -> dict:
    """Full analysis pipeline. `progress(pct, text)` is called as each stage starts."""
    report = progress or (lambda pct, text: None)
    start = time.time()

    report(0, "Loading dataset...")
    raw_df = load_dataset(file_path, signature)
    report(10, "Detecting schema & column types...")
    col_types = detect_column_types(raw_df)

    report(30, "Executing defensive cleaning & batch streaming...")
    batch_telemetry = None
    if use_batch:
        def batch_callback(b_idx, total_b, cur_rows, tp, msg):
            pct = min(65, int(30 + (b_idx / max(1, total_b)) * 35))
            report(pct, f"Processing batch {b_idx}/{total_b} ({tp:,.0f} rows/s)...")

        cleaned_df, cleaning_report, batch_telemetry = process_dataset_in_batches(
            file_path, col_types, batch_size=batch_size, progress_callback=batch_callback,
            impute_policy=impute_policy
        )
    else:
        cleaned_df, cleaning_report = detect_and_clean(raw_df, col_types, impute_policy=impute_policy)

    report(70, "Fitting KMeans clusters & anomaly trees...")
    ml_results = run_ml_analysis(cleaned_df, col_types, n_clusters=n_clusters, contamination=contamination)

    report(90, "Indexing semantic knowledge vectors in RAG...")
    rag_engine = DatasetRAGEngine()
    rag_engine.build_knowledge_base(cleaned_df, col_types, cleaning_report, ml_results, batch_telemetry)

    report(100, "Synthesizing grounded executive brief...")
    executive_brief = generate_executive_summary(cleaned_df, col_types, cleaning_report, ml_results, batch_telemetry, rag_engine)

    return {
        'raw_shape': raw_df.shape,
        'col_types': col_types,
        'cleaned_df': cleaned_df,
        'cleaning_report': cleaning_report,
        'batch_telemetry': batch_telemetry,
        'ml_results': ml_results,
        'rag_engine': rag_engine,
        'executive_brief': executive_brief,
        'compute_seconds': time.time() - start,
    }

# Preserve source selection
has_saved_custom = os.path.exists(PERSISTENT_FILE)
saved_source = "Practice Datasets"
if os.path.exists(PERSISTENT_SOURCE):
    try:
        with open(PERSISTENT_SOURCE, 'r', encoding='utf-8') as f:
            saved_source = f.read().strip()
    except Exception:
        pass
elif has_saved_custom:
    saved_source = "Upload Custom File"

if 'data_source_radio' not in st.session_state:
    st.session_state['data_source_radio'] = saved_source if (saved_source == "Upload Custom File" and has_saved_custom) else "Practice Datasets"

def on_source_change():
    new_src = st.session_state.get('data_source_radio', 'Practice Datasets')
    with open(PERSISTENT_SOURCE, 'w', encoding='utf-8') as f:
        f.write(new_src)

html("<div class='ia-side-label'>Data</div>", target=st.sidebar)
data_source = st.sidebar.radio(
    "Data Source:",
    ["Practice Datasets", "Upload Custom File"],
    key="data_source_radio",
    on_change=on_source_change
)

selected_dataset_name= "q4_global_retail_telemetry.csv"
active_file_path = None

if data_source == "Practice Datasets":
    sample_choice = st.sidebar.selectbox(
        "Telemetry Dataset:",
        ["Retail Telemetry (Messy)", "Healthcare Patient Data", "Marketing Performance"]
    )
    if sample_choice == "Retail Telemetry (Messy)":
        active_file_path = os.path.join(SAMPLE_DIR, "sample_sales.csv")
        selected_dataset_name = "q4_global_retail_telemetry.csv"
    elif sample_choice == "Healthcare Patient Data":
        active_file_path = os.path.join(SAMPLE_DIR, "sample_healthcare.csv")
        selected_dataset_name = "patient_clinical_records.csv"
    else:
        active_file_path = os.path.join(SAMPLE_DIR, "sample_marketing.csv")
        selected_dataset_name = "marketing_attribution.csv"
        
    if not os.path.exists(active_file_path):
        active_file_path = None

else:
    uploaded_files = st.sidebar.file_uploader(
        "Upload CSV, Excel, or Parquet (Up to 2GB)",
        type=["csv", "xlsx", "xls", "parquet"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        try:
            saved_paths = []
            file_names = []
            # Only write an upload to disk when it is new or changed, not on every rerun
            saved_uploads = st.session_state.setdefault('saved_uploads', {})
            for u_file in uploaded_files:
                f_name = u_file.name
                safe_name = f"uploaded_{os.path.basename(f_name).replace(' ', '_')}"
                f_path = os.path.join(UPLOAD_DIR, safe_name)
                upload_id = getattr(u_file, 'file_id', None) or f"{f_name}:{u_file.size}"
                if saved_uploads.get(f_path) != upload_id or not os.path.exists(f_path):
                    stream_file_to_disk(u_file, f_path)
                    saved_uploads[f_path] = upload_id
                saved_paths.append(f_path)
                file_names.append(f_name)

            if len(saved_paths) == 1:
                active_file_path = saved_paths[0]
                selected_dataset_name = file_names[0]
            else:
                st.sidebar.markdown(f"**{len(saved_paths)} Files Ingested**")
                multi_action = st.sidebar.radio(
                    "Multi-File Strategy:",
                    ["🔗 Merge & Concatenate All Files", "📄 Select Specific File"],
                    key="multi_file_strategy"
                )

                if multi_action == "🔗 Merge & Concatenate All Files":
                    merge_res = merge_uploads(
                        tuple(saved_paths), tuple(file_names), tuple(file_signature(fp) for fp in saved_paths)
                    )
                    for err in merge_res['errors']:
                        st.sidebar.warning(err)
                    if merge_res['path'] and not os.path.exists(merge_res['path']):
                        # The merged file was removed since it was cached: rebuild it
                        merge_uploads.clear()
                        merge_res = merge_uploads(
                            tuple(saved_paths), tuple(file_names), tuple(file_signature(fp) for fp in saved_paths)
                        )
                    if merge_res['path']:
                        active_file_path = merge_res['path']
                        selected_dataset_name = f"Merged ({merge_res['files']} files: {', '.join(file_names[:2])}{'...' if len(file_names) > 2 else ''})"
                        st.sidebar.success(f"Merged {merge_res['files']} files into {merge_res['rows']:,} rows!")
                else:
                    chosen_idx = st.sidebar.selectbox("Active File:", range(len(file_names)), format_func=lambda i: file_names[i])
                    active_file_path = saved_paths[chosen_idx]
                    selected_dataset_name = file_names[chosen_idx]

            if active_file_path:
                # Save a copy for the next session, only when the active dataset has changed
                persist_key = (active_file_path, file_signature(active_file_path), selected_dataset_name)
                if st.session_state.get('persisted_dataset_key') != persist_key or not os.path.exists(PERSISTENT_FILE):
                    load_dataset(active_file_path, persist_key[1]).to_csv(PERSISTENT_FILE, index=False)
                    with open(PERSISTENT_META, 'w', encoding='utf-8') as f:
                        f.write(selected_dataset_name)
                    with open(PERSISTENT_SOURCE, 'w', encoding='utf-8') as f:
                        f.write("Upload Custom File")
                    st.session_state['persisted_dataset_key'] = persist_key
        except Exception as e:
            st.sidebar.error(f"Error reading upload: {e}")
    else:
        if os.path.exists(PERSISTENT_FILE):
            try:
                active_file_path = PERSISTENT_FILE
                if os.path.exists(PERSISTENT_META):
                    with open(PERSISTENT_META, 'r', encoding='utf-8') as f:
                        selected_dataset_name = f.read().strip()
                else:
                    selected_dataset_name = "uploaded_custom_dataset.csv"
                st.sidebar.info(f"Restored: `{selected_dataset_name}`")
            except Exception:
                pass
                
    if os.path.exists(PERSISTENT_FILE):
        def clear_saved_custom():
            # Runs as a callback, before widgets are rebuilt, so the radio's state may be changed here
            for path in [PERSISTENT_FILE, PERSISTENT_META, PERSISTENT_SOURCE]:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError as ex:
                    st.session_state['clear_saved_error'] = f"Could not delete {os.path.basename(path)}: {ex}"
            st.session_state['data_source_radio'] = "Practice Datasets"

        st.sidebar.button("Clear Saved Custom Dataset", key="clear_saved_custom_btn", on_click=clear_saved_custom)

if st.session_state.get('clear_saved_error'):
    st.sidebar.error(st.session_state.pop('clear_saved_error'))

# Clean Collapsible Settings
html("<div class='ia-side-label'>Settings</div>", target=st.sidebar)
with st.sidebar.expander("Pipeline & Batch Settings", expanded=False):
    ingestion_mode = st.selectbox(
        "Ingestion Pipeline:",
        ["High-Throughput Batch Stream (2GB Ready)", "Standard In-Memory Engine"]
    )
    batch_size_choice = 50000
    if "Batch Stream" in ingestion_mode:
        batch_size_choice = st.select_slider(
            "Batch Chunk Size",
            options=[10000, 25000, 50000, 100000, 250000],
            value=50000
        )
    impute_policy = st.selectbox("Impute Policy", ["Median / Mode Imputation", "Mean Imputation", "Drop Incomplete Rows"])
    n_clusters_input = st.slider("Cluster Nodes (k)", min_value=2, max_value=6, value=4)
    contamination_input = st.slider("Contamination Alpha", min_value=0.01, max_value=0.15, value=0.05, step=0.01)

with st.sidebar.expander("AI Assistant API Key (Optional)", expanded=False):
    custom_gemini_key = st.text_input("Gemini API Key:", type="password", placeholder="AIzaSy...", help="Optional: Enables Gemini reasoning or leave blank for local offline engine.")

if not active_file_path or not os.path.exists(active_file_path):
    st.info("Please select a dataset or upload a file from the sidebar to begin analysis.")
    st.stop()

# ---------------------------------------------------------
# Run Pipeline Execution with Smooth Progress Indicator
# ---------------------------------------------------------
pipeline_key = (
    active_file_path, file_signature(active_file_path),
    "Batch Stream" in ingestion_mode, batch_size_choice, impute_policy,
    n_clusters_input, contamination_input,
)
pipeline_cache = st.session_state.setdefault('pipeline_cache', {})
pipeline = pipeline_cache.pop(pipeline_key, None)
pipeline_was_cached = pipeline is not None
if pipeline is None:
    progress_box = st.empty()
    try:
        with progress_box.container():
            p_bar = st.progress(0, text="Preparing analysis...")
            pipeline = run_pipeline(*pipeline_key, progress=lambda pct, text: p_bar.progress(pct, text=text))
    except Exception as pipeline_err:
        progress_box.empty()
        st.error(f"Could not analyze `{selected_dataset_name}`: {pipeline_err}")
        st.stop()
    progress_box.empty()
# Most recently used last; drop the oldest beyond the limit
pipeline_cache[pipeline_key] = pipeline
while len(pipeline_cache) > PIPELINE_CACHE_SIZE:
    pipeline_cache.pop(next(iter(pipeline_cache)))

col_types = pipeline['col_types']
cleaned_df = pipeline['cleaned_df']
cleaning_report = pipeline['cleaning_report']
batch_telemetry = pipeline['batch_telemetry']
ml_results = pipeline['ml_results']
rag_engine = pipeline['rag_engine']
executive_brief = pipeline['executive_brief']
pipe_latency = f"{pipeline['compute_seconds']:.2f}s" + (" (cached)" if pipeline_was_cached else "")

raw_rows_count, raw_cols_count = pipeline['raw_shape']
html(f"""
<div class='ia-side-dataset'>
    <div class='ia-eyebrow' style='margin:0 0 6px;'>Active dataset</div>
    <div class='ia-side-dataset-name'>{selected_dataset_name}</div>
    <div class='ia-side-dataset-meta'>{raw_rows_count:,} rows · {raw_cols_count} columns (raw)</div>
</div>""", target=st.sidebar)

ai_assistant = AIAssistantEngine(
    cleaned_df, col_types, rag_engine, api_key=custom_gemini_key,
    cleaning_report=cleaning_report, ml_results=ml_results, contamination=contamination_input
)

def hygiene_label(score_str: str) -> str:
    try:
        score = float(str(score_str).rstrip('%'))
    except ValueError:
        return "Unrated"
    if score >= 95:
        return "Excellent"
    if score >= 85:
        return "Good"
    return "Needs Attention"

health_label = hygiene_label(cleaning_report['hygiene_score'])
raw_rows = cleaning_report['initial_shape'][0]
retained_pct = (cleaning_report['final_shape'][0] / raw_rows * 100.0) if raw_rows else 100.0

# ---------------------------------------------------------
# Top bar: dataset title and run status
# ---------------------------------------------------------
try:
    health_score = float(str(cleaning_report['hygiene_score']).rstrip('%'))
except ValueError:
    health_score = 0.0
health_tone = score_tone(health_score)

stream_chip = (chip(f"Batch stream · <b>{plural(batch_telemetry['batch_count'], 'chunk')}</b>", "accent")
               if batch_telemetry else chip("Direct stream", "accent"))
html(f"""
<div class='ia-topbar'>
    <div>
        <div class='ia-topbar-eyebrow'>Analyzing</div>
        <div class='ia-topbar-title'>{selected_dataset_name}</div>
    </div>
    <div class='ia-topbar-meta'>
        {chip(f"<b>{len(cleaned_df):,}</b> rows · <b>{len(cleaned_df.columns)}</b> columns", dot=False)}
        {stream_chip}
        {chip(f"Health <b>{cleaning_report['hygiene_score']}</b>", health_tone)}
        {chip(f"Computed in <b>{pipe_latency}</b>", dot=False)}
    </div>
</div>""")

# The filter box lives in the Visual Dashboard tab, but its value is applied here, before any tab is
# drawn, so every tab (including the Data Audit downloads) sees the same filtered rows.
filter_result = filter_dataset_by_nl(cleaned_df, col_types, st.session_state.get('nl_filter_query_input', ''))
display_df = filter_result['filtered_df']
filter_active = bool(filter_result['applied_rules'])

# Main Dashboard Navigation Tabs
# A key keeps the open tab across reruns (e.g. after a chat message)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    ":material/insights: Executive Summary",
    ":material/cleaning_services: Data Audit & Cleaning",
    ":material/bar_chart: Visual Dashboard",
    ":material/hub: Machine Learning",
    ":material/forum: Assistant"
], key="main_tabs", on_change="rerun")

# =========================================================
# TAB 1: EXECUTIVE SUMMARY (RAG GROUNDED)
# =========================================================
with tab1:
    health_card = f"""
    <div class='ia-health'>
        <div class='ia-health-row'>
            <span class='ia-health-label'>Dataset health</span>
            {chip(health_label, health_tone)}
        </div>
        <div class='ia-meter ia-meter--{health_tone}'><span style='width:{max(min(health_score, 100), 0):.0f}%'></span></div>
        <div class='ia-health-value'>{cleaning_report['hygiene_score']}</div>
    </div>"""
    section_header(
        "Executive summary",
        f"Automated diagnosis of {len(cleaned_df):,} rows, grounded in {len(rag_engine.chunks)} indexed knowledge chunks.",
        health_card
    )

    # 4 Key Metrics
    n_num = len(col_types.get('numeric', []))
    n_cat = len(col_types.get('categorical', []))
    n_date = len(col_types.get('date', []))
    out_cnt = ml_results['outliers']['count'] if ml_results.get('outliers') else 0
    out_pct = ml_results['outliers']['percentage'] if ml_results.get('outliers') else 0.0
    kpi_row([
        dict(label="Clean rows", value=f"{cleaning_report['final_shape'][0]:,}",
             note=f"{retained_pct:.1f}% of raw rows kept", tone="good"),
        dict(label="Columns profiled", value=len(cleaned_df.columns),
             note=f"{n_num} numeric · {n_cat} categorical · {n_date} date"),
        dict(label="Hygiene score", value=cleaning_report['hygiene_score'],
             note=f"{cleaning_report['total_nulls_imputed']:,} cells filled in", tone=health_tone),
        dict(label="Outliers", value=f"{out_cnt:,}", unit="row" if out_cnt == 1 else "rows",
             note=f"{out_pct:.1f}% of rows flagged", tone="critical" if out_cnt else "good"),
    ])

    # AI Executive Brief Card (RAG-backed)
    brief_items = [
        ("Ingestion & speed", executive_brief['ingestion'], SERIES[0]),
        ("Main driver", executive_brief['driver'], SERIES[2]),
        ("Segments", executive_brief['segmentation'], SERIES[6]),
        ("Outlier risk", executive_brief['outlier'], SERIES[1]),
    ]
    brief_grid = "".join(
        f"<div class='ia-brief-item'><div class='ia-brief-item-label'><span class='ia-dot' style='background:{color}'></span>{label}</div>"
        f"<div class='ia-brief-item-text'>{md_inline(text)}</div></div>"
        for label, text, color in brief_items
    )
    html(f"""
    <div class='ia-brief'>
        <div class='ia-brief-head'>
            <div class='ia-brief-title'><span class='ia-spark'>✦</span>AI executive brief</div>
            {chip(f"{len(rag_engine.chunks)} knowledge chunks", "accent")}
        </div>
        <p class='ia-brief-text'>{md_inline(executive_brief['main_narrative'])}</p>
        <div class='ia-brief-grid'>{brief_grid}</div>
    </div>""")

    st.write("")
    with st.container(horizontal=True):
        html_dossier_bytes = generate_html_dossier(cleaned_df, col_types, cleaning_report, ml_results, executive_brief, dataset_name=selected_dataset_name).encode('utf-8')
        st.download_button(
            label="Download executive dossier (HTML)",
            data=html_dossier_bytes,
            file_name=f"Executive_Dossier_{selected_dataset_name}.html",
            mime="text/html",
            key="download_dossier_top",
            type="primary",
            icon=":material/download:"
        )

    st.write("")
    # RAG Vector Inspector
    with st.expander(f"Knowledge base · {len(rag_engine.chunks)} indexed chunks", icon=":material/database:", expanded=False):
        for chunk in rag_engine.chunks:
            html(f"""
            <div class='ia-chunk'>
                <div class='ia-chunk-head'>
                    <div class='ia-chunk-title'><span class='ia-chunk-id'>{chunk.chunk_id}</span>{chunk.title}</div>
                    {chip(chunk.category, dot=False)}
                </div>
                <p class='ia-chunk-text'>{md_inline(chunk.content)}</p>
            </div>""")

# =========================================================
# TAB 2: DATA AUDIT & BATCH TELEMETRY
# =========================================================
with tab2:
    section_header(
        "Data audit & cleaning",
        "Duplicate removal, missing-value handling, text cleanup and date parsing.",
        chip(f"Ran in <b>{cleaning_report['execution_ms']}</b>", dot=False)
    )

    drop_mode = impute_policy == 'Drop Incomplete Rows'
    kpi_row([
        dict(label="Rows after cleaning", value=f"{cleaning_report['final_shape'][0]:,}",
             unit=f"/ {cleaning_report['initial_shape'][0]:,}",
             note=f"{plural(cleaning_report['duplicates_removed'], 'duplicate')} dropped",
             tone="critical" if cleaning_report['duplicates_removed'] else "good"),
        dict(label="Rows dropped" if drop_mode else "Cells filled in",
             value=f"{(cleaning_report.get('rows_dropped_incomplete', 0) if drop_mode else cleaning_report['total_nulls_imputed']):,}",
             unit="rows" if drop_mode else "cells", note=impute_policy),
        dict(label="Text values cleaned", value=f"{cleaning_report['string_tokens_sanitized']:,}",
             note="Trimmed and title-cased"),
        dict(label="Date columns parsed", value=len(cleaning_report['dates_converted']),
             unit="column" if len(cleaning_report['dates_converted']) == 1 else "columns", note="Converted to UTC datetime"),
    ])

    # Batch Telemetry Cards (If active)
    if batch_telemetry:
        subhead("Batch stream")
        kpi_row([
            dict(label="Chunks", value=batch_telemetry['batch_count'],
                 note=f"{batch_telemetry['batch_size']:,} rows per chunk"),
            dict(label="Throughput", value=f"{batch_telemetry['avg_throughput_rows_sec']:,.0f}", unit="rows/s",
                 note=f"{batch_telemetry['throughput_mb_sec']:.2f} MB/s"),
            dict(label="File size", value=f"{batch_telemetry['file_size_mb']:.2f}", unit="MB",
                 note="Read in memory-safe chunks"),
            dict(label="Parquet cache", value="Saved" if batch_telemetry.get('cached_parquet_path') else "Not saved",
                 note="Snappy compression"),
        ])

    st.write("")
    # Sub-tabs for Audit Views
    audit_subtab1, audit_subtab2, audit_subtab3 = st.tabs([
        "Column breakdown",
        "Pipeline steps",
        "Preview & export"
    ])

    with audit_subtab1:
        cleaning_audit_rows = []
        imputed_dict = cleaning_report.get('nulls_imputed', {})
        for col in cleaned_df.columns:
            post_clean_nulls = int(cleaned_df[col].isnull().sum())
            inferred_t = col_types.get('details', {}).get(col, 'general')
            imputed_cnt = imputed_dict.get(col, 0)
            if col in col_types.get('numeric', []):
                if impute_policy == "Drop Incomplete Rows":
                    strategy_desc = "Incomplete rows dropped"
                elif imputed_cnt > 0:
                    strategy_desc = "Mean Imputation" if impute_policy == "Mean Imputation" else "Median Imputation"
                else:
                    strategy_desc = "Continuous Validation"
            elif col in col_types.get('categorical', []):
                if impute_policy == "Drop Incomplete Rows":
                    strategy_desc = "Incomplete rows dropped"
                else:
                    strategy_desc = "Mode Imputation" if imputed_cnt > 0 else "Discrete Grouping"
            elif col in col_types.get('date', []):
                strategy_desc = "Coerced to datetime64[ns] UTC"
            elif col in col_types.get('id_high_cardinality', []):
                strategy_desc = "Key Preservation & Whitespace Strip"
            else:
                strategy_desc = "String Sanitization & TitleCase"

            cleaning_audit_rows.append({
                "Column": col,
                "Detected type": inferred_t,
                "Cells filled": imputed_cnt,
                "Strategy": strategy_desc,
                "Nulls after": post_clean_nulls,
                "Status": "✓ No nulls" if post_clean_nulls == 0 else f"⚠ {post_clean_nulls:,} nulls remain"
            })
        st.dataframe(pd.DataFrame(cleaning_audit_rows), width="stretch", hide_index=True)

    with audit_subtab2:
        steps_html = "".join(f"""
            <div class='ia-step'>
                <div class='ia-step-main'>
                    <div class='ia-step-num'>{step['step_num']}</div>
                    <div>
                        <div class='ia-step-title'>{step['title']} {chip(step['tag'], dot=False)}</div>
                        <div class='ia-step-desc'>{step['desc']}</div>
                    </div>
                </div>
                <div class='ia-step-side'>
                    {chip(step['badge'], 'good')}
                    <span class='ia-step-latency'>{step['latency']}</span>
                </div>
            </div>""" for step in cleaning_report['dag_steps'])
        html(f"<div class='ia-steps'>{steps_html}</div>")

    with audit_subtab3:
        if filter_active:
            st.info(f"Natural-language filter active (set in the Visual Dashboard tab): {filter_result['summary']}", icon=":material/filter_alt:")
        export_kind = "filtered" if filter_active else "cleaned"
        export_prefix = "filtered" if filter_active else "cleaned"
        export_base = os.path.splitext(selected_dataset_name)[0]
        st.dataframe(display_df.head(25), width="stretch")
        # Export bytes are rebuilt only when the data, settings or filter change, not on every click
        export_key = (pipeline_key, filter_result['query'] if filter_active else "")
        export_cache = st.session_state.get('export_cache')
        if not export_cache or export_cache['key'] != export_key:
            try:
                parquet_bytes = display_df.to_parquet(index=False)
            except Exception:
                parquet_bytes = None
            export_cache = {
                'key': export_key,
                'csv': display_df.to_csv(index=False).encode('utf-8'),
                'parquet': parquet_bytes,
            }
            st.session_state['export_cache'] = export_cache
        csv_data = export_cache['csv']
        parquet_data = export_cache['parquet']

        with st.container(horizontal=True):
            st.download_button(
                label=f"Download {export_kind} CSV",
                data=csv_data,
                file_name=f"{export_prefix}_{export_base}.csv",
                mime="text/csv",
                key="dl_cleaned_csv_btn",
                type="primary",
                icon=":material/download:"
            )
            if parquet_data is not None:
                st.download_button(
                    label=f"Download {export_kind} Parquet",
                    data=parquet_data,
                    file_name=f"{export_prefix}_{export_base}.parquet",
                    mime="application/octet-stream",
                    key="dl_cleaned_parquet_btn",
                    icon=":material/download:"
                )

# =========================================================
# TAB 3: AUTO VISUAL DASHBOARD
# =========================================================
with tab3:
    section_header("Visual dashboard", "Charts built automatically from the active dataset. Filter it in plain English.")

    # ---------------------------------------------------------
    # Natural-Language Live Data Filter Search Bar Inside Tab 3
    # ---------------------------------------------------------
    with st.container(key="nl_search"):
        st.text_input(
            "Filter dataset with natural language:",
            key="nl_filter_query_input",
            placeholder="Try 'West region', 'orders above 5000', 'female patients' or 'discount > 0.1'",
            label_visibility="collapsed",
            icon=":material/search:"
        )

    if filter_active:
        html(f"""
        <div class='ia-banner'>
            <div><b>Filter active</b>{md_inline(filter_result['summary'])}</div>
            {chip(f"<b>{filter_result['filtered_count']:,}</b> of {filter_result['original_count']:,} rows · {filter_result['percentage']}%", 'accent')}
        </div>""")
    else:
        st.write("")

    # ---------------------------------------------------------
    # Custom Interactive Visual Explorer Sandbox (Between Query & Charts)
    # ---------------------------------------------------------
    with st.expander("Build your own chart", icon=":material/tune:", expanded=False):
        all_columns = list(display_df.columns)
        numeric_columns = col_types.get('numeric', [])

        sb_r1_c1, sb_r1_c2, sb_r1_c3 = st.columns(3)
        with sb_r1_c1:
            custom_chart_type = st.selectbox("Chart type", [
                "Scatter Plot", "Bar Chart (Aggregated)", "Line Chart",
                "Box Plot", "Violin Plot", "Histogram", "Pie / Donut Chart", "3D Scatter Plot"
            ], key="custom_chart_type")
        with sb_r1_c2:
            custom_x = st.selectbox("X axis", all_columns, index=0, key="custom_x")
        with sb_r1_c3:
            y_options = ["None"] + all_columns
            default_y_idx = y_options.index(numeric_columns[0]) if numeric_columns and numeric_columns[0] in y_options else 0
            custom_y = st.selectbox("Y axis", y_options, index=default_y_idx, key="custom_y")

        sb_r2_c1, sb_r2_c2 = st.columns(2)
        with sb_r2_c1:
            color_options = ["None"] + list(col_types.get('categorical', [])) + list(col_types.get('numeric', []))
            custom_color = st.selectbox("Colour / group by", color_options, index=0, key="custom_color")
        with sb_r2_c2:
            custom_agg = st.selectbox("Aggregation", ["Mean", "Sum", "Count", "Median"], key="custom_agg")

        z_param = None
        if custom_chart_type == "3D Scatter Plot":
            z_param = st.selectbox("Z axis (3D)", numeric_columns if numeric_columns else all_columns, key="custom_z")

        try:
            fig_custom = plot_custom_user_chart(display_df, custom_chart_type, custom_x, custom_y, custom_color, custom_agg, z_param)
            st.plotly_chart(fig_custom, key="custom_sandbox_chart", width="stretch", theme=None)
        except Exception as chart_err:
            st.warning(f"This column combination can't be drawn as a {custom_chart_type}: {chart_err}")

    st.write("")

    # ---------------------------------------------------------
    # Dynamic Visual Charts Grid
    # ---------------------------------------------------------
    col_chart1, col_chart2 = st.columns(2, gap="medium")
    with col_chart1:
        if col_types['numeric']:
            fig_num = plot_numeric_distribution(display_df, col_types['numeric'][0])
            st.plotly_chart(fig_num, key="tab3_num_dist", width="stretch", theme=None)
    with col_chart2:
        if col_types['categorical']:
            fig_cat = plot_categorical_counts(display_df, col_types['categorical'][0])
            st.plotly_chart(fig_cat, key="tab3_cat_counts", width="stretch", theme=None)

    col_chart3, col_chart4 = st.columns(2, gap="medium")
    with col_chart3:
        if col_types['date']:
            num_target = col_types['numeric'][0] if col_types['numeric'] else None
            fig_date = plot_date_trend(display_df, col_types['date'][0], num_target)
            st.plotly_chart(fig_date, key="tab3_date_trend", width="stretch", theme=None)
        elif len(col_types['numeric']) >= 2:
            fig_num2 = plot_numeric_distribution(display_df, col_types['numeric'][1])
            st.plotly_chart(fig_num2, key="tab3_num_dist2", width="stretch", theme=None)
    with col_chart4:
        if ml_results.get('correlation') and ml_results['correlation'].get('matrix') is not None:
            fig_corr = plot_correlation_heatmap(ml_results['correlation']['matrix'])
            st.plotly_chart(fig_corr, key="tab3_corr_heatmap", width="stretch", theme=None)

# =========================================================
# TAB 4: MACHINE LEARNING INSIGHTS
# =========================================================
with tab4:
    sampling_chip = chip(f"Sampled <b>{ml_results.get('sample_size', 0):,}</b> rows", 'warning') if ml_results.get('is_sampled') else ""
    section_header(
        "Machine learning",
        "Clustering, anomaly detection and correlations, found without labels.",
        sampling_chip + " " + chip(f"Ran in <b>{ml_results['execution_ms']}</b>", dot=False)
    )

    n_num = len(col_types.get('numeric', []))
    clust_info = ml_results.get('clustering')
    out_info = ml_results.get('outliers')
    out_cnt = out_info['count'] if out_info else 0
    out_pct = out_info['percentage'] if out_info else 0.0
    kpi_row([
        dict(label="Columns", value=len(cleaned_df.columns),
             note=f"{n_num} numeric · {len(cleaned_df.columns) - n_num} encoded"),
        dict(label="Cluster inertia", value=clust_info['inertia'] if clust_info else "N/A",
             note=f"Silhouette {clust_info['silhouette'] if clust_info else 'N/A'}"),
        dict(label="Anomalies", value=f"{out_cnt:,}", unit="row" if out_cnt == 1 else "rows",
             note=f"{out_pct:.2f}% of rows", tone="critical" if out_cnt else "good"),
        dict(label="Explained variance", value=f"{clust_info['explained_variance']:.1f}%" if clust_info else "N/A",
             note="First two PCA dimensions"),
    ])

    st.write("")
    col_ml1, col_ml2 = st.columns(2, gap="medium")
    with col_ml1:
        if ml_results.get('correlation') and ml_results['correlation'].get('matrix') is not None:
            fig_corr_ml = plot_correlation_heatmap(ml_results['correlation']['matrix'])
            st.plotly_chart(fig_corr_ml, key="tab4_corr_heatmap", width="stretch", theme=None)

            if ml_results['correlation'].get('top_pairs'):
                pairs_html = "".join(
                    f"<div class='ia-pair'><span><code>{pair['col1']}</code> ↔ <code>{pair['col2']}</code></span>"
                    f"<span class='ia-pair-val'>{pair['corr']:+.2f} · {'positive' if pair['corr'] > 0 else 'negative'}</span></div>"
                    for pair in ml_results['correlation']['top_pairs'][:3]
                )
                html(f"<div class='ia-card'><div class='ia-eyebrow'>Strongest correlations</div>{pairs_html}</div>")
    with col_ml2:
        if clust_info and clust_info.get('pca_df') is not None:
            fig_pca = plot_cluster_scatter(clust_info['pca_df'])
            st.plotly_chart(fig_pca, key="tab4_pca_scatter", width="stretch", theme=None)

            personas = clust_info['persona_titles']
            cluster_counts = clust_info.get('cluster_counts', {})
            cluster_total = max(sum(cluster_counts.values()), 1)
            html("<div class='ia-eyebrow' style='margin-top:8px;'>Segments</div>")
            p_cols = st.columns(2)
            for i, p_title in enumerate(personas[:4]):
                c_count = cluster_counts.get(f"Cluster {i}", 0)
                with p_cols[i % 2]:
                    html(f"""
                    <div class='ia-persona'>
                        <span class='ia-dot' style='background:{SERIES[i % len(SERIES)]}'></span>
                        <div>
                            <div class='ia-persona-title'>Cluster {i} · {p_title}</div>
                            <div class='ia-persona-meta'>{c_count:,} rows · {c_count / cluster_total * 100:.1f}%</div>
                        </div>
                    </div>""")

# =========================================================
# TAB 5: CONVERSATIONAL AI ASSISTANT
# =========================================================
with tab5:
    engine_chip = chip("Gemini", "good") if custom_gemini_key or os.environ.get("GEMINI_API_KEY") else chip("Offline engine", dot=True)
    section_header(
        "Assistant",
        "Ask about your data in plain English. Get answers, charts, tables and code.",
        engine_chip
    )

    if 'chat_messages' not in st.session_state:
        st.session_state['chat_messages'] = [
            {
                'role': 'assistant',
                'content': f"Hi! I've analyzed **{selected_dataset_name}** ({len(cleaned_df):,} rows, {len(cleaned_df.columns)} columns) and indexed it for search.\n\nAsk me about metrics, data quality, anomalies or segments, request a chart, or ask for Python or SQL code.",
                'chart': None,
                'table': None,
                'code': None
            }
        ]

    # Quick prompt pills
    selected_quick_prompt = None
    quick_prompts = [
        ("Top drivers", "What are the top categories by revenue?", ":material/trending_up:"),
        ("Distribution", "Plot distribution of numeric features", ":material/bar_chart:"),
        ("Outliers", "Explain the anomalies and outlier risks in this dataset", ":material/warning:"),
        ("Strategy", "Provide strategic executive recommendations for this data", ":material/lightbulb:"),
        ("Write SQL", "Generate SQL query to group and aggregate top metrics", ":material/code:"),
    ]
    # A horizontal container wraps the pills onto new lines on narrow screens
    with st.container(key="quick_prompts", horizontal=True, gap="small"):
        for label, prompt, icon in quick_prompts:
            if st.button(label, icon=icon, key=f"qp_{label}"):
                selected_quick_prompt = prompt

    st.write("")

    # Render Conversation History
    for i, msg in enumerate(st.session_state['chat_messages']):
        is_user = msg['role'] == 'user'
        with st.chat_message("user" if is_user else "assistant",
                             avatar=":material/person:" if is_user else ":material/auto_awesome:"):
            st.markdown(msg['content'])
            if msg.get('chart') is not None:
                st.plotly_chart(msg['chart'], width="stretch", key=f"chat_chart_{i}", theme=None)
            if msg.get('table') is not None:
                st.dataframe(msg['table'], width="stretch")
            if msg.get('code'):
                st.code(msg['code'], language="python")

    # Chat Input Box
    chat_input_val = st.chat_input("Ask a question about your data, request a chart or ask for code...")
    prompt_to_run = selected_quick_prompt or chat_input_val

    if prompt_to_run:
        st.session_state['chat_messages'].append({
            'role': 'user',
            'content': prompt_to_run,
            'chart': None,
            'table': None,
            'code': None
        })

        with st.spinner("Analyzing your data..."):
            ai_res = ai_assistant.process_message(prompt_to_run)
            st.session_state['chat_messages'].append({
                'role': 'assistant',
                'content': ai_res['text'],
                'chart': ai_res['chart'],
                'table': ai_res['table'],
                'code': ai_res['code_snippet']
            })
        st.rerun()

    if len(st.session_state['chat_messages']) > 1:
        if st.button("Clear conversation", key="clear_chat_history_btn", icon=":material/delete_sweep:"):
            st.session_state['chat_messages'] = [st.session_state['chat_messages'][0]]
            st.rerun()

# Floating back-to-top button (scrolls smoothly; see styles/app.css)
html("<a class='ia-totop' href='#ia-top' aria-label='Back to top' title='Back to top'>↑</a>")
