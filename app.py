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

# ---------------------------------------------------------
# Page Config & Modern Clean Enterprise Theme Setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="InsightAnalyst AI - Enterprise Data Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enforce Clean Modern Theme Overrides across OS & Browsers
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global Typography & Layout */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
        letter-spacing: -0.01em;
    }
    
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        z-index: 1 !important;
    }
    
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 96% !important;
    }
    
    /* Top Navigation Bar */
    .top-status-bar {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        background: #FFFFFF !important;
        border: 1px solid rgba(226, 232, 240, 0.9) !important;
        border-radius: 12px !important;
        padding: 14px 22px !important;
        margin-bottom: 24px !important;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.03) !important;
    }
    .status-chip-green {
        background: #ECFDF5 !important;
        color: #059669 !important;
        border: 1px solid #A7F3D0 !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        padding: 4px 12px !important;
        border-radius: 20px !important;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }
    .status-chip-blue {
        background: #EFF6FF !important;
        color: #2563EB !important;
        border: 1px solid #BFDBFE !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        padding: 4px 12px !important;
        border-radius: 20px !important;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }
    .version-chip {
        background: #F1F5F9 !important;
        color: #334155 !important;
        font-size: 11px !important;
        font-weight: 700 !important;
        padding: 4px 10px !important;
        border-radius: 6px !important;
        border: 1px solid #E2E8F0 !important;
        margin-right: 8px !important;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    
    /* Clean Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #F1F5F9 !important;
        box-shadow: 2px 0 12px rgba(0, 0, 0, 0.02) !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #0F172A !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
    }
    
    /* Cards & Containers */
    .saas-card {
        background: #FFFFFF !important;
        border: 1px solid rgba(226, 232, 240, 0.8) !important;
        border-radius: 12px !important;
        padding: 20px 22px !important;
        box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.03) !important;
        margin-bottom: 16px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .saas-card:hover {
        border-color: #CBD5E1 !important;
        box-shadow: 0 6px 24px -4px rgba(15, 23, 42, 0.06) !important;
    }
    
    /* KPI Metric Cards */
    .kpi-title {
        font-size: 11.5px;
        font-weight: 700;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A !important;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 12px;
        color: #059669 !important;
        font-weight: 600;
        margin-top: 6px;
    }
    .kpi-sub-red {
        font-size: 12px;
        color: #E11D48 !important;
        font-weight: 600;
        margin-top: 6px;
    }
    
    /* Executive Brief Card */
    .brief-card {
        background: linear-gradient(180deg, #FFFFFF 0%, #FAFCFF 100%) !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 24px 28px !important;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.04) !important;
    }
    .brief-title {
        font-size: 17px;
        font-weight: 800;
        color: #0F172A !important;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .brief-sub-box {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 16px 18px !important;
        font-size: 13px !important;
        line-height: 1.6 !important;
        color: #334155 !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02) !important;
    }

    /* RAG Chunk Card */
    .rag-chunk-card {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-left: 4px solid #0284C7 !important;
        border-radius: 8px !important;
        padding: 14px 18px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.02) !important;
    }

    /* Chat Message Bubbles */
    .chat-user-msg {
        background: #0284C7 !important;
        color: #FFFFFF !important;
        border-radius: 14px 14px 2px 14px !important;
        padding: 14px 18px !important;
        margin: 10px 0 10px auto !important;
        max-width: 80% !important;
        box-shadow: 0 2px 8px rgba(2, 132, 199, 0.2) !important;
        font-size: 14px !important;
        line-height: 1.5 !important;
    }
    .chat-assistant-msg {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        color: #0F172A !important;
        border-radius: 14px 14px 14px 2px !important;
        padding: 18px 22px !important;
        margin: 10px auto 10px 0 !important;
        max-width: 92% !important;
        box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.04) !important;
        font-size: 14px !important;
        line-height: 1.6 !important;
    }

    /* Modern Tabs Header */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px !important;
        border-bottom: 1px solid #E2E8F0 !important;
        background-color: transparent !important;
        padding-bottom: 4px !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 13.5px !important;
        color: #64748B !important;
        padding: 10px 18px !important;
        border-radius: 8px !important;
        background-color: transparent !important;
        border: none !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0F172A !important;
        background-color: #F1F5F9 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #0284C7 !important;
        background-color: #EFF6FF !important;
        font-weight: 700 !important;
        border: none !important;
    }

    /* DAG Step Execution Cards */
    .dag-card {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 14px 18px !important;
        margin-bottom: 10px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.02) !important;
    }
    .dag-num {
        font-size: 13px !important;
        font-weight: 800 !important;
        color: #0284C7 !important;
        background: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        border-radius: 50% !important;
        width: 30px !important;
        height: 30px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        margin-right: 14px !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Controls & Decluttered Navigation
# ---------------------------------------------------------
st.sidebar.markdown("<h3 style='margin-bottom:2px;'>⚡ InsightAnalyst AI</h3>", unsafe_allow_html=True)
st.sidebar.caption("Enterprise Telemetry Engine v4.0.0")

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

st.sidebar.markdown("<br>", unsafe_allow_html=True)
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
    custom_gemini_key = st.text_input("Gemini API Key:", type="password", placeholder="AIzaSy...", help="Optional: Enables Gemini 2.0 reasoning or leave blank for local offline engine.")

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
st.sidebar.markdown(f"<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px 12px; margin-top:10px; font-size:12px; color:#475569;'><b>Dataset:</b> <code>{selected_dataset_name}</code><br><b>Dimensions:</b> {raw_rows_count:,} rows · {raw_cols_count} cols</div>", unsafe_allow_html=True)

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
# Top Navigation & Status Bar Header
# ---------------------------------------------------------
batch_badge = f"<span class='status-chip-blue'>Batch Stream ({batch_telemetry['batch_count']} Chunks)</span>" if batch_telemetry else "<span class='status-chip-green'>Direct Stream</span>"

st.markdown(f"""
<div class='top-status-bar'>
    <div style='display:flex; align-items:center; gap:10px;'>
        <span class='version-chip'>v4.0.0</span>
        {batch_badge}
        <span style='font-size:13px; color:#334155; font-weight:600;'>{selected_dataset_name} <span style='color:#64748B; font-weight:400;'>({len(cleaned_df):,} rows · {len(cleaned_df.columns)} cols)</span></span>
    </div>
    <div style='display:flex; align-items:center; gap:8px;'>
        <span style='font-size:12px; color:#64748B;'>Compute:</span>
        <span style='font-size:12px; color:#0F172A; font-weight:700;'>{pipe_latency}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# The filter box lives in the Visual Dashboard tab, but its value is applied here, before any tab is
# drawn, so every tab (including the Data Audit downloads) sees the same filtered rows.
filter_result = filter_dataset_by_nl(cleaned_df, col_types, st.session_state.get('nl_filter_query_input', ''))
display_df = filter_result['filtered_df']
filter_active = bool(filter_result['applied_rules'])

# Main Dashboard Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Executive Summary",
    "Data Audit & Cleaning",
    "Auto Visual Dashboard",
    "Machine Learning Insights",
    "Conversational Assistant"
])

# =========================================================
# TAB 1: EXECUTIVE SUMMARY (RAG GROUNDED)
# =========================================================
with tab1:
    col_header, col_health = st.columns([3.2, 1])
    with col_header:
        st.markdown("<h2 style='color:#0F172A; font-weight:800; margin-bottom:2px;'>Automated Diagnostic & RAG Executive Synthesis</h2>", unsafe_allow_html=True)
        st.markdown(f"<span style='color:#64748B; font-size:13px;'>RAG Vector Memory · Ingested {len(cleaned_df):,} rows · <b>{rag_engine.chunks.__len__()} Semantic Knowledge Vectors Indexed</b></span>", unsafe_allow_html=True)
    with col_health:
        st.markdown(f"""
        <div style='background:#ECFDF5; border:1px solid #A7F3D0; border-radius:12px; padding:10px 14px; text-align:center;'>
            <div style='font-size:11px; font-weight:700; color:#047857; text-transform:uppercase; letter-spacing:0.5px;'>DATASET HEALTH</div>
            <div style='font-size:24px; font-weight:800; color:#059669;'>{cleaning_report['hygiene_score']}</div>
            <div style='font-size:10.5px; color:#065F46; font-weight:600;'>{health_label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4 Key Metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>CLEANED VOLUME</div>
            <div class='kpi-val'>{cleaning_report['final_shape'][0]:,}</div>
            <div class='kpi-sub'>{retained_pct:.1f}% Retained · -{cleaning_report['duplicates_removed']} Dups</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        n_num = len(col_types.get('numeric', []))
        n_cat = len(col_types.get('categorical', []))
        n_date = len(col_types.get('date', []))
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>FEATURES PROFILED</div>
            <div class='kpi-val'>{len(cleaned_df.columns)} Total</div>
            <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>{n_num} Continuous · {n_cat} Groups · {n_date} Dates</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>DATA HYGIENE SCORE</div>
            <div class='kpi-val' style='color:#059669;'>{cleaning_report['hygiene_score']}</div>
            <div class='kpi-sub'>+{cleaning_report['total_nulls_imputed']:,} Imputed Cells</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        out_cnt = ml_results['outliers']['count'] if ml_results.get('outliers') else 0
        out_pct = ml_results['outliers']['percentage'] if ml_results.get('outliers') else 0.0
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>OUTLIER ANOMALIES</div>
            <div class='kpi-val' style='color:#E11D48;'>{out_cnt:,} <span style='font-size:14px; color:#64748B;'>pts</span></div>
            <div class='kpi-sub-red'>{out_pct:.1f}% Contamination Cut</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # AI Executive Brief Card (RAG-backed)
    st.markdown(f"""
    <div class='brief-card'>
        <div class='brief-title'>
            <span>AI Executive Brief (RAG Knowledge Engine)</span>
            <span class='status-chip-green'>{len(rag_engine.chunks)} Knowledge Vectors</span>
        </div>
        <p style='font-size:14px; color:#1E293B; margin-top:12px; line-height:1.65;'>{executive_brief['main_narrative']}</p>
        <div style='display:grid; grid-template-columns: 1fr 1fr; gap:16px; margin-top:16px;'>
            <div class='brief-sub-box'>
                <b style='color:#0284C7; font-size:12px; letter-spacing:0.5px;'>INGESTION & VELOCITY FOOTPRINT</b><br>
                <span style='color:#475569;'>{executive_brief['ingestion']}</span>
            </div>
            <div class='brief-sub-box'>
                <b style='color:#059669; font-size:12px; letter-spacing:0.5px;'>PRIMARY METRIC COVARIANCE</b><br>
                <span style='color:#475569;'>{executive_brief['driver']}</span>
            </div>
            <div class='brief-sub-box'>
                <b style='color:#7C3AED; font-size:12px; letter-spacing:0.5px;'>BEHAVIORAL SEGMENT COHORTS</b><br>
                <span style='color:#475569;'>{executive_brief['segmentation']}</span>
            </div>
            <div class='brief-sub-box'>
                <b style='color:#E11D48; font-size:12px; letter-spacing:0.5px;'>OUTLIER RISK & CONTAMINATION</b><br>
                <span style='color:#475569;'>{executive_brief['outlier']}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Download Dossier Action
    html_dossier_bytes = generate_html_dossier(cleaned_df, col_types, cleaning_report, ml_results, executive_brief).encode('utf-8')
    st.download_button(
        label="📥 Download Executive Brief Dossier (.HTML)",
        data=html_dossier_bytes,
        file_name=f"Executive_Dossier_{selected_dataset_name}.html",
        mime="text/html",
        key="download_dossier_top"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # RAG Vector Inspector
    with st.expander(f"🔍 Inspect RAG Vector Knowledge Base ({len(rag_engine.chunks)} Semantic Vectors Indexed)", expanded=False):
        for chunk in rag_engine.chunks:
            st.markdown(f"""
            <div class='rag-chunk-card'>
                <div style='display:flex; justify-content:space-between; align-items:center;'>
                    <b style='color:#0284C7; font-size:13px;'>[{chunk.chunk_id}] {chunk.title}</b>
                    <span class='badge-num'>{chunk.category}</span>
                </div>
                <p style='font-size:12.5px; color:#475569; margin-top:6px; line-height:1.5;'>{chunk.content}</p>
            </div>
            """, unsafe_allow_html=True)

# =========================================================
# TAB 2: DATA AUDIT & BATCH TELEMETRY
# =========================================================
with tab2:
    st.markdown("<h2 style='color:#0F172A; font-weight:800; margin-bottom:2px;'>Defensive Cleaning Pipeline & Batch Telemetry</h2>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:#64748B; font-size:13px;'>Automated imputations, schema validation, and deduplication · <b>Latency: {cleaning_report['execution_ms']}</b></span>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # Cleaning Metrics
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>VOLUME DELTA</div>
            <div class='kpi-val'>{cleaning_report['final_shape'][0]:,} <span style='font-size:13px; color:#64748B;'>/ {cleaning_report['initial_shape'][0]:,} raw</span></div>
            <div class='kpi-sub-red'>-{cleaning_report['duplicates_removed']} Duplicates Dropped</div>
        </div>
        """, unsafe_allow_html=True)
    with v2:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>{'ROWS DROPPED' if impute_policy == 'Drop Incomplete Rows' else 'CELLS IMPUTED'}</div>
            <div class='kpi-val' style='color:#0284C7;'>{cleaning_report.get('rows_dropped_incomplete', 0) if impute_policy == 'Drop Incomplete Rows' else cleaning_report['total_nulls_imputed']:,} <span style='font-size:13px; color:#64748B;'>{'rows' if impute_policy == 'Drop Incomplete Rows' else 'cells'}</span></div>
            <div class='kpi-sub'>{impute_policy}</div>
        </div>
        """, unsafe_allow_html=True)
    with v3:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>STRING TOKENS SANITIZED</div>
            <div class='kpi-val' style='color:#059669;'>{cleaning_report['string_tokens_sanitized']:,}</div>
            <div class='kpi-sub'>Trim + TitleCase</div>
        </div>
        """, unsafe_allow_html=True)
    with v4:
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>DATETIME COERCIONS</div>
            <div class='kpi-val' style='color:#7C3AED;'>{len(cleaning_report['dates_converted'])} Col</div>
            <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>datetime64[ns] UTC</div>
        </div>
        """, unsafe_allow_html=True)

    # Batch Telemetry Cards (If active)
    if batch_telemetry:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<b style='color:#0F172A; font-size:14px;'>⚡ High-Throughput Batch Stream Telemetry</b>", unsafe_allow_html=True)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.markdown(f"""
            <div class='saas-card'>
                <div class='kpi-title'>BATCH CHUNKS</div>
                <div class='kpi-val' style='color:#0284C7;'>{batch_telemetry['batch_count']}</div>
                <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>Chunk: {batch_telemetry['batch_size']:,} rows</div>
            </div>
            """, unsafe_allow_html=True)
        with b2:
            st.markdown(f"""
            <div class='saas-card'>
                <div class='kpi-title'>THROUGHPUT</div>
                <div class='kpi-val' style='color:#059669;'>{batch_telemetry['avg_throughput_rows_sec']:,.0f}</div>
                <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>rows/sec ({batch_telemetry['throughput_mb_sec']:.2f} MB/s)</div>
            </div>
            """, unsafe_allow_html=True)
        with b3:
            st.markdown(f"""
            <div class='saas-card'>
                <div class='kpi-title'>BUFFER SIZE</div>
                <div class='kpi-val'>{batch_telemetry['file_size_mb']:.2f} <span style='font-size:13px; color:#64748B;'>MB</span></div>
                <div class='kpi-sub'>Memory Safe Buffer</div>
            </div>
            """, unsafe_allow_html=True)
        with b4:
            st.markdown(f"""
            <div class='saas-card'>
                <div class='kpi-title'>PARQUET CACHE</div>
                <div class='kpi-val' style='color:#7C3AED;'>{'Saved' if batch_telemetry.get('cached_parquet_path') else 'Not Saved'}</div>
                <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>Snappy Compression</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Sub-tabs for Audit Views
    audit_subtab1, audit_subtab2, audit_subtab3 = st.tabs([
        "📋 Column Breakdown & Imputations",
        "🔄 Pipeline DAG Trail",
        "📥 Data Preview & Export"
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
                "Feature Column": col,
                "Inferred Schema": inferred_t,
                "Cells Imputed": f"{imputed_cnt:,}",
                "Defensive Strategy Applied": strategy_desc,
                "Post-Clean Nulls": f"{post_clean_nulls:,}",
                "Integrity Status": "No nulls" if post_clean_nulls == 0 else f"{post_clean_nulls:,} nulls remain"
            })
        st.dataframe(pd.DataFrame(cleaning_audit_rows), width="stretch")

    with audit_subtab2:
        for step in cleaning_report['dag_steps']:
            st.markdown(f"""
            <div class='dag-card'>
                <div style='display:flex; align-items:center;'>
                    <div class='dag-num'>{step['step_num']}</div>
                    <div>
                        <b style='color:#0F172A; font-size:13.5px;'>{step['title']}</b> <span class='badge-num'>{step['tag']}</span><br>
                        <span style='font-size:12.5px; color:#64748B;'>{step['desc']}</span>
                    </div>
                </div>
                <div>
                    <span class='status-chip-green'>{step['badge']}</span>
                    <span style='font-size:11px; color:#94A3B8; margin-left:8px;'>{step['latency']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with audit_subtab3:
        if filter_active:
            st.info(f"Natural-language filter active (set in the Auto Visual Dashboard tab): {filter_result['summary']}")
        export_kind = "Filtered" if filter_active else "Cleaned"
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

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.download_button(
                label=f"Download {export_kind} Dataset (.CSV)",
                data=csv_data,
                file_name=f"{export_prefix}_{export_base}.csv",
                mime="text/csv",
                key="dl_cleaned_csv_btn"
            )
        with exp_col2:
            if parquet_data is not None:
                st.download_button(
                    label=f"Download {export_kind} Dataset (.Parquet)",
                    data=parquet_data,
                    file_name=f"{export_prefix}_{export_base}.parquet",
                    mime="application/octet-stream",
                    key="dl_cleaned_parquet_btn"
                )

# =========================================================
# TAB 3: AUTO VISUAL DASHBOARD
# =========================================================
with tab3:
    st.markdown("<h2 style='color:#0F172A; font-weight:800; margin-bottom:2px;'>Adaptive Visual Dashboard Engine</h2>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:#64748B; font-size:13px;'>Plotly charts generated from the active dataset</span>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Natural-Language Live Data Filter Search Bar Inside Tab 3
    # ---------------------------------------------------------
    st.text_input(
        "Filter dataset with natural language:",
        key="nl_filter_query_input",
        placeholder="Type natural language filter (e.g. 'show me West region', 'orders above 5000', 'female patients', 'discount > 0.1')...",
        label_visibility="collapsed"
    )

    if filter_active:
        st.markdown(f"""
        <div style='background:#E0F2FE; border:1.5px solid #7DD3FC; border-radius:8px; padding:10px 16px; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center;'>
            <div>
                <b style='color:#0369A1;'>FILTER ACTIVE:</b> <span style='color:#0F172A; font-size:13px;'>{filter_result['summary']}</span>
            </div>
            <div>
                <span class='badge-num'>FILTERED {filter_result['filtered_count']:,} / {filter_result['original_count']:,} ROWS ({filter_result['percentage']}%)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Custom Interactive Visual Explorer Sandbox (Between Query & Charts)
    # ---------------------------------------------------------
    with st.expander("Custom Interactive Visual Explorer Sandbox", expanded=False):
        all_columns = list(display_df.columns)
        numeric_columns = col_types.get('numeric', [])

        sb_r1_c1, sb_r1_c2, sb_r1_c3 = st.columns(3)
        with sb_r1_c1:
            custom_chart_type = st.selectbox("Chart Archetype", [
                "Scatter Plot", "Bar Chart (Aggregated)", "Line Chart",
                "Box Plot", "Violin Plot", "Histogram", "Pie / Donut Chart", "3D Scatter Plot"
            ], key="custom_chart_type")
        with sb_r1_c2:
            custom_x = st.selectbox("X-Axis Feature", all_columns, index=0, key="custom_x")
        with sb_r1_c3:
            y_options = ["None"] + all_columns
            default_y_idx = y_options.index(numeric_columns[0]) if numeric_columns and numeric_columns[0] in y_options else 0
            custom_y = st.selectbox("Y-Axis Feature", y_options, index=default_y_idx, key="custom_y")

        sb_r2_c1, sb_r2_c2 = st.columns(2)
        with sb_r2_c1:
            color_options = ["None"] + list(col_types.get('categorical', [])) + list(col_types.get('numeric', []))
            custom_color = st.selectbox("Color / Group By", color_options, index=0, key="custom_color")
        with sb_r2_c2:
            custom_agg = st.selectbox("Aggregation", ["Mean", "Sum", "Count", "Median"], key="custom_agg")

        z_param = None
        if custom_chart_type == "3D Scatter Plot":
            z_param = st.selectbox("Z-Axis Feature (3D)", numeric_columns if numeric_columns else all_columns, key="custom_z")

        try:
            fig_custom = plot_custom_user_chart(display_df, custom_chart_type, custom_x, custom_y, custom_color, custom_agg, z_param)
            st.plotly_chart(fig_custom, key="custom_sandbox_chart", width="stretch")
        except Exception as chart_err:
            st.warning(f"This column combination can't be drawn as a {custom_chart_type}: {chart_err}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Dynamic Visual Charts Grid
    # ---------------------------------------------------------
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        if col_types['numeric']:
            fig_num = plot_numeric_distribution(display_df, col_types['numeric'][0])
            st.plotly_chart(fig_num, key="tab3_num_dist", width="stretch")
    with col_chart2:
        if col_types['categorical']:
            fig_cat = plot_categorical_counts(display_df, col_types['categorical'][0])
            st.plotly_chart(fig_cat, key="tab3_cat_counts", width="stretch")

    col_chart3, col_chart4 = st.columns(2)
    with col_chart3:
        if col_types['date']:
            num_target = col_types['numeric'][0] if col_types['numeric'] else None
            fig_date = plot_date_trend(display_df, col_types['date'][0], num_target)
            st.plotly_chart(fig_date, key="tab3_date_trend", width="stretch")
        elif len(col_types['numeric']) >= 2:
            fig_num2 = plot_numeric_distribution(display_df, col_types['numeric'][1])
            st.plotly_chart(fig_num2, key="tab3_num_dist2", width="stretch")
    with col_chart4:
        if ml_results.get('correlation') and ml_results['correlation'].get('matrix') is not None:
            fig_corr = plot_correlation_heatmap(ml_results['correlation']['matrix'])
            st.plotly_chart(fig_corr, key="tab3_corr_heatmap", width="stretch")

# =========================================================
# TAB 4: MACHINE LEARNING INSIGHTS
# =========================================================
with tab4:
    sampling_tag = f" (Sampled: {ml_results.get('sample_size', 0):,} rows)" if ml_results.get('is_sampled') else ""
    st.markdown(f"<h2 style='color:#0F172A; font-weight:800; margin-bottom:2px;'>Machine Learning & Pattern Intelligence{sampling_tag}</h2>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:#64748B; font-size:13px;'>KMeans Clustering, Anomaly Isolation, and Correlation Matrix · <b>Latency: {ml_results['execution_ms']}</b></span>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        n_num = len(col_types.get('numeric', []))
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>DIMENSIONS</div>
            <div class='kpi-val'>{len(cleaned_df.columns)} <span style='font-size:13px; color:#64748B;'>vars</span></div>
            <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>{n_num} Continuous · {len(cleaned_df.columns)-n_num} Encoded</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        clust_info = ml_results.get('clustering')
        inertia_str = clust_info['inertia'] if clust_info else "N/A"
        sil_str = clust_info['silhouette'] if clust_info else "N/A"
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>CLUSTERING INERTIA</div>
            <div class='kpi-val' style='color:#059669;'>{inertia_str}</div>
            <div class='kpi-sub'>Silhouette Index: {sil_str}</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        out_info = ml_results.get('outliers')
        out_cnt = out_info['count'] if out_info else 0
        out_pct = out_info['percentage'] if out_info else 0.0
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>ANOMALIES ISOLATED</div>
            <div class='kpi-val' style='color:#E11D48;'>{out_cnt:,} <span style='font-size:13px; color:#64748B;'>pts</span></div>
            <div class='kpi-sub-red'>{out_pct:.2f}% Contamination Cut</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        exp_var_str = f"{clust_info['explained_variance']:.1f}%" if clust_info else "N/A"
        st.markdown(f"""
        <div class='saas-card'>
            <div class='kpi-title'>EXPLAINED VARIANCE</div>
            <div class='kpi-val' style='color:#7C3AED;'>{exp_var_str}</div>
            <div style='font-size:11.5px; color:#64748B; margin-top:6px;'>PCA Dim1 + Dim2</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_ml1, col_ml2 = st.columns(2)
    with col_ml1:
        if ml_results.get('correlation') and ml_results['correlation'].get('matrix') is not None:
            fig_corr_ml = plot_correlation_heatmap(ml_results['correlation']['matrix'])
            st.plotly_chart(fig_corr_ml, key="tab4_corr_heatmap", width="stretch")

            if ml_results['correlation'].get('top_pairs'):
                st.markdown("<b style='color:#0F172A; font-size:13px;'>TOP FEATURE CO-MOVEMENTS:</b>", unsafe_allow_html=True)
                for pair in ml_results['correlation']['top_pairs'][:3]:
                    direction = "Positive" if pair['corr'] > 0 else "Negative"
                    st.write(f"• **`{pair['col1']}` <=> `{pair['col2']}`** : `{pair['corr']:+.2f}` ({direction})")
    with col_ml2:
        if ml_results.get('clustering') and ml_results['clustering'].get('pca_df') is not None:
            fig_pca = plot_cluster_scatter(ml_results['clustering']['pca_df'])
            st.plotly_chart(fig_pca, key="tab4_pca_scatter", width="stretch")
            
            st.markdown("<b style='color:#0F172A; font-size:13px;'>UNSUPERVISED SEGMENT PERSONAS:</b>", unsafe_allow_html=True)
            p_cols = st.columns(2)
            personas = ml_results['clustering']['persona_titles']
            cluster_counts = ml_results['clustering'].get('cluster_counts', {})
            cluster_total = max(sum(cluster_counts.values()), 1)
            for i, p_title in enumerate(personas[:4]):
                c_count = cluster_counts.get(f"Cluster {i}", 0)
                with p_cols[i % 2]:
                    st.markdown(f"""
                    <div style='background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:10px 12px; margin-bottom:8px; box-shadow:0 1px 3px rgba(0,0,0,0.02);'>
                        <b style='color:#0284C7; font-size:12.5px;'>Cluster {i}: {p_title}</b><br>
                        <span style='font-size:11.5px; color:#64748B;'>{c_count:,} records ({c_count / cluster_total * 100:.1f}%)</span>
                    </div>
                    """, unsafe_allow_html=True)

# =========================================================
# TAB 5: CONVERSATIONAL AI ASSISTANT
# =========================================================
with tab5:
    st.markdown("<h2 style='color:#0F172A; font-weight:800; margin-bottom:2px;'>Conversational AI Assistant & Data Scientist Copilot</h2>", unsafe_allow_html=True)
    st.markdown("<span style='color:#64748B; font-size:13px;'>RAG-grounded natural language analytics · Instant Code Generation · Dynamic Plotly Chart Synthesis</span>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    if 'chat_messages' not in st.session_state:
        st.session_state['chat_messages'] = [
            {
                'role': 'assistant',
                'content': f"Hello! I am your **InsightAnalyst AI Assistant**. I have analyzed **{selected_dataset_name}** ({len(cleaned_df):,} rows, {len(cleaned_df.columns)} features) and indexed its semantic knowledge vectors in our RAG memory.\n\nYou can ask me questions about metrics, accuracy, anomalies, segment breakdowns, request custom charts, or ask for production Python/SQL code!",
                'chart': None,
                'table': None,
                'code': None
            }
        ]

    # Clean Quick Prompt Chips
    st.markdown("<span style='color:#64748B; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.5px;'>QUICK ANALYTICAL PROMPTS</span>", unsafe_allow_html=True)
    qp1, qp2, qp3, qp4, qp5 = st.columns(5)
    
    selected_quick_prompt = None
    with qp1:
        if st.button("Top Drivers by Revenue", width="stretch"):
            selected_quick_prompt = "What are the top categories by revenue?"
    with qp2:
        if st.button("Plot Distribution", width="stretch"):
            selected_quick_prompt = "Plot distribution of numeric features"
    with qp3:
        if st.button("Identify Outliers", width="stretch"):
            selected_quick_prompt = "Explain the anomalies and outlier risks in this dataset"
    with qp4:
        if st.button("Strategic Advice", width="stretch"):
            selected_quick_prompt = "Provide strategic executive recommendations for this data"
    with qp5:
        if st.button("Generate SQL Code", width="stretch"):
            selected_quick_prompt = "Generate SQL query to group and aggregate top metrics"

    st.markdown("<br>", unsafe_allow_html=True)

    # Render Conversation History
    for msg in st.session_state['chat_messages']:
        if msg['role'] == 'user':
            st.markdown(f"<div class='chat-user-msg'><b>You:</b><br>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-assistant-msg'><b>InsightAnalyst AI:</b><br>{msg['content']}</div>", unsafe_allow_html=True)
            if msg.get('chart') is not None:
                st.plotly_chart(msg['chart'], width="stretch")
            if msg.get('table') is not None:
                st.dataframe(msg['table'], width="stretch")
            if msg.get('code'):
                st.code(msg['code'], language="python")

    # Chat Input Box
    chat_input_val = st.chat_input("Ask a question about your dataset, request charts, or ask for code...")
    prompt_to_run = selected_quick_prompt or chat_input_val
    
    if prompt_to_run:
        st.session_state['chat_messages'].append({
            'role': 'user',
            'content': prompt_to_run,
            'chart': None,
            'table': None,
            'code': None
        })
        
        with st.spinner("Analyzing dataset & querying RAG vector index..."):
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
        if st.button("Clear Conversation History", key="clear_chat_history_btn"):
            st.session_state['chat_messages'] = [st.session_state['chat_messages'][0]]
            st.rerun()
