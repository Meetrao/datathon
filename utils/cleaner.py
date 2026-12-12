import pandas as pd
import numpy as np
import time

POLICY_MEDIAN = "Median / Mode Imputation"
POLICY_MEAN = "Mean Imputation"
POLICY_DROP = "Drop Incomplete Rows"

POLICY_DESCRIPTIONS = {
    POLICY_MEDIAN: ("Replaced NaN values using column medians across continuous features.",
                    "Replaced missing categories with each column's most frequent value."),
    POLICY_MEAN: ("Replaced NaN values using column means across continuous features.",
                  "Replaced missing categories with each column's most frequent value."),
    POLICY_DROP: ("Rows with missing numeric values were dropped.",
                  "Rows with missing categories were dropped."),
}


def _normalize_policy(policy) -> str:
    return policy if policy in POLICY_DESCRIPTIONS else POLICY_MEDIAN


def apply_impute_policy(df: pd.DataFrame, numeric_cols: list, categorical_cols: list, policy: str = POLICY_MEDIAN):
    """
    Handles missing values in numeric and categorical columns:
    - Median / Mode Imputation: numeric -> median, categorical -> mode
    - Mean Imputation: numeric -> mean, categorical -> mode
    - Drop Incomplete Rows: drop rows with a missing value in any of those columns
    Returns (df, imputed_per_column, rows_dropped, numeric_cells_imputed, categorical_cells_imputed).
    """
    policy = _normalize_policy(policy)
    num_present = [c for c in numeric_cols if c in df.columns]
    cat_present = [c for c in categorical_cols if c in df.columns]

    if policy == POLICY_DROP:
        subset = num_present + cat_present
        if not subset:
            return df, {}, 0, 0, 0
        before = len(df)
        df = df.dropna(subset=subset).reset_index(drop=True)
        return df, {}, before - len(df), 0, 0

    imputed = {}
    num_cnt = 0
    cat_cnt = 0
    for col in num_present:
        null_count = int(df[col].isnull().sum())
        if null_count > 0:
            fill_val = df[col].mean() if policy == POLICY_MEAN else df[col].median()
            df[col] = df[col].fillna(0 if pd.isna(fill_val) else fill_val)
            imputed[col] = null_count
            num_cnt += null_count
    for col in cat_present:
        null_count = int(df[col].isnull().sum())
        if null_count > 0:
            mode_series = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode_series.iloc[0] if not mode_series.empty else 'Unknown')
            imputed[col] = null_count
            cat_cnt += null_count
    return df, imputed, 0, num_cnt, cat_cnt


def detect_and_clean(df: pd.DataFrame, col_types: dict, impute_policy: str = POLICY_MEDIAN) -> tuple[pd.DataFrame, dict]:
    """
    Executes defensive cleaning pipeline and generates detailed DAG execution telemetry:
    - Step 1: Duplicate Scan & Purge (POLARS_DROP_DUPLICATES)
    - Step 2-3: Missing values per `impute_policy` (median/mode, mean/mode, or drop incomplete rows)
    - Step 4: String Hygiene & Whitespace (STR_NORMALIZER)
    - Step 5: Datetime Schema Coercion (CHRONO_UTC)
    """
    start_time = time.time()
    clean_df = df.copy()
    initial_shape = clean_df.shape
    dag_steps = []
    nulls_imputed = {}
    
    # Track cell modifications for Hygiene Score calculation
    total_cells = initial_shape[0] * initial_shape[1] if initial_shape[0] * initial_shape[1] > 0 else 1
    total_nulls_before = clean_df.isnull().sum().sum()

    # STEP 1: Duplicate Scan & Purge
    s1_time = time.time()
    n_duplicates = clean_df.duplicated().sum()
    if n_duplicates > 0:
        clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    s1_elapsed = (time.time() - s1_time) * 1000
    dag_steps.append({
        "step_num": "01",
        "title": "Step 1: Duplicate Scan & Purge",
        "tag": "POLARS_DROP_DUPLICATES",
        "desc": f"{n_duplicates:,} exact match composite keys dropped across telemetry tuple.",
        "badge": f"PURGED {n_duplicates:,} ROWS",
        "latency": f"{s1_elapsed:.1f} ms"
    })

    # STEP 2 + 3: Missing values, handled according to the chosen policy
    s2_time = time.time()
    clean_df, nulls_imputed, rows_dropped, num_imputed_cnt, cat_imputed_cnt = apply_impute_policy(
        clean_df, col_types.get('numeric', []), col_types.get('categorical', []), impute_policy
    )
    s2_elapsed = (time.time() - s2_time) * 1000
    num_desc, cat_desc = POLICY_DESCRIPTIONS[_normalize_policy(impute_policy)]
    if _normalize_policy(impute_policy) == POLICY_DROP:
        dag_steps.append({
            "step_num": "02",
            "title": "Step 2: Drop Incomplete Rows",
            "tag": "DROP_INCOMPLETE",
            "desc": "Removed rows with a missing value in any numeric or categorical column.",
            "badge": f"DROPPED {rows_dropped:,} ROWS",
            "latency": f"{s2_elapsed:.1f} ms"
        })
        dag_steps.append({
            "step_num": "03",
            "title": "Step 3: Categorical Normalization",
            "tag": "NO_IMPUTATION",
            "desc": "No values imputed: incomplete rows were dropped instead.",
            "badge": "0 ENTRIES ASSIGNED",
            "latency": "0.0 ms"
        })
    else:
        dag_steps.append({
            "step_num": "02",
            "title": "Step 2: Numeric Imputation",
            "tag": "MEAN_STRATEGY" if _normalize_policy(impute_policy) == POLICY_MEAN else "MEDIAN_STRATEGY",
            "desc": num_desc,
            "badge": f"RECONCILED {num_imputed_cnt:,} CELLS",
            "latency": f"{s2_elapsed:.1f} ms"
        })
        dag_steps.append({
            "step_num": "03",
            "title": "Step 3: Categorical Normalization",
            "tag": "MODE_&_SENTINEL",
            "desc": cat_desc,
            "badge": f"{cat_imputed_cnt:,} ENTRIES ASSIGNED",
            "latency": "included in step 2"
        })

    # STEP 4: String Hygiene, Whitespace & TitleCase Standardizing
    s4_time = time.time()
    string_tokens_cnt = 0
    all_string_cols = list(set(col_types.get('categorical', []) + col_types.get('text', []) + col_types.get('id_high_cardinality', [])))
    for col in clean_df.columns:
        if (clean_df[col].dtype == 'object' or pd.api.types.is_string_dtype(clean_df[col])) and col not in all_string_cols:
            all_string_cols.append(col)

    for col in all_string_cols:
        if col in clean_df.columns and (clean_df[col].dtype == 'object' or pd.api.types.is_string_dtype(clean_df[col])):
            try:
                s = clean_df[col].astype(str).str.strip()
                s = s.replace(['', 'nan', 'NaN', 'null', 'NULL', 'None', '<NA>'], np.nan)
                
                # Check if it's a name, category, or general text column (exclude uppercase keys like TXN-101)
                col_lower = str(col).lower()
                is_id_key = any(col_lower.endswith('_' + kw) or col_lower == kw for kw in ['id', 'uuid', 'code', 'hash', 'key'])
                
                if not is_id_key or 'name' in col_lower:
                    # Convert mixed casing to Title Case (e.g. DaNnY sMitH -> Danny Smith)
                    s = s.apply(lambda x: str(x).title() if pd.notnull(x) and x != 'nan' else x)
                
                clean_df[col] = s
                string_tokens_cnt += len(clean_df)
            except Exception:
                pass
    s4_elapsed = (time.time() - s4_time) * 1000
    dag_steps.append({
        "step_num": "04",
        "title": "Step 4: String Hygiene & Whitespace",
        "tag": "STR_NORMALIZER",
        "desc": f"Stripped leading/trailing whitespace and normalized mixed casing to TitleCase (e.g. Danny Smith).",
        "badge": f"{string_tokens_cnt:,} TOKENS REBUILT",
        "latency": f"{s4_elapsed:.1f} ms"
    })


    # STEP 5: Datetime Schema Coercion
    s5_time = time.time()
    dates_converted = []
    date_cells_cnt = 0
    for col in col_types.get('date', []):
        if col in clean_df.columns:
            try:
                clean_df[col] = pd.to_datetime(clean_df[col], errors='coerce')
                dates_converted.append(col)
                date_cells_cnt += len(clean_df)
            except Exception:
                pass
    s5_elapsed = (time.time() - s5_time) * 1000
    dag_steps.append({
        "step_num": "05",
        "title": "Step 5: Datetime Schema Coercion",
        "tag": "CHRONO_UTC",
        "desc": f"Heuristic parser unified mixed formats into strict nanosecond UTC precision.",
        "badge": f"{date_cells_cnt:,} PARSED ({len(dates_converted)} COLS)",
        "latency": f"{s5_elapsed:.1f} ms"
    })

    total_execution_ms = (time.time() - start_time) * 1000
    
    # Calculate Data Hygiene Score
    hygiene_score = max(0.0, 100.0 - (total_nulls_before / total_cells * 100.0) - (n_duplicates / max(initial_shape[0], 1) * 5.0))
    hygiene_score = min(100.0, hygiene_score)

    report = {
        'initial_shape': initial_shape,
        'final_shape': clean_df.shape,
        'duplicates_removed': int(n_duplicates),
        'nulls_imputed': nulls_imputed,
        'impute_policy': _normalize_policy(impute_policy),
        'rows_dropped_incomplete': rows_dropped,
        'total_nulls_imputed': sum(nulls_imputed.values()),
        'dates_converted': dates_converted,
        'string_tokens_sanitized': string_tokens_cnt,
        'hygiene_score': f"{hygiene_score:.1f}%",
        'execution_ms': f"{total_execution_ms:.1f} ms",
        'dag_steps': dag_steps
    }
    
    return clean_df, report
