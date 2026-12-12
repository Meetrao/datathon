import pandas as pd
import numpy as np
import re

def filter_dataset_by_nl(df: pd.DataFrame, col_types: dict, user_query: str) -> dict:
    """
    Parses natural-language queries into pandas boolean filtering conditions.
    Examples:
    - 'show me the West region' -> df['Region'].str.contains('West', case=False)
    - 'orders above ₹5000' -> df['Sales'] > 5000
    - 'sales under 1000' -> df['Sales'] < 1000
    - 'female patients' -> df['Gender'].str.contains('Female', case=False)
    - 'category equals Electronics' -> df['Category'].str.contains('Electronics', case=False)
    """
    if df is None or df.empty:
        return {
            "query": user_query,
            "filtered_df": df,
            "original_count": 0,
            "filtered_count": 0,
            "percentage": 0.0,
            "applied_rules": [],
            "summary": "Empty dataset."
        }

    if not user_query or not user_query.strip():
        return {
            "query": "",
            "filtered_df": df,
            "original_count": len(df),
            "filtered_count": len(df),
            "percentage": 100.0,
            "applied_rules": [],
            "summary": f"Displaying full dataset ({len(df):,} rows)."
        }

    query_raw = user_query.strip()
    query_lower = query_raw.lower()
    
    numeric_cols = col_types.get('numeric', [])
    categorical_cols = col_types.get('categorical', []) + col_types.get('text', [])
    
    mask = pd.Series(True, index=df.index)
    applied_rules = []
    
    pandas_terms = []

    # -------------------------------------------------------------------
    # STEP 1: NUMERIC COMPARISON OPERATORS (above, below, at least, >=, <, =, etc.)
    # Longer operators come first so '>=' is not read as '>' and 'greater than or equal to' not as 'greater than'.
    # -------------------------------------------------------------------
    num_op_regex = re.compile(
        r'(?:([a-zA-Z0-9_\s]+?)\s*)?'  # Optional column words before the operator
        r'(greater than or equal to|less than or equal to|at least|at most|no more than|no less than|'
        r'above|greater than|more than|over|exceeding|higher than|'
        r'below|less than|under|lower than|smaller than|'
        r'equal to|equals|>=|<=|==|>|<|=|\bis\b)\s*'
        r'(?:[₹$€£]\s*)?'               # Optional currency symbol
        r'(-?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)',  # Numeric value
        re.IGNORECASE
    )
    op_groups = {
        '>': ['above', 'greater than', 'more than', 'over', 'exceeding', 'higher than', '>'],
        '>=': ['greater than or equal to', 'at least', 'no less than', '>='],
        '<': ['below', 'less than', 'under', 'lower than', 'smaller than', '<'],
        '<=': ['less than or equal to', 'at most', 'no more than', '<='],
        '==': ['equal to', 'equals', '==', '=', 'is'],
    }
    op_lookup = {phrase: sym for sym, phrases in op_groups.items() for phrase in phrases}
    numeric_spans = []

    for m in num_op_regex.finditer(query_raw):
        col_prefix, operator, num_str = m.group(1), m.group(2), m.group(3)
        op_sym = op_lookup.get(operator.lower().strip())
        if op_sym is None:
            continue
        num_val = float(num_str.replace(',', ''))

        # Column named closest to the operator wins ('age above 50 and cholesterol below 200')
        target_col = _column_from_prefix(col_prefix, numeric_cols)
        if not target_col and op_sym != '==':
            # 'orders above 5000': no column named, so use the first numeric column.
            # Not for 'is'/'equals', where a bare number ('what is 2024') is too ambiguous.
            target_col = numeric_cols[0] if numeric_cols else None

        if target_col and target_col in df.columns:
            col_vals = pd.to_numeric(df[target_col], errors='coerce')
            cond = {
                '>': col_vals > num_val, '>=': col_vals >= num_val,
                '<': col_vals < num_val, '<=': col_vals <= num_val,
                '==': col_vals == num_val,
            }[op_sym]
            mask = mask & cond
            num_display = f"{num_val:,.2f}".rstrip('0').rstrip('.')
            applied_rules.append(f"`{target_col}` {op_sym} {num_display}")
            pandas_terms.append(f"(df[{target_col!r}] {op_sym} {num_val:g})")
            numeric_spans.append(m.span(3))

    # -------------------------------------------------------------------
    # STEP 2: CATEGORICAL / TEXT MATCHING (e.g., "West region", "female", "electronics")
    # Values must appear as whole words and match exactly (case-insensitive), so 'male' does not
    # select 'Female' and 'West' does not select 'Northwest'. Several values of one column are OR-ed
    # ('North or South region'); different columns are AND-ed.
    # -------------------------------------------------------------------
    # Blank out the numbers already used by numeric conditions so they don't also match categories
    query_for_values = query_lower
    for a, b in reversed(numeric_spans):
        query_for_values = query_for_values[:a] + ' ' * (b - a) + query_for_values[b:]

    for cat_col in categorical_cols:
        if cat_col not in df.columns:
            continue
        col_norm = df[cat_col].astype(str).str.strip().str.lower()
        unique_vals = sorted({str(v).strip() for v in df[cat_col].dropna().unique()}, key=len, reverse=True)
        matched_vals = []
        remaining_query = query_for_values
        for u_val_str in unique_vals:
            if len(u_val_str) < 2 or u_val_str.lower() in ('nan', 'none'):
                continue
            pattern = r'(?<![a-z0-9])' + re.escape(u_val_str.lower()) + r'(?![a-z0-9])'
            if re.search(pattern, remaining_query):
                matched_vals.append(u_val_str)
                # Consume the text so a shorter value can't re-match inside it ('New York' vs 'York')
                remaining_query = re.sub(pattern, ' ', remaining_query)
        if matched_vals:
            mask = mask & col_norm.isin([v.lower() for v in matched_vals])
            if len(matched_vals) == 1:
                applied_rules.append(f"`{cat_col}` == '{matched_vals[0]}'")
            else:
                applied_rules.append(f"`{cat_col}` in ({', '.join(repr(v) for v in matched_vals)})")
            pandas_terms.append(f"(df[{cat_col!r}].astype(str).str.strip().str.lower().isin({[v.lower() for v in matched_vals]!r}))")

    clean_text_query = re.sub(
        r'\b(show me|filter|find|get|rows|where|display|the|dataset|records|with|that have|which have|list|all)\b',
        '', query_lower, flags=re.IGNORECASE
    ).strip()

    # -------------------------------------------------------------------
    # STEP 3: FALLBACK FULL-TEXT SEARCH (if no specific filter matched)
    # -------------------------------------------------------------------
    if not applied_rules and clean_text_query:
        text_cols = [c for c in df.columns if df[c].dtype == 'object' or pd.api.types.is_string_dtype(df[c])]
        if text_cols:
            full_search_mask = pd.Series(False, index=df.index)
            search_terms = clean_text_query.split()
            for term in search_terms:
                if len(term) > 2:
                    for tc in text_cols:
                        full_search_mask = full_search_mask | df[tc].astype(str).str.contains(re.escape(term), case=False, na=False)
            
            if full_search_mask.any():
                mask = mask & full_search_mask
                applied_rules.append(f"Text Search: '{clean_text_query}'")
                pandas_terms.append(f"(df.astype(str).apply(lambda col: col.str.contains({'|'.join(re.escape(t) for t in search_terms if len(t) > 2)!r}, case=False)).any(axis=1))")

    filtered_df = df[mask].reset_index(drop=True)
    orig_len = len(df)
    filt_len = len(filtered_df)
    pct = round((filt_len / orig_len) * 100.0, 1) if orig_len > 0 else 0.0

    if applied_rules:
        summary_str = f"Filtered view: **{filt_len:,}** of **{orig_len:,}** rows ({pct}%) matching {' and '.join(applied_rules)}."
    else:
        summary_str = f"No specific filter matched. Displaying full dataset ({orig_len:,} rows)."

    return {
        "query": user_query,
        "filtered_df": filtered_df,
        "original_count": orig_len,
        "filtered_count": filt_len,
        "percentage": pct,
        "applied_rules": applied_rules,
        "pandas_expr": " & ".join(pandas_terms),
        "summary": summary_str
    }

_PREFIX_STOPWORDS = {'show', 'me', 'the', 'with', 'where', 'and', 'or', 'of', 'for', 'rows', 'records', 'all',
                     'filter', 'find', 'get', 'list', 'display', 'that', 'have', 'has', 'which', 'whose', 'a', 'an'}


def _column_from_prefix(prefix: str, numeric_cols: list):
    """Return the numeric column named nearest the end of `prefix` (closest to the operator), if any."""
    if not prefix:
        return None
    words = [w for w in re.findall(r'[a-z0-9]+', prefix.lower()) if w not in _PREFIX_STOPWORDS]
    col_words = {nc: set(re.findall(r'[a-z0-9]+', str(nc).lower())) for nc in numeric_cols}
    for word in reversed(words):
        for nc, cw in col_words.items():
            if word in cw or (word.endswith('s') and word[:-1] in cw):
                return nc
    return None


# Backward compatibility alias
def query_dataset(df: pd.DataFrame, col_types: dict, user_query: str) -> dict:
    """
    Legacy wrapper for natural language filtering query engine.
    """
    res = filter_dataset_by_nl(df, col_types, user_query)
    return {
        "query": user_query,
        "answer_title": "Filtered Dataset Query",
        "answer_val": f"{res['filtered_count']:,} rows",
        "explanation": res['summary'],
        "filtered_df": res['filtered_df']
    }
