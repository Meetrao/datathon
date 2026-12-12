import os
import time
import math
import pandas as pd
import numpy as np
from typing import Callable, Optional, Tuple, Dict, Any
from utils.cleaner import apply_impute_policy, POLICY_MEDIAN, POLICY_DROP, _normalize_policy

def stream_file_to_disk(uploaded_file, target_path: str, chunk_size_bytes: int = 1024 * 1024) -> int:
    """
    Streams an uploaded Streamlit file buffer to disk in 1MB chunks.
    Avoids loading full 2GB payloads into RAM simultaneously.
    Returns total bytes written.
    """
    total_bytes = 0
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    
    # Seek to start if possible
    if hasattr(uploaded_file, 'seek'):
        uploaded_file.seek(0)
        
    with open(target_path, 'wb') as f:
        while True:
            chunk = uploaded_file.read(chunk_size_bytes)
            if not chunk:
                break
            f.write(chunk)
            total_bytes += len(chunk)
            
    return total_bytes

def safe_read_csv(source, **kwargs) -> pd.DataFrame:
    """
    Robust CSV loader that auto-detects and cycles through encodings
    ('utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1') and uses
    encoding_errors='replace' to guarantee zero UnicodeDecodeError crashes.
    """
    encodings = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1']
    for enc in encodings:
        try:
            if hasattr(source, 'seek'):
                source.seek(0)
            return pd.read_csv(source, encoding=enc, **kwargs)
        except (UnicodeDecodeError, LookupError):
            continue
        except Exception as e:
            if 'codec' in str(e).lower() or 'decode' in str(e).lower():
                continue
            raise e
    if hasattr(source, 'seek'):
        source.seek(0)
    return pd.read_csv(source, encoding_errors='replace', **kwargs)

def safe_read_csv_chunks(file_path: str, batch_size: int, **kwargs):
    """
    Returns a chunk iterator for CSV streaming, auto-handling non-UTF-8 encodings.
    """
    encodings = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1']
    for enc in encodings:
        try:
            test_it = pd.read_csv(file_path, chunksize=batch_size, encoding=enc, low_memory=False, **kwargs)
            # test reading first chunk
            test_chunk = next(test_it)
            return pd.read_csv(file_path, chunksize=batch_size, encoding=enc, low_memory=False, **kwargs)
        except (UnicodeDecodeError, LookupError):
            continue
        except StopIteration:
            return pd.read_csv(file_path, chunksize=batch_size, encoding=enc, low_memory=False, **kwargs)
        except Exception:
            break
    return pd.read_csv(file_path, chunksize=batch_size, encoding_errors='replace', low_memory=False, **kwargs)

class IncrementalStatsAccumulator:
    """
    Computes exact running aggregate statistics across multiple streaming batches
    without needing all data in memory simultaneously.
    """
    def __init__(self, numeric_cols: list, categorical_cols: list):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.total_rows = 0
        self.total_duplicates_removed = 0
        self.null_counts = {}
        
        # Numeric stats: min, max, count, sum, sum_sq (for std)
        self.num_stats = {
            col: {'min': float('inf'), 'max': float('-inf'), 'count': 0, 'sum': 0.0, 'sum_sq': 0.0}
            for col in numeric_cols
        }
        
        # Categorical frequencies (top 20 per column)
        self.cat_freqs = {col: {} for col in categorical_cols}

    def update(self, batch_df: pd.DataFrame, dups_in_batch: int = 0):
        n = len(batch_df)
        self.total_rows += n
        self.total_duplicates_removed += dups_in_batch
        
        # Update nulls
        for col in batch_df.columns:
            nulls = int(batch_df[col].isnull().sum())
            self.null_counts[col] = self.null_counts.get(col, 0) + nulls

        # Update numeric stats
        for col in self.numeric_cols:
            if col in batch_df.columns:
                series = pd.to_numeric(batch_df[col], errors='coerce').dropna()
                if len(series) > 0:
                    s_min = float(series.min())
                    s_max = float(series.max())
                    s_sum = float(series.sum())
                    s_sum_sq = float((series ** 2).sum())
                    s_count = int(series.count())
                    
                    st = self.num_stats[col]
                    st['min'] = min(st['min'], s_min)
                    st['max'] = max(st['max'], s_max)
                    st['sum'] += s_sum
                    st['sum_sq'] += s_sum_sq
                    st['count'] += s_count

        # Update categorical frequencies
        for col in self.categorical_cols:
            if col in batch_df.columns:
                vc = batch_df[col].astype(str).value_counts().head(20)
                freq_dict = self.cat_freqs[col]
                for val, count in vc.items():
                    freq_dict[val] = freq_dict.get(val, 0) + int(count)

    def get_summary(self) -> dict:
        summary = {
            'total_rows': self.total_rows,
            'total_duplicates_removed': self.total_duplicates_removed,
            'null_counts': self.null_counts,
            'numeric_summary': {},
            'categorical_top': {}
        }
        
        for col, st in self.num_stats.items():
            cnt = st['count']
            if cnt > 0:
                mean = st['sum'] / cnt
                variance = max(0.0, (st['sum_sq'] / cnt) - (mean ** 2))
                std = math.sqrt(variance)
                summary['numeric_summary'][col] = {
                    'min': st['min'] if st['min'] != float('inf') else 0,
                    'max': st['max'] if st['max'] != float('-inf') else 0,
                    'mean': mean,
                    'std': std,
                    'count': cnt
                }
                
        for col, freq in self.cat_freqs.items():
            sorted_freq = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
            summary['categorical_top'][col] = sorted_freq
            
        return summary


def process_dataset_in_batches(
    file_path: str,
    col_types: dict,
    batch_size: int = 50000,
    progress_callback: Optional[Callable[[int, int, int, float, str], None]] = None,
    max_sample_rows: int = 100000,
    impute_policy: str = POLICY_MEDIAN
) -> Tuple[pd.DataFrame, dict, dict]:
    """
    Streams and processes large datasets in configurable batch sizes:
    - Defensive batch cleaning & imputation
    - Real-time incremental statistical tracking
    - Live throughput (rows/sec, MB/s) and execution telemetry
    - Generates stratified sample for instant ML & interactive plotting
    
    Returns:
    - (cleaned_df, cleaning_report, batch_telemetry)
    """
    start_time = time.time()
    file_size_bytes = os.path.getsize(file_path) if os.path.exists(file_path) else 0
    file_size_mb = file_size_bytes / (1024 * 1024)
    
    numeric_cols = col_types.get('numeric', [])
    categorical_cols = col_types.get('categorical', [])
    date_cols = col_types.get('date', [])
    
    accumulator = IncrementalStatsAccumulator(numeric_cols, categorical_cols)
    
    cleaned_chunks = []
    sample_reservoir = []
    
    batch_logs = []
    total_processed_rows = 0
    total_raw_rows = 0
    total_nulls_imputed = 0
    imputed_per_col = {}
    total_rows_dropped = 0
    impute_policy = _normalize_policy(impute_policy)
    string_tokens_sanitized = 0
    # Measured wall-clock time per pipeline phase (seconds)
    phase_time = {'read': 0.0, 'dedup': 0.0, 'clean': 0.0, 'parquet': 0.0}
    
    # Estimate total rows or chunks
    chunk_iterator = None
    lower_path = file_path.lower()
    is_in_memory_format = lower_path.endswith(('.xlsx', '.xls', '.parquet'))

    if is_in_memory_format:
        # Excel/Parquet cannot be streamed with read_csv: load the frame, then partition
        full_df = pd.read_parquet(file_path) if lower_path.endswith('.parquet') else pd.read_excel(file_path)
        total_raw_rows = len(full_df)
        num_chunks = max(1, math.ceil(total_raw_rows / batch_size))
        chunk_iterator = [full_df.iloc[i*batch_size:(i+1)*batch_size].copy() for i in range(num_chunks)]
        # Rows are counted again per chunk in the loop below
        total_raw_rows = 0
    else:
        # CSV Streaming iterator with auto-encoding fallback
        chunk_iterator = safe_read_csv_chunks(file_path, batch_size=batch_size)
        # Estimate total chunks from file size
        est_row_bytes = 120  # average bytes per row
        est_total_rows = max(batch_size, int(file_size_bytes / est_row_bytes)) if file_size_bytes > 0 else batch_size
        num_chunks = max(1, math.ceil(est_total_rows / batch_size))

    batch_idx = 0
    phase_time['read'] += time.time() - start_time

    read_mark = time.time()
    for chunk_df in chunk_iterator:
        b_start = time.time()
        phase_time['read'] += b_start - read_mark
        batch_idx += 1
        raw_chunk_len = len(chunk_df)
        total_raw_rows += raw_chunk_len
        
        # --- Batch Cleaning Pipeline ---
        # 1. Deduplicate within chunk
        dups_in_chunk = int(chunk_df.duplicated().sum())
        if dups_in_chunk > 0:
            chunk_df = chunk_df.drop_duplicates().reset_index(drop=True)
        dedup_done = time.time()
        phase_time['dedup'] += dedup_done - b_start

        # 2-3. Missing values, per the chosen impute policy (applied within each chunk)
        chunk_df, chunk_imputed, chunk_dropped, _, _ = apply_impute_policy(chunk_df, numeric_cols, categorical_cols, impute_policy)
        for col, cnt in chunk_imputed.items():
            imputed_per_col[col] = imputed_per_col.get(col, 0) + cnt
            total_nulls_imputed += cnt
        total_rows_dropped += chunk_dropped

        # 4. String Hygiene & Whitespace
        for col in chunk_df.columns:
            if chunk_df[col].dtype == 'object' or pd.api.types.is_string_dtype(chunk_df[col]):
                try:
                    s = chunk_df[col].astype(str).str.strip()
                    s = s.replace(['', 'nan', 'NaN', 'null', 'NULL', 'None', '<NA>'], np.nan)
                    col_lower = str(col).lower()
                    if not any(col_lower.endswith(k) for k in ['_id', '_key', '_uuid']) or 'name' in col_lower:
                        s = s.apply(lambda x: str(x).title() if pd.notnull(x) and x != 'nan' else x)
                    chunk_df[col] = s
                    string_tokens_sanitized += len(chunk_df)
                except Exception:
                    pass
                    
        # 5. Date Coercion
        for col in date_cols:
            if col in chunk_df.columns:
                try:
                    chunk_df[col] = pd.to_datetime(chunk_df[col], errors='coerce')
                except Exception:
                    pass

        phase_time['clean'] += time.time() - dedup_done

        # Update stats accumulator
        accumulator.update(chunk_df, dups_in_batch=dups_in_chunk)
        
        # Manage sampling reservoir if dataset is very large
        if total_processed_rows < max_sample_rows:
            take_n = min(len(chunk_df), max_sample_rows - total_processed_rows)
            sample_reservoir.append(chunk_df.iloc[:take_n])
        elif len(sample_reservoir) > 0 and np.random.rand() < 0.2:
            # Reservoir sample replacement
            sample_reservoir[0] = pd.concat([sample_reservoir[0].iloc[:-500], chunk_df.sample(min(500, len(chunk_df)), random_state=42)])
            
        cleaned_chunks.append(chunk_df)
        total_processed_rows += len(chunk_df)
        
        b_elapsed = time.time() - b_start
        throughput_rows_sec = len(chunk_df) / max(0.001, b_elapsed)
        
        log_msg = f"Batch #{batch_idx:02d}: {len(chunk_df):,} rows processed ({throughput_rows_sec:,.0f} rows/s, {b_elapsed*1000:.1f}ms)"
        batch_logs.append({
            'batch_id': batch_idx,
            'rows': len(chunk_df),
            'duplicates_purged': dups_in_chunk,
            'latency_ms': f"{b_elapsed * 1000:.1f} ms",
            'throughput': f"{throughput_rows_sec:,.0f} rows/sec"
        })
        
        if progress_callback:
            progress_callback(batch_idx, max(batch_idx, num_chunks), total_processed_rows, throughput_rows_sec, log_msg)
        read_mark = time.time()

    total_time = time.time() - start_time
    avg_throughput = total_processed_rows / max(0.001, total_time)
    mb_throughput = file_size_mb / max(0.001, total_time) if file_size_mb > 0 else 0.0

    # Combine cleaned chunks
    final_df = pd.concat(cleaned_chunks, ignore_index=True) if cleaned_chunks else pd.DataFrame()
    
    # Save optimized parquet snapshot for fast zero-copy subsequent loads
    parquet_path = file_path.rsplit('.', 1)[0] + "_cached.parquet"
    parquet_start = time.time()
    parquet_saved = False
    try:
        final_df.to_parquet(parquet_path, engine='pyarrow', index=False)
        parquet_saved = True
    except Exception:
        pass
    phase_time['parquet'] = time.time() - parquet_start

    # Build DAG steps for cleaner report
    dag_steps = [
        {
            "step_num": "01",
            "title": f"Batch Partitioning ({batch_idx} Chunks)",
            "tag": f"BATCH_SIZE_{batch_size:,}",
            "desc": f"Partitioned {file_size_mb:.2f} MB payload into {batch_idx} streaming memory buffers.",
            "badge": f"{batch_idx} BATCHES COMPILED",
            "latency": f"{phase_time['read']*1000:.1f} ms"
        },
        {
            "step_num": "02",
            "title": "Per-Chunk Duplicate Purge",
            "tag": "STREAM_DEDUP",
            "desc": f"Evicted {accumulator.total_duplicates_removed:,} duplicate rows found within individual chunks.",
            "badge": f"PURGED {accumulator.total_duplicates_removed:,} ROWS",
            "latency": f"{phase_time['dedup']*1000:.1f} ms"
        },
        {
            "step_num": "03",
            "title": "Streaming Missing-Value Handling & Standardizing",
            "tag": {"Mean Imputation": "CHUNK_MEAN_MODE", "Drop Incomplete Rows": "DROP_INCOMPLETE"}.get(impute_policy, "CHUNK_MEDIAN_MODE"),
            "desc": (f"Dropped {total_rows_dropped:,} incomplete rows" if impute_policy == POLICY_DROP
                     else f"Imputed {total_nulls_imputed:,} missing cells ({impute_policy}, per chunk)")
                    + f" and sanitized {string_tokens_sanitized:,} string tokens.",
            "badge": f"{total_rows_dropped:,} ROWS DROPPED" if impute_policy == POLICY_DROP else f"{total_nulls_imputed:,} CELLS IMPUTED",
            "latency": f"{phase_time['clean']*1000:.1f} ms"
        },
        {
            "step_num": "04",
            "title": "Parquet Cache Persistence",
            "tag": "PYARROW_SNAPPY",
            "desc": f"Persisted {len(final_df):,} records into columnar Snappy Parquet." if parquet_saved else "Parquet cache could not be written; results kept in memory only.",
            "badge": "CACHE SAVED" if parquet_saved else "CACHE SKIPPED",
            "latency": f"{phase_time['parquet']*1000:.1f} ms"
        }
    ]

    initial_shape = (total_raw_rows, len(final_df.columns))
    hygiene_score = max(0.0, min(100.0, 100.0 - (total_nulls_imputed / max(1, total_processed_rows * len(final_df.columns)) * 100.0) - (accumulator.total_duplicates_removed / max(1, total_raw_rows) * 5.0)))

    cleaning_report = {
        'initial_shape': initial_shape,
        'final_shape': final_df.shape,
        'duplicates_removed': accumulator.total_duplicates_removed,
        'nulls_imputed': imputed_per_col,
        'impute_policy': impute_policy,
        'rows_dropped_incomplete': total_rows_dropped,
        'total_nulls_imputed': total_nulls_imputed,
        'dates_converted': date_cols,
        'string_tokens_sanitized': string_tokens_sanitized,
        'hygiene_score': f"{hygiene_score:.1f}%",
        'execution_ms': f"{total_time * 1000:.1f} ms",
        'dag_steps': dag_steps
    }

    batch_telemetry = {
        'batch_count': batch_idx,
        'batch_size': batch_size,
        'file_size_mb': file_size_mb,
        'total_time_seconds': total_time,
        'avg_throughput_rows_sec': avg_throughput,
        'throughput_mb_sec': mb_throughput,
        'batch_logs': batch_logs,
        'incremental_summary': accumulator.get_summary(),
        'cached_parquet_path': parquet_path if os.path.exists(parquet_path) else None
    }

    return final_df, cleaning_report, batch_telemetry
