from __future__ import annotations
import os, json, gzip, glob, random, argparse
from datetime import datetime, timezone
import polars as pl
import pyarrow.parquet as pq
import duckdb

# ULID (with fallback)
try:
    import ulid
    def new_ulid() -> str:
        return str(ulid.new())
except Exception:
    import uuid
    def new_ulid() -> str:
        return str(uuid.uuid4())

def today_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()

# simple categorical demo values (domain-agnostic)
CATEGORIES = ["alpha", "beta", "gamma"]

# -------------------- BRONZE: generate JSONL --------------------
def generate_bronze(
    base_dir: str,
    n: int,
    dt: str | None = None,
    source: str = "events",  # was "annotations"
) -> str:
    """
    Write N JSONL events into bronze/source=<source>/dt=YYYY-MM-DD.
    Returns the folder path written.
    """
    dt = dt or today_iso()
    out_dir = os.path.join(base_dir, f"source={source}", f"dt={dt}")
    os.makedirs(out_dir, exist_ok=True)

    chunk = max(1, min(100_000, n))
    remaining = n
    part = 0

    while remaining > 0:
        take = min(chunk, remaining)
        out_file = os.path.join(out_dir, f"part-{part:03d}.jsonl.gz")

        with gzip.open(out_file, "wt", encoding="utf-8", newline="\n") as f:
            for _ in range(take):
                ts = datetime.now(timezone.utc).isoformat()
                rec = {
                    "idempotency_key": new_ulid(),
                    "schema_version": "v1",
                    "trace_id": new_ulid(),
                    "event_time": ts,
                    "project_id": random.choice([
                        "11111111-1111-1111-1111-111111111111",
                        "22222222-2222-2222-2222-222222222222",
                        "33333333-3333-3333-3333-333333333333",
                    ]),
                    "actor_id": random.choice([  # was worker_id
                        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                        "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                        "cccccccc-cccc-cccc-cccc-cccccccccccc",
                    ]),
                    "task_id": new_ulid(),
                    "schema_name": "event_v1",   # was label_schema
                    "attrs": {"category": random.choice(CATEGORIES)},  # was labels.sentiment
                    "elapsed_ms": random.randint(1_000, 30_000),
                }
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")

        remaining -= take
        part += 1

    return out_dir

def write_duplicate_retry(base_dir: str, source: str = "events") -> str | None:
    paths = sorted(glob.glob(os.path.join(base_dir, f"source={source}", "dt=*", "part-*.jsonl.gz")))
    if not paths:
        return None
    src = paths[-1]
    with gzip.open(src, "rt", encoding="utf-8") as f:
        line = f.readline().strip()
        if not line:
            return None
        rec = json.loads(line)

    dt = rec["event_time"][:10]
    out_dir = os.path.join(base_dir, f"source={source}", f"dt={dt}")
    os.makedirs(out_dir, exist_ok=True)
    dup_path = os.path.join(out_dir, "part-dup.jsonl.gz")
    with gzip.open(dup_path, "wt", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return dup_path

# -------------------- SILVER: promote to Parquet --------------------
def promote_to_silver(base_dir: str, source: str = "events") -> str:
    bronze_glob = os.path.join(base_dir, f"source={source}", "dt=*", "part-*.jsonl.gz")
    silver_dir = os.path.join(base_dir, "silver", "fact_events")  # was fact_annotations
    os.makedirs(silver_dir, exist_ok=True)

    scan = pl.scan_ndjson(bronze_glob)
    df = scan.collect()

    clean = (
        df
        .with_columns([
            pl.col("event_time").str.slice(0, 10).alias("event_date"),  # 'YYYY-MM-DD'
            pl.col("project_id").cast(pl.Utf8),
        ])
        .with_columns(pl.col("event_date").cast(pl.Utf8))               # partitions as strings
        .unique(subset=["idempotency_key"], keep="last")
    )

    table = clean.to_arrow()
    pq.write_to_dataset(
        table,
        root_path=silver_dir,
        partition_cols=["project_id", "event_date"],
        compression="zstd",
        use_dictionary=True,
    )

    return silver_dir

# -------------------- GOLD: materialize & query --------------------
def build_gold_and_query(base_dir: str) -> dict:
    silver_glob = os.path.join(
        base_dir, "silver", "fact_events", "project_id=*",
        "event_date=*", "*.parquet"
    )
    gold_dir = os.path.join(base_dir, "gold")
    os.makedirs(gold_dir, exist_ok=True)

    con = duckdb.connect()
    con.execute("PRAGMA enable_object_cache;")
    con.execute(f"""
        CREATE OR REPLACE VIEW fact_events AS
        SELECT * FROM read_parquet('{silver_glob}');
    """)

    # GOLD 1: daily category counts per project (domain-neutral)
    con.execute(f"""
        COPY (
          SELECT
            project_id,
            event_date,
            attrs.category AS category,   -- struct access
            COUNT(*) AS n
          FROM fact_events
          GROUP BY 1,2,3
          ORDER BY project_id, event_date, category
        )
        TO '{gold_dir}/daily_category.parquet' (FORMAT PARQUET);
    """)

    # GOLD 2: per-actor throughput & p95 elapsed_ms (domain-neutral)
    con.execute(f"""
        COPY (
          SELECT
            actor_id,
            event_date,
            COUNT(*) AS n,
            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY elapsed_ms) AS p95_elapsed_ms
          FROM fact_events
          GROUP BY 1,2
          ORDER BY n DESC
        )
        TO '{gold_dir}/actor_perf.parquet' (FORMAT PARQUET);
    """)

    daily = con.execute(f"""
        SELECT *
        FROM read_parquet('{gold_dir}/daily_category.parquet')
        ORDER BY event_date, project_id, category
        LIMIT 10;
    """).fetchall()

    perf = con.execute(f"""
        SELECT *
        FROM read_parquet('{gold_dir}/actor_perf.parquet')
        ORDER BY n DESC
        LIMIT 10;
    """).fetchall()

    sanity = con.execute("""
        SELECT
          COUNT(*) AS total_rows,
          COUNT(DISTINCT idempotency_key) AS distinct_keys
        FROM fact_events;
    """).fetchone()

    return {"daily_category": daily, "actor_perf": perf, "sanity": sanity}

# -------------------- CLI --------------------
def main():
    ap = argparse.ArgumentParser(description="Bronze→Silver→Gold demo (domain-neutral)")
    ap.add_argument("--base", default="/Users/joebonner/bronze_silver", help="Base directory for lake")
    ap.add_argument("--n", type=int, default=50_000, help="Number of events to generate")
    ap.add_argument("--dt", default=None, help="Partition date YYYY-MM-DD (default: today UTC)")
    ap.add_argument("--dup", action="store_true", help="Write a duplicate retry to bronze")
    args = ap.parse_args()

    print("[1/3] Generating bronze JSONL…")
    folder = generate_bronze(args.base, args.n, args.dt)
    print("  wrote:", folder)

    if args.dup:
        dup_path = write_duplicate_retry(args.base)
        if dup_path:
            print("  duplicate retry at:", dup_path)

    print("[2/3] Promoting to silver (Parquet)…")
    silver_dir = promote_to_silver(args.base)
    print("  silver at:", silver_dir)

    print("[3/3] Building gold + running queries…")
    out = build_gold_and_query(args.base)
    total_rows, distinct_keys = out["sanity"]
    print(f"  sanity: total_rows={total_rows} distinct_idempotency_keys={distinct_keys}")
    print("  sample daily_category rows:")
    for r in out["daily_category"][:5]:
        print("   ", r)
    print("  sample actor_perf rows:")
    for r in out["actor_perf"][:5]:
        print("   ", r)

if __name__ == "__main__":
    main()
