import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BDC Prediction Challenge | SATria Data 2026",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
PRIVATE_DIR = BASE_DIR / "private"
PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

GROUND_TRUTH_PATH = PRIVATE_DIR / "submission_BDC True Score.csv"
DB_PATH = PRIVATE_DIR / "bdc_challenge.db"
EXPECTED_ROWS = 1458
VALID_LABELS = {0, 1, 2}

ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", "SATriaAdmin2026!")

# ---------------------------------------------------------------------------
# Minimalist Kaggle-Inspired Custom CSS (White / Navy / Light Blue)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #f6f8fb; }
    .hero-box {
        background: linear-gradient(135deg, #0f2b46 0%, #163e63 100%);
        color: #ffffff;
        padding: 2rem 2.2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
    }
    .hero-box h1 { color: #ffffff; margin: 0.2rem 0 0.5rem 0; font-size: 2.1rem; }
    .hero-sub { color: #93c5fd; font-weight: 600; font-size: 0.9rem; letter-spacing: 0.4px; }
    .hero-desc { color: #dbeafe; font-size: 1rem; line-height: 1.5; margin-bottom: 0; }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0095d9;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(15, 43, 70, 0.05);
    }
    .metric-label { font-size: 0.85rem; color: #64748b; font-weight: 500; }
    .metric-value { font-size: 1.75rem; font-weight: 800; color: #0f2b46; margin-top: 0.2rem; }
    .status-open {
        display: inline-block; background: #14b8a6; color: #fff;
        font-size: 0.75rem; font-weight: 700; padding: 3px 10px;
        border-radius: 99px; text-transform: uppercase; margin-right: 8px;
    }
    .status-closed {
        display: inline-block; background: #ef4444; color: #fff;
        font-size: 0.75rem; font-weight: 700; padding: 3px 10px;
        border-radius: 99px; text-transform: uppercase; margin-right: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Database Helpers (SQLite)
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_name TEXT NOT NULL,
            accuracy REAL NOT NULL,
            macro_precision REAL NOT NULL,
            macro_recall REAL NOT NULL,
            macro_f1 REAL NOT NULL,
            per_class_json TEXT NOT NULL,
            confusion_matrix_json TEXT NOT NULL,
            correct_predictions INTEGER NOT NULL,
            incorrect_predictions INTEGER NOT NULL,
            total_observations INTEGER NOT NULL,
            filename TEXT,
            submitted_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('competition_active', 'true')")
    conn.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('max_submissions_per_team', '0')")
    conn.commit()
    conn.close()


def get_setting(key: str, default: str = "") -> str:
    conn = get_db()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key: str, value: str):
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    conn.close()


init_db()

# ---------------------------------------------------------------------------
# Ground Truth Loader (Strictly Private)
# ---------------------------------------------------------------------------
def load_ground_truth():
    if not GROUND_TRUTH_PATH.exists():
        return None
    df = pd.read_csv(GROUND_TRUTH_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    if list(df.columns) != ["id", "predicted"] or len(df) != EXPECTED_ROWS:
        return None
    df["id"] = df["id"].astype(int)
    df["predicted"] = df["predicted"].astype(int)
    return df.sort_values("id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation & Evaluation Engine (Scikit-learn)
# ---------------------------------------------------------------------------
def validate_and_evaluate(uploaded_file, gt_df: pd.DataFrame):
    try:
        sub_df = pd.read_csv(uploaded_file)
    except Exception:
        return None, "Could not parse CSV file. Please upload a valid UTF-8 CSV."

    sub_df.columns = [str(c).strip() for c in sub_df.columns]
    if list(sub_df.columns) != ["id", "predicted"]:
        return None, "Invalid columns. Your CSV must contain exactly two columns: `id,predicted`."

    if sub_df.isna().any().any():
        return None, "Submission contains missing or empty values."

    if len(sub_df) != EXPECTED_ROWS:
        return None, f"Invalid row count. Expected exactly {EXPECTED_ROWS} observations, found {len(sub_df)}."

    for col in ("id", "predicted"):
        numeric_col = pd.to_numeric(sub_df[col], errors="coerce")
        if numeric_col.isna().any() or not (numeric_col % 1 == 0).all():
            return None, f"Column `{col}` must contain integer values only."
        sub_df[col] = numeric_col.astype(int)

    if sub_df["id"].duplicated().any():
        return None, f"Duplicate IDs detected ({int(sub_df['id'].duplicated().sum())} duplicate row(s))."

    invalid_labels = set(sub_df["predicted"].unique()) - VALID_LABELS
    if invalid_labels:
        return None, f"Invalid prediction labels found: {sorted(invalid_labels)}. Only 0, 1, and 2 are allowed."

    gt_ids = set(gt_df["id"].tolist())
    sub_ids = set(sub_df["id"].tolist())
    if gt_ids != sub_ids:
        return None, f"IDs do not match ground truth (missing: {len(gt_ids - sub_ids)}, unexpected: {len(sub_ids - gt_ids)})."

    merged = pd.merge(
        gt_df[["id", "predicted"]].rename(columns={"predicted": "y_true"}),
        sub_df[["id", "predicted"]].rename(columns={"predicted": "y_pred"}),
        on="id",
        how="inner",
    )

    y_true = merged["y_true"].tolist()
    y_pred = merged["y_pred"].tolist()
    labels = [0, 1, 2]

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)

    per_class = {
        str(lbl): {
            "precision": round(float(precision[i]) * 100.0, 2),
            "recall": round(float(recall[i]) * 100.0, 2),
            "f1": round(float(f1[i]) * 100.0, 2),
        }
        for i, lbl in enumerate(labels)
    }

    return {
        "accuracy": round(acc, 2),
        "macro_precision": round(float(macro_p) * 100.0, 2),
        "macro_recall": round(float(macro_r) * 100.0, 2),
        "macro_f1": round(float(macro_f1) * 100.0, 2),
        "per_class": per_class,
        "confusion_matrix": cm,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "total_observations": total,
    }, None


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("BDC Prediction Challenge")
st.sidebar.caption("SATria Data 2026 | Evaluation Platform")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Submit Prediction", "Leaderboard", "About", "Admin Dashboard"],
)

is_active = get_setting("competition_active", "true") == "true"
conn = get_db()
total_subs = conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
total_teams = conn.execute("SELECT COUNT(DISTINCT LOWER(TRIM(team_name))) FROM submissions").fetchone()[0]
conn.close()

# ---------------------------------------------------------------------------
# PAGE: HOME
# ---------------------------------------------------------------------------
if page == "Home":
    badge_html = (
        '<span class="status-open">Competition Open</span>'
        if is_active
        else '<span class="status-closed">Competition Closed</span>'
    )
    st.markdown(
        f"""
        <div class="hero-box">
            {badge_html}
            <span class="hero-sub">SATria Data 2026 | Prediction Evaluation Platform</span>
            <h1>BDC Prediction Challenge</h1>
            <p class="hero-desc">
                Upload your team's machine learning prediction CSV and receive instant, verified
                evaluation scores against the confidential ground truth dataset.
                Rankings update automatically by Accuracy, with Macro F1-Score as the tie-breaker.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Total Submissions</div><div class="metric-value">{total_subs}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Participating Teams</div><div class="metric-value">{total_teams}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Evaluation Dataset</div><div class="metric-value">1,458</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### How It Works")
    s1, s2, s3 = st.columns(3)
    s1.info("**1. Enter Team Name**

Use your registered competition team name.")
    s2.info("**2. Upload Prediction CSV**

Columns: `id,predicted` (1,458 rows, labels `0, 1, 2`).")
    s3.info("**3. Get Instant Score**

View your Accuracy, Macro F1, Confusion Matrix, and Leaderboard rank.")

# ---------------------------------------------------------------------------
# PAGE: SUBMIT PREDICTION
# ---------------------------------------------------------------------------
elif page == "Submit Prediction":
    st.title("Submit Prediction")
    st.caption("Upload your team's CSV prediction file for automated evaluation.")

    gt_df = load_ground_truth()
    if gt_df is None:
        st.warning(
            "Ground truth file is not uploaded yet. "
            "Administrator: open **Admin Dashboard** in the sidebar to upload `submission_BDC True Score.csv`."
        )
    elif not is_active:
        st.error("The competition is currently closed for new submissions.")
    else:
        with st.form("submission_form", clear_on_submit=False):
            team_name = st.text_input("TEAM NAME", placeholder="Enter your team name", max_chars=60)
            uploaded_file = st.file_uploader("PREDICTION CSV (max 2 MB)", type=["csv"])
            submitted = st.form_submit_button("Submit Prediction", type="primary", use_container_width=True)

        if submitted:
            clean_team = " ".join(team_name.strip().split())
            if len(clean_team) < 2:
                st.error("Please enter a valid team name (at least 2 characters).")
            elif uploaded_file is None:
                st.error("Please choose a prediction CSV file before submitting.")
            else:
                max_limit = int(get_setting("max_submissions_per_team", "0"))
                conn = get_db()
                team_count = conn.execute(
                    "SELECT COUNT(*) FROM submissions WHERE LOWER(TRIM(team_name)) = LOWER(?)",
                    (clean_team,),
                ).fetchone()[0]
                conn.close()

                if max_limit > 0 and team_count >= max_limit:
                    st.error(f"Team '{clean_team}' has reached the maximum submission limit ({max_limit}).")
                else:
                    with st.spinner("Validating CSV and evaluating predictions..."):
                        metrics, err = validate_and_evaluate(uploaded_file, gt_df)
                    if err:
                        st.error(f"Submission rejected: {err}")
                    else:
                        timestamp = datetime.now(timezone.utc).isoformat()
                        conn = get_db()
                        conn.execute(
                            """
                            INSERT INTO submissions (
                                team_name, accuracy, macro_precision, macro_recall, macro_f1,
                                per_class_json, confusion_matrix_json,
                                correct_predictions, incorrect_predictions, total_observations,
                                filename, submitted_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                clean_team,
                                metrics["accuracy"],
                                metrics["macro_precision"],
                                metrics["macro_recall"],
                                metrics["macro_f1"],
                                json.dumps(metrics["per_class"]),
                                json.dumps(metrics["confusion_matrix"]),
                                metrics["correct_predictions"],
                                metrics["incorrect_predictions"],
                                metrics["total_observations"],
                                uploaded_file.name,
                                timestamp,
                            ),
                        )
                        conn.commit()
                        conn.close()

                        st.success(f"Prediction evaluated successfully for **{clean_team}**!")

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Accuracy", f"{metrics['accuracy']:.2f}%")
                        m2.metric("Macro Precision", f"{metrics['macro_precision']:.2f}%")
                        m3.metric("Macro Recall", f"{metrics['macro_recall']:.2f}%")
                        m4.metric("Macro F1-Score", f"{metrics['macro_f1']:.2f}%")

                        st.info(
                            f"**Correct:** {metrics['correct_predictions']:,}  |  "
                            f"**Incorrect:** {metrics['incorrect_predictions']:,}  |  "
                            f"**Total Observations:** {metrics['total_observations']:,}"
                        )

                        col_l, col_r = st.columns(2)
                        with col_l:
                            st.subheader("Per-Class Metrics")
                            pc_rows = [
                                {
                                    "Class": f"Class {c}",
                                    "Precision": f"{metrics['per_class'][c]['precision']:.2f}%",
                                    "Recall": f"{metrics['per_class'][c]['recall']:.2f}%",
                                    "F1-Score": f"{metrics['per_class'][c]['f1']:.2f}%",
                                }
                                for c in ["0", "1", "2"]
                            ]
                            st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)

                        with col_r:
                            st.subheader("Confusion Matrix (3 x 3)")
                            cm_df = pd.DataFrame(
                                metrics["confusion_matrix"],
                                index=["Actual 0", "Actual 1", "Actual 2"],
                                columns=["Pred 0", "Pred 1", "Pred 2"],
                            )
                            st.dataframe(cm_df, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE: LEADERBOARD
# ---------------------------------------------------------------------------
elif page == "Leaderboard":
    col_t, col_b = st.columns([4, 1])
    with col_t:
        st.title("Competition Leaderboard")
        st.caption("Best valid submission per team. Sorted by Accuracy, then Macro F1-Score.")
    with col_b:
        st.button("Refresh", on_click=lambda: None, use_container_width=True)

    conn = get_db()
    rows = conn.execute(
        """
        SELECT team_name, accuracy, macro_f1, submitted_at
        FROM submissions
        ORDER BY accuracy DESC, macro_f1 DESC, submitted_at ASC
        """
    ).fetchall()
    conn.close()

    best_by_team = {}
    for r in rows:
        key = r["team_name"].strip().lower()
        if key not in best_by_team:
            best_by_team[key] = {
                "Team Name": r["team_name"],
                "Accuracy": f"{r['accuracy']:.2f}%",
                "Macro F1": f"{r['macro_f1']:.2f}%",
                "Submission Time (UTC)": r["submitted_at"][:19].replace("T", " "),
            }

    if not best_by_team:
        st.info("No valid submissions yet. Be the first team to submit!")
    else:
        lb_list = list(best_by_team.values())
        for idx, item in enumerate(lb_list, start=1):
            item["Rank"] = f"#{idx}"
        lb_df = pd.DataFrame(lb_list)[["Rank", "Team Name", "Accuracy", "Macro F1", "Submission Time (UTC)"]]
        st.dataframe(lb_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------------
elif page == "About":
    st.title("About the BDC Prediction Challenge")
    st.markdown(
        """
        This platform provides automated, impartial evaluation for the **SATria Data 2026**
        prediction challenge. All scoring happens securely on the backend against a confidential
        ground truth file of **1,458 observations**.

        ### Submission Requirements
        - CSV format with exactly two columns: `id` and `predicted`.
        - Exactly **1,458** rows with unique IDs from `1` to `1458`.
        - Prediction labels must be integers in `{0, 1, 2}` with no missing values.
        - Row ordering may differ — predictions are matched strictly by `id`.
        """
    )

# ---------------------------------------------------------------------------
# PAGE: ADMIN DASHBOARD
# ---------------------------------------------------------------------------
elif page == "Admin Dashboard":
    st.title("Admin Dashboard")
    if "admin_auth" not in st.session_state:
        st.session_state["admin_auth"] = False

    if not st.session_state["admin_auth"]:
        pwd = st.text_input("Administrator Password", type="password")
        if st.button("Sign In", type="primary"):
            if pwd == ADMIN_PASSWORD:
                st.session_state["admin_auth"] = True
                st.rerun()
            else:
                st.error("Incorrect administrator password.")
    else:
        if st.button("Logout"):
            st.session_state["admin_auth"] = False
            st.rerun()

        st.subheader("1. Ground Truth Management (Confidential)")
        gt_status = "Ready" if GROUND_TRUTH_PATH.exists() else "Not uploaded yet"
        st.write(f"**Current Ground Truth Status:** `{gt_status}`")
        gt_upload = st.file_uploader("Upload `submission_BDC True Score.csv` (1,458 rows)", type=["csv"], key="gt_up")
        if gt_upload is not None and st.button("Save Ground Truth Securely"):
            try:
                tmp_df = pd.read_csv(gt_upload)
                tmp_df.columns = [str(c).strip() for c in tmp_df.columns]
                if list(tmp_df.columns) != ["id", "predicted"] or len(tmp_df) != EXPECTED_ROWS:
                    st.error(f"Invalid ground truth file: must have columns `id,predicted` and exactly {EXPECTED_ROWS} rows.")
                else:
                    tmp_df.to_csv(GROUND_TRUTH_PATH, index=False)
                    st.success("Ground truth saved privately on the server!")
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to read ground truth CSV: {e}")

        st.subheader("2. Competition Settings")
        with st.form("admin_settings"):
            open_flag = st.checkbox("Competition Open for Submissions", value=is_active)
            max_limit = st.number_input("Max Submissions per Team (0 = unlimited)", min_value=0, value=int(get_setting("max_submissions_per_team", "0")))
            if st.form_submit_button("Save Settings", type="primary"):
                set_setting("competition_active", "true" if open_flag else "false")
                set_setting("max_submissions_per_team", str(int(max_limit)))
                st.success("Settings saved!")
                st.rerun()

        st.subheader("3. All Submissions & Export")
        conn = get_db()
        all_rows = conn.execute(
            """
            SELECT id, team_name, accuracy, macro_precision, macro_recall, macro_f1,
                   correct_predictions, incorrect_predictions, total_observations, filename, submitted_at
            FROM submissions
            ORDER BY submitted_at DESC
            """
        ).fetchall()
        conn.close()

        if not all_rows:
            st.info("No submissions yet.")
        else:
            all_df = pd.DataFrame([dict(r) for r in all_rows])
            st.dataframe(all_df, use_container_width=True, hide_index=True)

            csv_bytes = all_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export All Submissions to CSV",
                data=csv_bytes,
                file_name="bdc_submissions_export.csv",
                mime="text/csv",
            )

            del_id = st.number_input("Delete Submission by ID", min_value=1, step=1)
            if st.button("Delete Submission"):
                conn = get_db()
                cur = conn.execute("DELETE FROM submissions WHERE id = ?", (int(del_id),))
                conn.commit()
                conn.close()
                if cur.rowcount > 0:
                    st.success(f"Deleted submission #{int(del_id)}.")
                    st.rerun()
                else:
                    st.warning("Submission ID not found.")
