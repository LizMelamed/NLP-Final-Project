# deep_analysis.py
# -----------------------------------------------------------
# A) Per-question analysis (responses + questions.jsonl):
#    - Confidence: correct vs incorrect (per model)
#    - Accuracy vs difficulty (binned deciles w/ Wilson 95% CI)
#    - Accuracy by masechet (English), heatmap, hardest tables, chi-square (if SciPy)
#
# B) Summary figures from evaluation summaries in --evals_dir:
#    - Accuracy vs Confidence (bars)
#    - Attempt rate (bars)
#    - Calibration (scatter, 45° line)
#    - Avg generation time (bars)
#
# Requirements:
#   pip install pandas matplotlib
#   (optional) pip install scipy   # for p-values & chi-square
# -----------------------------------------------------------

import os
import json
import argparse
import math
from glob import glob
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Try SciPy; fall back gracefully if not present
try:
    from scipy.stats import pearsonr, chi2_contingency
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

def as_bool(s: pd.Series) -> pd.Series:
    """Robustly coerce a Series to boolean with NA→False."""
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(int).astype(bool)
    # strings like "true", "False", "correct", "1"
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "correct"])

# --------------------------- Matplotlib (paper-friendly) ---------------------------
plt.rcParams.update({
    "figure.dpi": 220,
    "savefig.dpi": 300,
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "font.family": "DejaVu Sans",  # decent Hebrew support
})

# --------------------------- Masechet mapping (Heb→Eng) ---------------------------
MASECHET_MAP = {
    "ברכות": "Berakhot",
    "תמורה": "Temurah",
    "שקלים": "Shekalim",
    "שבת": "Shabbat",
    "עירובין": "Eruvin",
    "פסחים": "Pesachim",
    "ראש השנה": "Rosh Hashanah",
    "יומא": "Yoma",
    "סוכה": "Sukkah",
    "ביצה": "Beitzah",
    "תענית": "Ta'anit",
    "מגילה": "Megillah",
    "מועד קטן": "Moed Katan",
    "חגיגה": "Chagigah",
    "יבמות": "Yabamot",
    "כתובות": "Ketubot",
    "נדרים": "Nedarim",
    "נזיר": "Nazir",
    "גיטין": "Gittin",
    "קידושין": "Kiddushin",
    "בא-קמא": "Bava Kamma",
    "בבא מציעא": "Bava Metzia",
    "בבא-בתרא": "Bava Batra",
    "סנהדרין": "Sanhedrin",
    "מכות": "Makkot",
    "שבועות": "Shevuot",
    "עבודה זרה": "Avodah Zarah",
    "הוריות": "Horayot",
    "זבחים": "Zevachim",
    "מנחות": "Menachot",
    "חולין": "Chullin",
    "נדה": "Niddah",
}
def masechet_en(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return name
    return MASECHET_MAP.get(name.strip(), name)

# --------------------------- Model name normalization ---------------------------
CANONICAL_NAMES = ["gpt 4o mini", "claude-3-haiku", "gemini-2.5-flash-pro", "dictaLM"]

def normalize_model_name(raw: str) -> str:
    if not raw:
        return raw
    s = raw.strip().lower()
    # direct matches
    if s in ["gpt_4o_mini", "gpt-4o-mini", "gpt 4o mini", "gpt-4o mini", "chatgpt_gpt_4o_mini", "gpt_4o_mini_responses"]:
        return "gpt 4o mini"
    if "claude" in s:
        return "claude-3-haiku"
    if "gemini" in s and ("flash" in s or "pro" in s or "2.5" in s):
        return "gemini-2.5-flash-pro"
    if "dicta" in s:
        return "dictaLM"
    # fallback: keep as-is but you’ll see it stand out if unrecognized
    return raw

# --------------------------- Utils ---------------------------
def ensure_dir(path: str): Path(path).mkdir(parents=True, exist_ok=True)

def normalize_confidence(val):
    """Normalize confidence to 0–100. Accepts 0..1, 0..10, 0..100, or strings like 'Confidence: 9'."""
    if val is None:
        return np.nan
    s = str(val).strip()
    try:
        x = float(s)
    except Exception:
        tokens = "".join(ch if (ch.isdigit() or ch in ".-") else " " for ch in s).split()
        if not tokens:
            return np.nan
        x = float(tokens[0])
    if 0 <= x <= 1:
        return x * 100.0
    if 0 < x <= 10:
        return x * 10.0
    return x

# --------------------------- Load questions JSONL ---------------------------
def load_questions_meta(jsonl_path: str) -> pd.DataFrame:
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = obj.get("id")
            md = obj.get("metadata", {}) if isinstance(obj.get("metadata", {}), dict) else {}
            rows.append({
                "id": qid,
                "difficulty_score": md.get("difficulty_score", np.nan),
                "masechet": md.get("masechet", None),
            })
    df = pd.DataFrame(rows).dropna(subset=["id"])
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df["difficulty_score"] = pd.to_numeric(df["difficulty_score"], errors="coerce")
    df["masechet_en"] = df["masechet"].apply(masechet_en)
    return df

# --------------------------- Parse responses files ---------------------------
def parse_responses_file(path: str, explicit_model_name: Optional[str] = None) -> Tuple[str, pd.DataFrame, Optional[dict], Optional[str]]:
    """Return (model_name, per_question_df, summary_dict, evaluation_date_str)."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    model_name = explicit_model_name
    rows: List[Dict[str, Any]] = []
    summary = None
    eval_date = None

    if isinstance(obj, dict) and "detailed_results" in obj:
        summary = obj.get("summary") or {}
        if not model_name:
            model_name = summary.get("model") or os.path.splitext(os.path.basename(path))[0]
        eval_date = summary.get("evaluation_date")
        detailed = obj.get("detailed_results", [])
        for rec in detailed:
            is_correct = rec.get("is_correct")
            if is_correct is None and "grade" in rec:
                is_correct = (str(rec["grade"]).strip().lower() == "correct")
            rows.append({
                "id": rec.get("id"),
                "is_correct": bool(is_correct) if is_correct is not None else False,
                "confidence": normalize_confidence(rec.get("confidence")),
            })
    elif isinstance(obj, list):
        if not model_name:
            model_name = os.path.splitext(os.path.basename(path))[0]
        for rec in obj:
            is_correct = rec.get("is_correct")
            if is_correct is None and "grade" in rec:
                is_correct = (str(rec["grade"]).strip().lower() == "correct")
            rows.append({
                "id": rec.get("id"),
                "is_correct": bool(is_correct) if is_correct is not None else False,
                "confidence": normalize_confidence(rec.get("confidence")),
            })
    else:
        raise ValueError(f"Unrecognized responses structure in {path}")

    df = pd.DataFrame(rows).dropna(subset=["id"])
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    return model_name, df, summary, eval_date

def load_all_responses(responses_dir: str, model_name: Optional[str]) -> Dict[str, pd.DataFrame]:
    """Returns dict[canonical_model_name] -> per-question DataFrame (merged later)."""
    models: Dict[str, pd.DataFrame] = {}
    files = sorted(glob(os.path.join(responses_dir, "*.json")))
    if not files:
        raise ValueError(f"No .json files found in {responses_dir}")

    for p in files:
        try:
            mname_raw, df, _summary, _ed = parse_responses_file(p, explicit_model_name=model_name)
            cname = normalize_model_name(mname_raw)
            print(f"[{cname}] loaded {len(df)} rows from {os.path.basename(p)}")
            if cname not in models or models[cname].empty:
                models[cname] = df.copy()
            else:
                models[cname] = pd.concat([models[cname], df], ignore_index=True)
        except Exception as e:
            print(f"[WARN] Failed to parse {p}: {e}")
    return models
# --------------------------- Summaries from responses_dir ---------------------------
def load_summaries_from_responses(responses_dir: str) -> List[dict]:
    """Pick the newest summary per canonical model from the same responses_dir."""
    chosen: Dict[str, dict] = {}
    files = sorted(glob(os.path.join(responses_dir, "*.json")))
    for p in files:
        try:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if not isinstance(obj, dict) or "summary" not in obj:
                continue
            s = obj["summary"]
            raw_name = s.get("model")
            if not raw_name:
                continue
            cname = normalize_model_name(raw_name)
            metrics = s.get("metrics", {})
            ed = s.get("evaluation_date")
            # pick newest by evaluation_date (fallback to mtime)
            when = None
            if isinstance(ed, str):
                try:
                    when = datetime.fromisoformat(ed)
                except Exception:
                    when = None
            if when is None:
                when = datetime.fromtimestamp(os.path.getmtime(p))
            if cname not in chosen or when > chosen[cname]["_when"]:
                chosen[cname] = {
                    "model": cname,
                    "metrics": metrics,
                    "_when": when
                }
        except Exception as e:
            print(f"[WARN] Could not read summary from {p}: {e}")
    # strip helper key
    out = []
    for v in chosen.values():
        v.pop("_when", None)
        out.append(v)
    # keep only the 4 canonical names if present
    out = [e for e in out if e["model"] in CANONICAL_NAMES]
    # stable order by canonical list
    order_map = {name: i for i, name in enumerate(CANONICAL_NAMES)}
    out.sort(key=lambda x: order_map.get(x["model"], 999))
    return out

# --------------------------- Plot helpers ---------------------------
MODEL_COLORS = {"gemini-2.5-flash-pro": "#34A853", "gpt 4o mini": "#6E6E6E",
                "claude-3-haiku": "#FF7F0E", "dictaLM": "#1F77B4"}

def get_model_color(model_name):
    return MODEL_COLORS.get(model_name, "#999999")

def add_bar_labels(bars, decimals=1, suffix="%"):
    for bar in bars:
        h = bar.get_height()
        plt.annotate(f"{h:.{decimals}f}{suffix}",
                     xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=12, weight="bold")

def plot_bar(labels, values, title, ylabel, outpath):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(labels, values)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("")
    for i, v in enumerate(values):
        txt = f"{v:.2f}" if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else str(v)
        ax.text(i, (v if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else 0), txt, ha="center", va="bottom")
    plt.tight_layout(); fig.savefig(outpath); plt.close(fig)

# ---------- Difficulty bins ----------
def make_difficulty_bins(series: pd.Series) -> pd.Categorical:
    edges = np.arange(0.0, 1.000001, 0.1)
    labels = [f"[{edges[i]:.1f}–{edges[i+1]:.1f}{')' if i < len(edges)-2 else ']'}" for i in range(len(edges)-1)]
    return pd.cut(series, bins=edges, labels=labels, include_lowest=True, right=False)

def difficulty_bin_counts_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["difficulty_score", "is_correct"]].dropna(subset=["difficulty_score"]).copy()
    d["is_correct"] = as_bool(d["is_correct"])
    if d.empty:
        return pd.DataFrame(columns=["bin", "incorrect", "correct", "total", "accuracy"])
    d = d.assign(bin=make_difficulty_bins(d["difficulty_score"]))
    ct = (
        d.groupby("bin", observed=False)["is_correct"]
         .value_counts()
         .unstack(fill_value=0)
    )
    incorrect = ct.get(False, pd.Series(0, index=ct.index))
    correct   = ct.get(True,  pd.Series(0, index=ct.index))
    total = incorrect + correct
    acc = correct / total.replace(0, np.nan)
    out = pd.DataFrame({
        "bin": ct.index.astype(str),
        "incorrect": incorrect.values,
        "correct": correct.values,
        "total": total.values,
        "accuracy": acc.values
    })
    return out

def plot_difficulty_bin_stacked(df_counts: pd.DataFrame, title: str, outpath: str):
    if df_counts.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title(title); ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        plt.tight_layout(); fig.savefig(outpath); plt.close(fig); return
    bins = df_counts["bin"].astype(str).tolist()
    incorrect = df_counts["incorrect"].values
    correct = df_counts["correct"].values
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x, incorrect, label="Incorrect", color="#d62728", edgecolor="black", linewidth=1)
    ax.bar(x, correct, bottom=incorrect, label="Correct", color="#2ca02c", edgecolor="black", linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(bins, rotation=45, ha="right")
    ax.set_ylabel("Count"); ax.set_title(title); ax.legend()
    for i in range(len(bins)):
        tot = incorrect[i] + correct[i]
        ax.text(i, tot + max(1, 0.02*max(tot,1)), str(int(tot)), ha="center", va="bottom", fontsize=10)
    plt.tight_layout(); fig.savefig(outpath); plt.close(fig)

# --------------------------- Summary charts (from responses_dir) ---------------------------
def plot_accuracy_vs_confidence_from_responses(responses_dir: str, out_dir: str):
    evals = load_summaries_from_responses(responses_dir)
    if not evals:
        print(f"[INFO] No summaries found in {responses_dir} for summary charts.")
        return
    models = [e["model"] for e in evals]
    accuracies = [e["metrics"]["overall_correct"] * 100 for e in evals]
    confidences = [e["metrics"]["avg_confidence"] * 10 for e in evals]
    x = np.arange(len(models)); width = 0.35
    plt.figure(figsize=(14, 7))
    bars1 = plt.bar(x - width/2, accuracies, width, label="Accuracy",
                    color=[get_model_color(m) for m in models], edgecolor="black", linewidth=1.5)
    bars2 = plt.bar(x + width/2, confidences, width, label="Confidence",
                    color=[get_model_color(m) for m in models], edgecolor="black", linewidth=1.5)
    add_bar_labels(bars1); add_bar_labels(bars2)
    ax = plt.gca()
    ax.set_xticks(x); ax.set_xticklabels([f"{m}\nAccuracy | Confidence" for m in models], rotation=0, ha="center")
    plt.ylabel("Percentage (%)"); plt.title("Model Accuracy vs Confidence"); plt.legend()
    for spine in ax.spines.values(): spine.set_edgecolor("black"); spine.set_linewidth(1.5)
    plt.tight_layout(); plt.savefig(f"{out_dir}/accuracy_vs_confidence.png", dpi=300); plt.close()

def plot_attempt_rate_from_responses(responses_dir: str, out_dir: str):
    evals = load_summaries_from_responses(responses_dir)
    if not evals: return
    models = [e["model"] for e in evals]
    attempt_rate = [e["metrics"]["attempt_rate"] * 100 for e in evals]
    plt.figure(figsize=(12, 6))
    bars = plt.bar(models, attempt_rate, color=[get_model_color(m) for m in models])
    add_bar_labels(bars)
    plt.ylabel("Attempt Rate (%)"); plt.title("Attempt Rate by Model")
    plt.xticks(rotation=0, ha="center"); plt.tight_layout()
    plt.savefig(f"{out_dir}/attempt_rate.png", dpi=300); plt.close()

def plot_generation_time_from_responses(responses_dir: str, out_dir: str):
    evals = load_summaries_from_responses(responses_dir)
    if not evals: return
    models = [e["model"] for e in evals]
    times = [e["metrics"]["avg_generation_time"] for e in evals]
    plt.figure(figsize=(12, 6))
    bars = plt.bar(models, times, color=[get_model_color(m) for m in models])
    for bar, m in zip(bars, models):
        h = bar.get_height()
        plt.annotate(f"{h:.2f}s", xy=(bar.get_x()+bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=12, weight="bold")
    plt.ylabel("Average Generation Time (s)"); plt.title("Efficiency of Models (Latency)")
    plt.xticks(rotation=0, ha="center"); plt.tight_layout()
    plt.savefig(f"{out_dir}/generation_time.png", dpi=300); plt.close()

def plot_calibration_from_responses(responses_dir: str, out_dir: str):
    evals = load_summaries_from_responses(responses_dir)
    if not evals: return
    models = [e["model"] for e in evals]
    accuracy = [e["metrics"]["overall_correct"] * 100 for e in evals]
    confidence = [e["metrics"]["avg_confidence"] * 10 for e in evals]
    plt.figure(figsize=(8, 8))
    for i, model in enumerate(models):
        color = get_model_color(model)
        plt.scatter(confidence[i], accuracy[i], s=150, c=color, edgecolors="black", label=model)
        plt.text(confidence[i] + 1, accuracy[i], model, fontsize=12, weight="bold")
    plt.plot([0, 100], [0, 100], "--", color="gray", label="Perfect Calibration")
    plt.xlabel("Average Confidence (%)"); plt.ylabel("Accuracy (%)")
    plt.title("Model Calibration: Confidence vs Accuracy")
    plt.grid(alpha=0.3); plt.legend(fontsize=12, loc="lower right"); plt.tight_layout()
    plt.savefig(f"{out_dir}/calibration.png", dpi=300); plt.close()

# --------------------------- Per-question pipeline ---------------------------
def run_per_question(responses_dir: str, questions_jsonl: Optional[str], out_dir: str, model_name: Optional[str]):
    ensure_dir(out_dir)

    # Load metadata
    if not questions_jsonl:
        print("[INFO] Skipping per-question analysis (no --questions_jsonl).")
        return
    meta_df = load_questions_meta(questions_jsonl)
    print(f"[meta] rows={len(meta_df)} with_masechet_en={meta_df['masechet_en'].notna().sum()} with_difficulty={meta_df['difficulty_score'].notna().sum()}")

    # Load responses and merge by ID
    models = load_all_responses(responses_dir, model_name)
    for model, df in list(models.items()):
        merged = df.merge(meta_df, on="id", how="left")
        merged["masechet_en"] = merged["masechet_en"].apply(lambda x: x if isinstance(x, str) and x.strip() else np.nan)
        models[model] = merged
        print(f"[{model}] after join: rows={len(merged)} | with_masechet_en={merged['masechet_en'].notna().sum()} | with_difficulty={merged['difficulty_score'].notna().sum()}")

    # 1) Confidence bars + CSV
    conf_rows = []
    for model, df in models.items():
        mask_correct = as_bool(df["is_correct"])
        conf_correct = df.loc[mask_correct, "confidence"].dropna().astype(float).values
        conf_incorrect = df.loc[~mask_correct, "confidence"].dropna().astype(float).values
        mean_c = float(np.nanmean(conf_correct)) if conf_correct.size else np.nan
        mean_i = float(np.nanmean(conf_incorrect)) if conf_incorrect.size else np.nan
        conf_rows.append({
            "model": model,
            "avg_confidence_correct": mean_c,
            "avg_confidence_incorrect": mean_i,
            "n_correct_with_conf": int(conf_correct.size),
            "n_incorrect_with_conf": int(conf_incorrect.size),
        })
        plot_bar(["Correct", "Incorrect"],
                 [mean_c if np.isfinite(mean_c) else 0, mean_i if np.isfinite(mean_i) else 0],
                 f"{model}: Avg Confidence by Correctness",
                 "Average Confidence (0–100)",
                 os.path.join(out_dir, f"{model}__confidence_bar.png"))
    pd.DataFrame(conf_rows).sort_values("model").to_csv(
        os.path.join(out_dir, "confidence_summary.csv"), index=False, encoding="utf-8"
    )

    # 2) Difficulty bin counts (per model + pooled)
    all_counts_rows = []
    for model, df in models.items():
        tbl = difficulty_bin_counts_table(df)
        tbl.to_csv(os.path.join(out_dir, f"{model}__difficulty_bin_counts.csv"), index=False, encoding="utf-8")
        plot_difficulty_bin_stacked(tbl, f"{model}: Answers per Difficulty Bin", os.path.join(out_dir, f"{model}__difficulty_bin_counts.png"))
        for _, r in tbl.iterrows():
            all_counts_rows.append({
                "model": model,
                "bin": r["bin"],
                "incorrect": int(r["incorrect"]),
                "correct": int(r["correct"]),
                "total": int(r["total"]),
                "accuracy": float(r["accuracy"]) if pd.notna(r["accuracy"]) else np.nan
            })
    if all_counts_rows:
        df_all = pd.DataFrame(all_counts_rows)
        df_all.sort_values(["model", "bin"]).to_csv(os.path.join(out_dir, "ALL_MODELS__difficulty_bin_counts_long.csv"),
                                                    index=False, encoding="utf-8")
        pooled = df_all.groupby("bin", as_index=False).agg(
            incorrect=("incorrect", "sum"),
            correct=("correct", "sum"),
            total=("total", "sum")
        )
        pooled["accuracy"] = pooled["correct"] / pooled["total"].replace(0, np.nan)
        pooled.sort_values("bin").to_csv(os.path.join(out_dir, "ALL_MODELS__difficulty_bin_counts.csv"),
                                         index=False, encoding="utf-8")
        plot_difficulty_bin_stacked(pooled, "All Models: Answers per Difficulty Bin",
                                    os.path.join(out_dir, "ALL_MODELS__difficulty_bin_counts.png"))
    else:
        print("[INFO] No difficulty data found to bin.")

    # 3) Masechet accuracy (English) + heatmap + hardest + chi-square
    acc_tables = {}
    hardest_rows = []
    all_masechet = set()
    for model, df in models.items():
        g = df.dropna(subset=["masechet_en"]).assign(is_correct=as_bool(df["is_correct"])).groupby("masechet_en")["is_correct"].mean().sort_values(ascending=False)
        acc_tables[model] = g
        all_masechet.update(g.index.tolist())
        if not g.empty:
            hardest = g.idxmin()
            hardest_rows.append({
                "model": model,
                "hardest_masechet": hardest,
                "accuracy": float(g.loc[hardest]),
                "n_questions": int(df.loc[df["masechet_en"] == hardest].shape[0])
            })
            # per-model bar
            s = g.dropna()
            fig, ax = plt.subplots(figsize=(12, 6))
            s.plot(kind="bar", ax=ax)
            ax.set_title(f"{model}: Accuracy by Masechet"); ax.set_ylabel("Accuracy"); ax.set_xlabel("Masechet"); ax.set_ylim(0, 1)
            for i, v in enumerate(s.values):
                ax.text(i, min(0.98, v + 0.01), f"{v:.2f}", ha="center", va="bottom")
            plt.xticks(rotation=45, ha="right"); plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{model}__masechet_accuracy.png")); plt.close(fig)

    all_masechet = sorted([m for m in all_masechet if m not in [None, ""]])
    if acc_tables and all_masechet:
        heat = pd.DataFrame(index=sorted(acc_tables.keys()), columns=all_masechet, dtype=float)
        for model, s in acc_tables.items():
            for m in s.index:
                heat.loc[model, m] = s.loc[m]
        heat.to_csv(os.path.join(out_dir, "masechet_accuracy_by_model.csv"), encoding="utf-8")
        # Heatmap
        data = heat.values.astype(float)
        fig_w = max(10, 0.6 * max(1, len(heat.columns)))
        fig_h = max(6, 0.6 * max(1, len(heat.index)))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        im = ax.imshow(data, aspect="auto", vmin=0, vmax=1)
        ax.set_title("Accuracy by Masechet (rows=models, cols=masechet)")
        ax.set_xlabel("Masechet"); ax.set_ylabel("Model")
        ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
        cbar = fig.colorbar(im, ax=ax); cbar.set_label("Accuracy")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "HEATMAP__masechet_accuracy.png")); plt.close(fig)
    else:
        pd.DataFrame().to_csv(os.path.join(out_dir, "masechet_accuracy_by_model.csv"),
                              index=False, encoding="utf-8")

    cols = ["model", "hardest_masechet", "accuracy", "n_questions"]
    df_hr = pd.DataFrame(hardest_rows, columns=cols)
    out_path = os.path.join(out_dir, "hardest_masechet_per_model.csv")
    if not df_hr.empty:
        df_hr.sort_values("model").to_csv(out_path, index=False, encoding="utf-8")
    else:
        pd.DataFrame(columns=cols).to_csv(out_path, index=False, encoding="utf-8")
        print("[INFO] No 'masechet' found — wrote empty hardest_masechet_per_model.csv")

    # chi-square on pooled if SciPy
    if SCIPY_OK and len(models) >= 2:
        combined_m = pd.concat(
            [df.assign(model=name, is_correct=as_bool(df["is_correct"]))[["model","masechet_en","is_correct"]]
            for name, df in models.items()],
            ignore_index=True
        ).dropna(subset=["masechet_en"])
        chi_rows = []
        for m, sub in combined_m.groupby("masechet_en"):
            contingency = pd.crosstab(sub["model"], sub["is_correct"])
            if contingency.shape[0] >= 2 and contingency.shape[1] == 2:
                try:
                    chi2, p, dof, _ = chi2_contingency(contingency)
                    chi_rows.append({"masechet": m, "chi2": chi2, "p_value": p, "dof": dof, "n": int(sub.shape[0])})
                except Exception:
                    pass
        if chi_rows:
            pd.DataFrame(chi_rows).sort_values("p_value").to_csv(
                os.path.join(out_dir, "masechet_model_association_chi2.csv"),
                index=False, encoding="utf-8"
            )

# --------------------------- CLI ---------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses_dir", type=str, required=True, help="Folder of responses JSONs (contains per-question + summary)")
    ap.add_argument("--questions_jsonl", type=str, help="Path to questions JSONL (with metadata)")
    ap.add_argument("--out_dir", type=str, default="outputs", help="Folder to write charts and tables")
    ap.add_argument("--model_name", type=str, default=None, help="Force model name if responses lack summary.model")
    ap.add_argument("--skip_per_question", action="store_true", help="Skip per-question analysis")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    # Per-question analysis (if requested + questions provided)
    if not args.skip_per_question and args.questions_jsonl:
        run_per_question(args.responses_dir, args.questions_jsonl, args.out_dir, args.model_name)
    elif not args.skip_per_question and not args.questions_jsonl:
        print("[INFO] Per-question analysis skipped (no --questions_jsonl).")

    # Summary figs — always try, using summaries found in the SAME responses_dir
    plot_accuracy_vs_confidence_from_responses(args.responses_dir, args.out_dir)
    plot_attempt_rate_from_responses(args.responses_dir, args.out_dir)
    plot_calibration_from_responses(args.responses_dir, args.out_dir)
    plot_generation_time_from_responses(args.responses_dir, args.out_dir)
    print(f"✅ Done. See '{args.out_dir}/' for CSVs and figures.")
