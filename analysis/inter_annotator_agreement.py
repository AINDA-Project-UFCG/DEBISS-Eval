"""
DEBISS-eval: inter-annotator agreement among the five expert judges.

Reproduces Table 5 of the paper (ICC(2,1), ICC(2,k), ICC(3,k),
Krippendorff's alpha, mean pairwise Spearman and Pearson correlations).

Usage (from the repository root):
    python analysis/inter_annotator_agreement.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: Same parser that worked
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
FILE_PATH = ROOT / "data" / "expert_evaluations" / "judges_evaluation.xlsx"

LABEL_TO_NUM = {
    "Muito ruim": 1,
    "Ruim": 2,
    "Regular": 3,
    "Bom": 4,
    "Muito bom": 5
}

CRITERIA = [
    "Organização e clareza",
    "Uso de exemplos",
    "Argumentação",
    "Coerência",
    "Persuasão",
    "Engajamento",
    "Adaptabilidade",
    "Preparação",
    "Domínio do tema"
]

MAX_DEBATERS = 5

def parse_evaluations(file_path):
    df = pd.read_excel(file_path)
    records = []
    for idx, row in df.iterrows():
        try:
            debate_id = int(row.iloc[1])
        except:
            continue
        judge_id = int(row.iloc[57])
        col_offset = 3
        for deb in range(1, MAX_DEBATERS + 1):
            if deb >= 4:
                has = row.iloc[col_offset]
                if pd.isna(has) or str(has).strip() == "Não":
                    break
                col_offset += 1
            for ci, crit in enumerate(CRITERIA):
                try:
                    val = row.iloc[col_offset + ci]
                    if pd.isna(val):
                        continue
                    num = LABEL_TO_NUM.get(str(val).strip())
                    if num is not None:
                        records.append({
                            "judge_id": judge_id,
                            "debate_id": debate_id,
                            "debater_id": deb,
                            "criterion": crit,
                            "score": num
                        })
                except IndexError:
                    break
            col_offset += 10
    return pd.DataFrame(records)

eval_df = parse_evaluations(FILE_PATH)
print(f"Records: {len(eval_df)}, Debates: "
      f"{eval_df['debate_id'].nunique()}, "
      f"Judges: {eval_df['judge_id'].nunique()}")

# ============================================================
# STEP 2: Manual ICC calculation (no pingouin needed)
# ============================================================

def compute_icc(matrix):
    """
    Compute ICC variants from a (targets x raters) matrix.
    
    Input: numpy array of shape (n_targets, k_raters)
           No NaN allowed.
    
    Returns dict with ICC1, ICC1k, ICC2, ICC2k, ICC3, ICC3k
    
    Based on Shrout & Fleiss (1979) definitions:
      ICC(1,1) = one-way random, single
      ICC(1,k) = one-way random, average
      ICC(2,1) = two-way random, single, absolute
      ICC(2,k) = two-way random, average, absolute
      ICC(3,1) = two-way mixed, single, consistency
      ICC(3,k) = two-way mixed, average, consistency
    """
    n, k = matrix.shape  # n=targets, k=raters
    
    grand_mean = matrix.mean()
    row_means = matrix.mean(axis=1)  # target means
    col_means = matrix.mean(axis=0)  # rater means
    
    # Sum of Squares
    SS_total = np.sum((matrix - grand_mean) ** 2)
    SS_rows = k * np.sum((row_means - grand_mean) ** 2)
    SS_cols = n * np.sum((col_means - grand_mean) ** 2)
    SS_within = SS_total - SS_rows
    SS_error = SS_total - SS_rows - SS_cols
    
    # Degrees of freedom
    df_rows = n - 1
    df_cols = k - 1
    df_error = (n - 1) * (k - 1)
    df_within = n * (k - 1)
    
    # Mean Squares
    MS_rows = SS_rows / df_rows
    MS_cols = SS_cols / df_cols
    MS_error = SS_error / df_error
    MS_within = SS_within / df_within
    
    # ICC(1,1): One-way random, single
    icc1 = (MS_rows - MS_within) / (
        MS_rows + (k - 1) * MS_within
    )
    
    # ICC(1,k): One-way random, average
    icc1k = (MS_rows - MS_within) / MS_rows
    
    # ICC(2,1): Two-way random, single, absolute
    icc2 = (MS_rows - MS_error) / (
        MS_rows + (k - 1) * MS_error + 
        k * (MS_cols - MS_error) / n
    )
    
    # ICC(2,k): Two-way random, average, absolute
    icc2k = (MS_rows - MS_error) / (
        MS_rows + (MS_cols - MS_error) / n
    )
    
    # ICC(3,1): Two-way mixed, single, consistency
    icc3 = (MS_rows - MS_error) / (
        MS_rows + (k - 1) * MS_error
    )
    
    # ICC(3,k): Two-way mixed, average, consistency
    icc3k = (MS_rows - MS_error) / MS_rows
    
    return {
        "ICC(1,1)": round(icc1, 3),
        "ICC(1,k)": round(icc1k, 3),
        "ICC(2,1)": round(icc2, 3),
        "ICC(2,k)": round(icc2k, 3),
        "ICC(3,1)": round(icc3, 3),
        "ICC(3,k)": round(icc3k, 3),
        "n_targets": n,
        "k_raters": k,
        "MS_rows": round(MS_rows, 4),
        "MS_cols": round(MS_cols, 4),
        "MS_error": round(MS_error, 4),
    }


def get_icc_for_criterion(data, criterion=None):
    """
    Build the (targets x raters) matrix and compute ICC.
    """
    if criterion:
        subset = data[data["criterion"] == criterion].copy()
    else:
        # Overall: mean across all criteria per judge/debater
        subset = data.groupby(
            ["judge_id", "debate_id", "debater_id"]
        )["score"].mean().reset_index()
    
    subset["target_id"] = (
        subset["debate_id"].astype(str) + "_" +
        subset["debater_id"].astype(str)
    )
    
    pivot = subset.pivot_table(
        index="target_id",
        columns="judge_id",
        values="score",
        aggfunc="mean"
    )
    
    # Keep only rows with all 5 judges
    pivot_clean = pivot.dropna()
    
    if pivot_clean.shape[0] < 2:
        return None
    
    matrix = pivot_clean.values
    return compute_icc(matrix)


# ============================================================
# STEP 3: Run ICC for all criteria + overall
# ============================================================

print("\n" + "=" * 70)
print("ICC RESULTS (Shrout & Fleiss, 1979)")
print("=" * 70)

header = (f"{'Criterion':<25} {'ICC(1,1)':>8} {'ICC(1,k)':>8} "
          f"{'ICC(2,1)':>8} {'ICC(2,k)':>8} {'ICC(3,1)':>8} "
          f"{'ICC(3,k)':>8} {'n':>4} {'k':>3}")
print(header)
print("-" * len(header))

icc_results = []

for criterion in CRITERIA + [None]:
    label = criterion if criterion else "OVERALL"
    result = get_icc_for_criterion(eval_df, criterion)
    
    if result:
        print(f"{label:<25} "
              f"{result['ICC(1,1)']:>8.3f} "
              f"{result['ICC(1,k)']:>8.3f} "
              f"{result['ICC(2,1)']:>8.3f} "
              f"{result['ICC(2,k)']:>8.3f} "
              f"{result['ICC(3,1)']:>8.3f} "
              f"{result['ICC(3,k)']:>8.3f} "
              f"{result['n_targets']:>4} "
              f"{result['k_raters']:>3}")
        
        icc_results.append({
            "Criterion": label,
            **{k: v for k, v in result.items() 
               if k.startswith("ICC")}
        })
    else:
        print(f"{label:<25} -- INSUFFICIENT DATA --")


# ============================================================
# STEP 5: Merge with Krippendorff/Spearman/Pearson and
#          generate complete LaTeX table
# ============================================================

# Krippendorff and correlations from your previous run
import krippendorff as kripp_lib
from scipy.stats import spearmanr, pearsonr

def calc_kripp(data, criterion=None):
    if criterion:
        subset = data[data["criterion"] == criterion].copy()
    else:
        subset = data.groupby(
            ["judge_id", "debate_id", "debater_id"]
        )["score"].mean().reset_index()
    subset["target_id"] = (
        subset["debate_id"].astype(str) + "_" +
        subset["debater_id"].astype(str)
    )
    pivot = subset.pivot_table(
        index="judge_id", columns="target_id", values="score"
    )
    try:
        return round(kripp_lib.alpha(
            reliability_data=pivot.values,
            level_of_measurement="ordinal"
        ), 3)
    except:
        return None

def calc_corr(data, criterion=None):
    if criterion:
        subset = data[data["criterion"] == criterion].copy()
    else:
        subset = data.groupby(
            ["judge_id", "debate_id", "debater_id"]
        )["score"].mean().reset_index()
    subset["target_id"] = (
        subset["debate_id"].astype(str) + "_" +
        subset["debater_id"].astype(str)
    )
    pivot = subset.pivot_table(
        index="target_id", columns="judge_id", values="score"
    ).dropna()
    judges = pivot.columns.tolist()
    sp_vals, pe_vals = [], []
    for j1, j2 in combinations(judges, 2):
        v = pivot[[j1, j2]].dropna()
        if len(v) > 2:
            rho, _ = spearmanr(v[j1], v[j2])
            r, _ = pearsonr(v[j1], v[j2])
            sp_vals.append(rho)
            pe_vals.append(r)
    return (
        round(np.mean(sp_vals), 3) if sp_vals else None,
        round(np.mean(pe_vals), 3) if pe_vals else None
    )

# Build complete table
print("\n" + "=" * 70)
print("COMPLETE LATEX TABLE")
print("=" * 70)

all_rows = []
for criterion in CRITERIA + [None]:
    label = criterion if criterion else "OVERALL"
    icc = get_icc_for_criterion(eval_df, criterion)
    kr = calc_kripp(eval_df, criterion)
    sp, pe = calc_corr(eval_df, criterion)
    
    all_rows.append({
        "label": label,
        "icc21": icc["ICC(2,1)"] if icc else None,
        "icc2k": icc["ICC(2,k)"] if icc else None,
        "icc3k": icc["ICC(3,k)"] if icc else None,
        "kripp": kr,
        "spearman": sp,
        "pearson": pe,
    })

def fmt(v):
    return f"{v:.3f}" if v is not None else "--"

print(r"""
\begin{table*}[t]
\centering
\caption{Inter-annotator agreement among the five expert 
judges, reported per evaluation criterion and overall 
(mean score across all criteria). ICC(2,1): two-way random, 
single measures, absolute agreement. ICC(2,k): two-way 
random, average measures, absolute agreement. ICC(3,k): 
two-way mixed, average measures, consistency.}
\label{tab:iaa_detailed}
\begin{tabular}{lcccccc}
\toprule
\textbf{Criterion} & \textbf{ICC(2,1)} & \textbf{ICC(2,k)} 
& \textbf{ICC(3,k)} & \textbf{Kripp. $\alpha$} & 
\textbf{Spearman $\rho$} & \textbf{Pearson $r$} \\
\midrule""")

for row in all_rows:
    name = row["label"]
    if name == "OVERALL":
        print(r"\midrule")
        name = r"\textbf{Overall}"
    print(f"{name} & {fmt(row['icc21'])} & "
          f"{fmt(row['icc2k'])} & {fmt(row['icc3k'])} & "
          f"{fmt(row['kripp'])} & {fmt(row['spearman'])} & "
          f"{fmt(row['pearson'])} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table*}""")
