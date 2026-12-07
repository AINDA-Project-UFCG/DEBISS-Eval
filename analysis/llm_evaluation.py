"""
DEBISS-eval: evaluation of LLM debate assessments.

Reproduces the following results of the paper:
  - Table 7   intra-run consistency across the three runs
  - Table 8   Friedman tests
  - Table 9   pairwise Wilcoxon tests with Benjamini-Hochberg (FDR) correction
  - Tables 10-11  LLM rankings vs. expert consensus (hard / soft vote)
  - Table 12  participant self-assessments vs. expert consensus
  - Table 13  LLM rankings vs. participant self-assessments
  - Table 14  mean metrics per instruction (hard vote)

Usage (from the repository root):
    python analysis/llm_evaluation.py
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import (wilcoxon, friedmanchisquare, 
                          kendalltau, spearmanr)
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "llm_experiments" / "outputs"
JUDGES_FILE = ROOT / "data" / "expert_evaluations" / "judges_evaluation.xlsx"

LABEL_TO_NUM = {
    "Muito ruim": 1, "Ruim": 2, "Regular": 3,
    "Bom": 4, "Muito bom": 5
}

CRITERIA = [
    "Organização e clareza", "Uso de exemplos",
    "Argumentação", "Coerência", "Persuasão",
    "Engajamento", "Adaptabilidade", "Preparação",
    "Domínio do tema"
]

MAX_DEBATERS = 5

# ============================================================
# STEP 1: Parse judges evaluation (same as before)
# ============================================================

def parse_judges(file_path):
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
                            "debater_num": deb,
                            "criterion": crit,
                            "score": num
                        })
                except IndexError:
                    break
            col_offset += 10
    return pd.DataFrame(records)

print("Parsing judges evaluation...")
judges_df = parse_judges(JUDGES_FILE)
print(f"Judge records: {len(judges_df)}")

# ============================================================
# STEP 2: Compute expert consensus rankings
# ============================================================

def compute_expert_rankings(judges_df):
    """
    Compute hard vote and soft vote consensus rankings.
    
    Hard vote: each judge ranks independently, consensus 
    by majority/average of ranks.
    Soft vote: average raw scores, then rank.
    """
    # Mean score per debater per judge (across criteria)
    judge_means = judges_df.groupby(
        ["debate_id", "judge_id", "debater_num"]
    )["score"].mean().reset_index()
    
    # --- SOFT VOTE ---
    # Average scores across all judges, then rank
    soft_scores = judge_means.groupby(
        ["debate_id", "debater_num"]
    )["score"].mean().reset_index()
    
    soft_rankings = {}
    for debate_id in soft_scores["debate_id"].unique():
        sub = soft_scores[
            soft_scores["debate_id"] == debate_id
        ].sort_values("score", ascending=False)
        
        rankings = {}
        rank = 1
        prev_score = None
        for i, (_, row) in enumerate(sub.iterrows()):
            if prev_score is not None and \
               row["score"] < prev_score:
                rank = i + 1
            rankings[int(row["debater_num"])] = rank
            prev_score = row["score"]
        
        soft_rankings[int(debate_id)] = rankings
    
    # --- HARD VOTE ---
    # Each judge ranks independently, then average ranks
    hard_rankings = {}
    for debate_id in judge_means["debate_id"].unique():
        debate_data = judge_means[
            judge_means["debate_id"] == debate_id
        ]
        
        # Get each judge's ranking
        judge_ranks = {}
        for judge_id in debate_data["judge_id"].unique():
            j_data = debate_data[
                debate_data["judge_id"] == judge_id
            ].sort_values("score", ascending=False)
            
            ranks = {}
            rank = 1
            prev_score = None
            for i, (_, row) in enumerate(j_data.iterrows()):
                if prev_score is not None and \
                   row["score"] < prev_score:
                    rank = i + 1
                ranks[int(row["debater_num"])] = rank
                prev_score = row["score"]
            
            judge_ranks[judge_id] = ranks
        
        # Average ranks across judges
        debaters = debate_data["debater_num"].unique()
        avg_ranks = {}
        for deb in debaters:
            deb_ranks = [
                judge_ranks[j].get(int(deb), 99)
                for j in judge_ranks
            ]
            avg_ranks[int(deb)] = np.mean(deb_ranks)
        
        # Re-rank based on average ranks
        sorted_debs = sorted(
            avg_ranks.keys(), 
            key=lambda x: avg_ranks[x]
        )
        final_ranks = {}
        rank = 1
        prev_avg = None
        for i, deb in enumerate(sorted_debs):
            if prev_avg is not None and \
               avg_ranks[deb] > prev_avg:
                rank = i + 1
            final_ranks[deb] = rank
            prev_avg = avg_ranks[deb]
        
        hard_rankings[int(debate_id)] = final_ranks
    
    return hard_rankings, soft_rankings

hard_rankings, soft_rankings = compute_expert_rankings(
    judges_df
)

print("\nExpert Hard Vote Rankings:")
for d in sorted(hard_rankings.keys()):
    print(f"  Debate {d}: {hard_rankings[d]}")

print("\nExpert Soft Vote Rankings:")
for d in sorted(soft_rankings.keys()):
    print(f"  Debate {d}: {soft_rankings[d]}")

# ============================================================
# STEP 3: Load LLM outputs (same extraction as before)
# ============================================================

def extract_overall_score(data, prompt_num):
    scores = {}
    if "debaters" not in data:
        return scores
    for debater in data["debaters"]:
        name = debater.get("name", "Unknown")
        deb_num = int(''.join(filter(str.isdigit, name))) \
            if any(c.isdigit() for c in name) else 0
        
        if prompt_num == 1:
            score = debater.get("overall_score", None)
        elif prompt_num == 2:
            score = debater.get("overall_score", None)
            if score is None and "scores" in debater:
                vals = [v for v in debater["scores"].values()
                        if isinstance(v, (int, float))]
                score = np.mean(vals) if vals else None
        elif prompt_num == 3:
            pos = debater.get("positive_events", {})
            neg = debater.get("negative_events", {})
            pos_count = sum(
                len(v) if isinstance(v, list) else 0
                for v in pos.values()
            )
            neg_count = sum(
                len(v) if isinstance(v, list) else 0
                for v in neg.values()
            )
            score = pos_count - neg_count
            if "overall_score" in debater:
                score = debater["overall_score"]
        elif prompt_num == 4:
            aspects = debater.get("evaluation_aspects", {})
            aspect_scores = []
            for a_val in aspects.values():
                if isinstance(a_val, dict):
                    s = a_val.get("score", None)
                    if isinstance(s, (int, float)):
                        aspect_scores.append(s)
                elif isinstance(a_val, (int, float)):
                    aspect_scores.append(a_val)
            score = sum(aspect_scores) \
                if aspect_scores else None
            if "overall_score" in debater:
                score = debater["overall_score"]
        
        if score is not None and deb_num > 0:
            scores[deb_num] = float(score)
    return scores

def scores_to_ranking(scores):
    if not scores:
        return {}
    sorted_debs = sorted(
        scores.keys(), key=lambda x: scores[x], 
        reverse=True
    )
    ranking = {}
    rank = 1
    i = 0
    while i < len(sorted_debs):
        tied = [sorted_debs[i]]
        j = i + 1
        while j < len(sorted_debs) and \
              scores[sorted_debs[j]] == scores[sorted_debs[i]]:
            tied.append(sorted_debs[j])
            j += 1
        for d in tied:
            ranking[d] = rank
        rank = j + 1
        i = j
    return ranking

# Load and average LLM outputs
print("\nLoading LLM outputs...")
llm_avg = {}  # {(prompt, model, debate): {debater: avg_rank}}

for prompt_num in [1, 2, 3, 4]:
    prompt_folder = os.path.join(
        BASE_PATH, f"prompt_{prompt_num}"
    )
    for debate_folder in os.listdir(prompt_folder):
        debate_path = os.path.join(
            prompt_folder, debate_folder
        )
        if not os.path.isdir(debate_path):
            continue
        debate_id = int(debate_folder.replace("debate_", ""))
        
        for model in ["claude", "gemini", "gpt4o"]:
            all_scores = {}
            for run in [1, 2, 3]:
                fpath = os.path.join(
                    debate_path, 
                    f"{model}_run_{run}.json"
                )
                if not os.path.exists(fpath):
                    continue
                with open(fpath, "r", 
                          encoding="utf-8") as f:
                    data = json.load(f)
                scores = extract_overall_score(
                    data, prompt_num
                )
                for deb, score in scores.items():
                    if deb not in all_scores:
                        all_scores[deb] = []
                    all_scores[deb].append(score)
            
            avg_scores = {
                deb: np.mean(runs) 
                for deb, runs in all_scores.items()
            }
            avg_ranking = scores_to_ranking(avg_scores)
            
            key = (prompt_num, model, debate_id)
            llm_avg[key] = avg_ranking

print(f"LLM averaged conditions: {len(llm_avg)}")

# ============================================================
# STEP 4: Compute per-debate metrics
# ============================================================

def compute_metrics(llm_rank, true_rank):
    common = set(llm_rank.keys()) & set(true_rank.keys())
    if len(common) < 2:
        return None
    
    debaters = sorted(common)
    n = len(debaters)
    lr = [llm_rank[d] for d in debaters]
    tr = [true_rank[d] for d in debaters]
    
    # W-Acc
    llm_winner = min(debaters, key=lambda d: llm_rank[d])
    true_winner = min(debaters, key=lambda d: true_rank[d])
    w_acc = 1.0 if llm_winner == true_winner else 0.0
    
    # D-Acc
    correct = sum(1 for d in debaters 
                  if llm_rank[d] == true_rank[d])
    d_acc = correct / n
    
    # MRR
    true_winner_llm_rank = llm_rank[true_winner]
    mrr = 1.0 / true_winner_llm_rank
    
    # NDCG
    rel = {d: n - true_rank[d] + 1 for d in debaters}
    llm_order = sorted(debaters, key=lambda d: llm_rank[d])
    true_order = sorted(debaters, key=lambda d: true_rank[d])
    dcg = sum(
        (2**rel[llm_order[i]] - 1) / np.log2(i + 2) 
        for i in range(n)
    )
    idcg = sum(
        (2**rel[true_order[i]] - 1) / np.log2(i + 2) 
        for i in range(n)
    )
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    # Kendall and Spearman
    tau, _ = kendalltau(lr, tr)
    rho, _ = spearmanr(lr, tr) if n > 2 else (tau, 0)
    
    return {
        "w_acc": w_acc, "d_acc": d_acc, "mrr": mrr,
        "ndcg": ndcg,
        "tau": tau if not np.isnan(tau) else 0.0,
        "rho": rho if not np.isnan(rho) else 0.0,
    }

print("\nComputing per-debate metrics...")

metrics_records = []
debates = sorted(hard_rankings.keys())

for (prompt_num, model, debate_id), llm_rank in \
        llm_avg.items():
    
    if debate_id in hard_rankings:
        m = compute_metrics(
            llm_rank, hard_rankings[debate_id]
        )
        if m:
            metrics_records.append({
                "prompt": prompt_num, "model": model,
                "debate_id": debate_id, "ref": "hard",
                **m
            })
    
    if debate_id in soft_rankings:
        m = compute_metrics(
            llm_rank, soft_rankings[debate_id]
        )
        if m:
            metrics_records.append({
                "prompt": prompt_num, "model": model,
                "debate_id": debate_id, "ref": "soft",
                **m
            })

metrics_df = pd.DataFrame(metrics_records)
print(f"Total per-debate metrics: {len(metrics_df)}")

# Verify against paper values
print("\n" + "=" * 60)
print("TABLES 10 (hard vote) AND 11 (soft vote): LLM vs. expert consensus")
print("=" * 60)

for ref in ["hard", "soft"]:
    print(f"\n--- {ref.upper()} VOTE ---")
    agg = metrics_df[metrics_df["ref"] == ref].groupby(
        ["prompt", "model"]
    ).agg(
        W_Acc=("w_acc", "mean"),
        D_Acc=("d_acc", "mean"),
        MRR=("mrr", "mean"),
        NDCG=("ndcg", "mean"),
        Tau=("tau", "mean"),
        Rho=("rho", "mean"),
    ).round(3)
    print(agg.to_string())

# ============================================================
# STEP 5: Statistical tests
# ============================================================

print("\n" + "=" * 60)
print("STATISTICAL TESTS")
print("=" * 60)

ref_type = "hard"  # Use hard vote as primary reference
ref_metrics = metrics_df[metrics_df["ref"] == ref_type]

for metric in ["tau", "rho", "w_acc", "d_acc"]:
    print(f"\n{'='*60}")
    print(f"METRIC: {metric.upper()}")
    print(f"{'='*60}")
    
    # --- Friedman across models (per instruction) ---
    print(f"\n--- Friedman: Models (per instruction) ---")
    for prompt_num in [1, 2, 3, 4]:
        groups = []
        for model in ["claude", "gemini", "gpt4o"]:
            vals = ref_metrics[
                (ref_metrics["prompt"] == prompt_num) &
                (ref_metrics["model"] == model)
            ].sort_values("debate_id")[metric].values
            groups.append(vals)
        
        min_len = min(len(g) for g in groups)
        groups = [g[:min_len] for g in groups]
        
        if min_len >= 3:
            try:
                stat, p = friedmanchisquare(*groups)
                sig = "***" if p < 0.001 else \
                      "**" if p < 0.01 else \
                      "*" if p < 0.05 else "n.s."
                print(f"  Instr {prompt_num}: chi2="
                      f"{stat:.3f}, p={p:.4f} {sig}")
            except:
                print(f"  Instr {prompt_num}: error")
    
    # --- Friedman across instructions (per model) ---
    print(f"\n--- Friedman: Instructions (per model) ---")
    for model in ["claude", "gemini", "gpt4o"]:
        groups = []
        for prompt_num in [1, 2, 3, 4]:
            vals = ref_metrics[
                (ref_metrics["prompt"] == prompt_num) &
                (ref_metrics["model"] == model)
            ].sort_values("debate_id")[metric].values
            groups.append(vals)
        
        min_len = min(len(g) for g in groups)
        groups = [g[:min_len] for g in groups]
        
        if min_len >= 3:
            try:
                stat, p = friedmanchisquare(*groups)
                sig = "***" if p < 0.001 else \
                      "**" if p < 0.01 else \
                      "*" if p < 0.05 else "n.s."
                print(f"  {model}: chi2={stat:.3f}, "
                      f"p={p:.4f} {sig}")
            except:
                print(f"  {model}: error")
    
    # --- Wilcoxon: pairwise models (aggregated) ---
    print(f"\n--- Wilcoxon: Model pairs (all instr) ---")
    for m1, m2 in combinations(
        ["claude", "gemini", "gpt4o"], 2
    ):
        v1 = ref_metrics[
            ref_metrics["model"] == m1
        ].sort_values(
            ["prompt", "debate_id"]
        )[metric].values
        v2 = ref_metrics[
            ref_metrics["model"] == m2
        ].sort_values(
            ["prompt", "debate_id"]
        )[metric].values
        
        min_len = min(len(v1), len(v2))
        v1, v2 = v1[:min_len], v2[:min_len]
        
        try:
            stat, p = wilcoxon(v1, v2)
            r = stat / np.sqrt(min_len)
            sig = "***" if p < 0.001 else \
                  "**" if p < 0.01 else \
                  "*" if p < 0.05 else "n.s."
            print(f"  {m1} vs {m2}: W={stat:.1f}, "
                  f"p={p:.4f} {sig}")
        except:
            print(f"  {m1} vs {m2}: error")
    
    # --- Wilcoxon: pairwise instructions (aggregated) ---
    print(f"\n--- Wilcoxon: Instruction pairs (all models) ---")
    for i1, i2 in combinations([1, 2, 3, 4], 2):
        v1 = ref_metrics[
            ref_metrics["prompt"] == i1
        ].sort_values(
            ["model", "debate_id"]
        )[metric].values
        v2 = ref_metrics[
            ref_metrics["prompt"] == i2
        ].sort_values(
            ["model", "debate_id"]
        )[metric].values
        
        min_len = min(len(v1), len(v2))
        v1, v2 = v1[:min_len], v2[:min_len]
        
        try:
            stat, p = wilcoxon(v1, v2)
            sig = "***" if p < 0.001 else \
                  "**" if p < 0.01 else \
                  "*" if p < 0.05 else "n.s."
            print(f"  Instr {i1} vs {i2}: W={stat:.1f}, "
                  f"p={p:.4f} {sig}")
        except:
            print(f"  Instr {i1} vs {i2}: error")

# ============================================================
# STEP 6: Intra-run consistency (recompute for completeness)
# ============================================================

print("\n" + "=" * 60)
print("INTRA-RUN CONSISTENCY SUMMARY")
print("=" * 60)

cons_records = []
for prompt_num in [1, 2, 3, 4]:
    prompt_folder = os.path.join(
        BASE_PATH, f"prompt_{prompt_num}"
    )
    for debate_folder in os.listdir(prompt_folder):
        debate_path = os.path.join(
            prompt_folder, debate_folder
        )
        if not os.path.isdir(debate_path):
            continue
        debate_id = int(debate_folder.replace("debate_", ""))
        
        for model in ["claude", "gemini", "gpt4o"]:
            run_ranks = {}
            for run in [1, 2, 3]:
                fpath = os.path.join(
                    debate_path, 
                    f"{model}_run_{run}.json"
                )
                if not os.path.exists(fpath):
                    continue
                with open(fpath, "r", 
                          encoding="utf-8") as f:
                    data = json.load(f)
                scores = extract_overall_score(
                    data, prompt_num
                )
                run_ranks[run] = scores_to_ranking(scores)
            
            for (r1, r2) in combinations(
                run_ranks.keys(), 2
            ):
                common = (set(run_ranks[r1].keys()) & 
                          set(run_ranks[r2].keys()))
                if len(common) < 3:
                    continue
                v1 = [run_ranks[r1][d] 
                      for d in sorted(common)]
                v2 = [run_ranks[r2][d] 
                      for d in sorted(common)]
                tau, _ = kendalltau(v1, v2)
                cons_records.append({
                    "prompt": prompt_num,
                    "model": model,
                    "debate_id": debate_id,
                    "tau": tau if not np.isnan(tau) else 0.0,
                    "identical": 1 if v1 == v2 else 0,
                })

cons_df = pd.DataFrame(cons_records)

print("\nBy model:")
print(cons_df.groupby("model").agg(
    mean_tau=("tau", "mean"),
    pct_identical=("identical", "mean"),
).round(3).to_string())

print("\nBy model x prompt:")
print(cons_df.groupby(["model", "prompt"]).agg(
    mean_tau=("tau", "mean"),
    pct_identical=("identical", "mean"),
).round(3).to_string())

# ============================================================
# STEP 7: Generate LaTeX
# ============================================================

print("\n" + "=" * 60)
print("LATEX: SECTION 4.5 + INTRA-RUN TABLE")
print("=" * 60)

# Intra-run table
print(r"""
\begin{table}[t]
\centering
\caption{Intra-run consistency across the three repeated 
executions per experimental condition, measured by mean 
pairwise Kendall's $\tau$ between run rankings and the 
percentage of debates producing identical rankings 
across all three runs.}
\label{tab:intra_run}
\resizebox{\columnwidth}{!}{%
{\scriptsize
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{\textbf{Claude}} 
& \multicolumn{2}{c}{\textbf{Gemini}} 
& \multicolumn{2}{c}{\textbf{GPT-4o}} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}
\textbf{Instr.} & $\tau$ & \% Id. 
& $\tau$ & \% Id. & $\tau$ & \% Id. \\
\midrule""")

for p in [1, 2, 3, 4]:
    vals = []
    for m in ["claude", "gemini", "gpt4o"]:
        sub = cons_df[
            (cons_df["model"] == m) & 
            (cons_df["prompt"] == p)
        ]
        tau = sub["tau"].mean()
        ident = sub["identical"].mean() * 100
        vals.append(f"{tau:.2f} & {ident:.0f}\\%")
    print(f"{p} & {' & '.join(vals)} \\\\")

# Overall
vals = []
for m in ["claude", "gemini", "gpt4o"]:
    sub = cons_df[cons_df["model"] == m]
    tau = sub["tau"].mean()
    ident = sub["identical"].mean() * 100
    vals.append(f"{tau:.2f} & {ident:.0f}\\%")
print(r"\midrule")
print(f"\\textbf{{Overall}} & {' & '.join(vals)} \\\\")

print(r"""\bottomrule
\end{tabular}
}%
}
\end{table}""")

# Statistical tests summary table
print(r"""
\begin{table}[t]
\centering
\caption{Summary of statistical tests. Friedman tests 
compare across models (per instruction) and across 
instructions (per model) for Kendall's $\tau$ on hard 
vote reference. $^{*}p < 0.05$, $^{**}p < 0.01$, 
$^{***}p < 0.001$.}
\label{tab:stat_tests}
\resizebox{\columnwidth}{!}{%
{\scriptsize
\begin{tabular}{llcc}
\toprule
\textbf{Comparison} & \textbf{Factor} & 
\textbf{$\chi^2$} & \textbf{$p$} \\
\midrule""")

# Friedman across models per instruction
for p in [1, 2, 3, 4]:
    groups = []
    for m in ["claude", "gemini", "gpt4o"]:
        vals = ref_metrics[
            (ref_metrics["prompt"] == p) &
            (ref_metrics["model"] == m)
        ].sort_values("debate_id")["tau"].values
        groups.append(vals)
    min_len = min(len(g) for g in groups)
    groups = [g[:min_len] for g in groups]
    try:
        stat, pval = friedmanchisquare(*groups)
        sig = "$^{***}$" if pval < 0.001 else \
              "$^{**}$" if pval < 0.01 else \
              "$^{*}$" if pval < 0.05 else ""
        print(f"Instr. {p}: Models & Across models & "
              f"{stat:.3f} & {pval:.4f}{sig} \\\\")
    except:
        pass

print(r"\midrule")

# Friedman across instructions per model
for m in ["claude", "gemini", "gpt4o"]:
    mname = {"claude": "Claude", "gemini": "Gemini",
             "gpt4o": "GPT-4o"}[m]
    groups = []
    for p in [1, 2, 3, 4]:
        vals = ref_metrics[
            (ref_metrics["prompt"] == p) &
            (ref_metrics["model"] == m)
        ].sort_values("debate_id")["tau"].values
        groups.append(vals)
    min_len = min(len(g) for g in groups)
    groups = [g[:min_len] for g in groups]
    try:
        stat, pval = friedmanchisquare(*groups)
        sig = "$^{***}$" if pval < 0.001 else \
              "$^{**}$" if pval < 0.01 else \
              "$^{*}$" if pval < 0.05 else ""
        print(f"{mname}: Instrs. & Across instrs. & "
              f"{stat:.3f} & {pval:.4f}{sig} \\\\")
    except:
        pass

print(r"""\bottomrule
\end{tabular}
}%
}
\end{table}""")


# ============================================================
# TABLE 14: mean metric values per instruction (hard vote)
# ============================================================
print("\n" + "=" * 60)
print("TABLE 14: Mean metrics per instruction (hard vote)")
print("=" * 60)
print(metrics_df[metrics_df["ref"] == "hard"].groupby("prompt")[
    ["w_acc", "d_acc", "mrr", "ndcg", "tau", "rho"]].mean().round(3).to_string())

# ============================================================
# TABLE 9: Wilcoxon tests with Benjamini-Hochberg FDR correction
# Same pairing as the STATISTICAL TESTS section above.
# Effect size r = Z / sqrt(N), Z from the normal approximation.
# ============================================================
from scipy.stats import norm


def benjamini_hochberg(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR adjustment (same result as statsmodels' fdr_bh)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    p_adj = np.empty(n)
    p_adj[order] = adjusted
    return p_adj <= alpha, p_adj


MODEL_LABEL = {"claude": "Claude", "gemini": "Gemini", "gpt4o": "GPT-4o"}
tests = []
for metric in ["tau", "rho", "w_acc", "d_acc"]:
    for m1, m2 in combinations(["claude", "gemini", "gpt4o"], 2):
        v1 = ref_metrics[ref_metrics["model"] == m1].sort_values(["prompt", "debate_id"])[metric].values
        v2 = ref_metrics[ref_metrics["model"] == m2].sort_values(["prompt", "debate_id"])[metric].values
        n = min(len(v1), len(v2))
        stat, p = wilcoxon(v1[:n], v2[:n])
        tests.append((f"{MODEL_LABEL[m1]} vs. {MODEL_LABEL[m2]}", metric, stat, p, n))
    for i1, i2 in combinations([1, 2, 3, 4], 2):
        v1 = ref_metrics[ref_metrics["prompt"] == i1].sort_values(["model", "debate_id"])[metric].values
        v2 = ref_metrics[ref_metrics["prompt"] == i2].sort_values(["model", "debate_id"])[metric].values
        n = min(len(v1), len(v2))
        stat, p = wilcoxon(v1[:n], v2[:n])
        tests.append((f"Instr. {i1} vs. {i2}", metric, stat, p, n))

reject, p_adj = benjamini_hochberg([t[3] for t in tests], alpha=0.05)
print("\n" + "=" * 60)
print(f"TABLE 9: Wilcoxon signed-rank tests, BH-FDR over {len(tests)} tests")
print("=" * 60)
print(f"{'Comparison':<20}{'Metric':<8}{'W':>8}{'p_raw':>9}{'p_adj':>9}{'r':>7}  Sig")
for (comp, metric, stat, p, n), pa, rej in zip(tests, p_adj, reject):
    r = abs(norm.ppf(p / 2)) / np.sqrt(n)
    flag = "*" if rej else ""
    if p < 0.05:
        print(f"{comp:<20}{metric:<8}{stat:>8.1f}{p:>9.4f}{pa:>9.4f}{r:>7.3f}  {flag}")
print("(only tests with p_raw < 0.05 are listed, as in the paper)")

# ============================================================
# TABLES 12 and 13: participant self-assessments
# Ranking = number of "best debater" nominations received in the
# post-debate questionnaire (0 for debaters with no nominations),
# converted with the same competition ranking used above.
# ============================================================
SELF_FILE = ROOT / "data" / "participant_questionnaire" / "autoavaliacao_respostas.csv"


def _num(value):
    digits = "".join(c for c in str(value) if c.isdigit())
    return int(digits) if digits else None


sa = pd.read_csv(SELF_FILE).rename(columns={"Grupo": "debate"})
sa["debate"] = sa["debate"].astype(int)
sa["vote"] = sa["melhor_debatedor"].apply(_num)
sa["self_id"] = sa["id"].apply(_num)

participant_rankings = {}
for d, sub in sa.dropna(subset=["vote"]).groupby("debate"):
    if d not in hard_rankings:
        continue
    counts = sub["vote"].astype(int).value_counts().to_dict()
    votes = {deb: counts.get(deb, 0) for deb in hard_rankings[d]}
    participant_rankings[int(d)] = scores_to_ranking(votes)

print("\n" + "=" * 60)
print("PARTICIPANT SELF-ASSESSMENTS")
print("=" * 60)
print(f"Nominations: {int(sa['vote'].notna().sum())}; "
      f"self-nominations: {int((sa['vote'] == sa['self_id']).sum())}")
print(f"Debates with self-assessment data: {len(participant_rankings)}")
print(f"Debates without data: {sorted(set(hard_rankings) - set(participant_rankings))}")

print("\n--- TABLE 12: self-assessments vs. expert consensus ---")
for name, ref in [("Hard Vote", hard_rankings), ("Soft Vote", soft_rankings)]:
    rows = [compute_metrics(r, ref[d]) for d, r in participant_rankings.items() if d in ref]
    df12 = pd.DataFrame([r for r in rows if r])
    print(f"{name} (n = {len(df12)} debates)")
    print(df12.mean(numeric_only=True).round(3).to_string())

print("\n--- TABLE 13: LLM rankings vs. self-assessments ---")
rows13 = []
for (p, m, d), llm_rank in llm_avg.items():
    if d in participant_rankings:
        res = compute_metrics(llm_rank, participant_rankings[d])
        if res:
            rows13.append({"prompt": p, "model": m, **res})
print(pd.DataFrame(rows13).groupby(["prompt", "model"]).mean(numeric_only=True).round(3).to_string())
