# DEBISS-eval

**Expert-annotated benchmark for assessing debater performance in Brazilian Portuguese semi-structured debates, with an evaluation of LLMs as debate judges.**

DEBISS-eval is part of the [AINDA project](https://github.com/AINDA-Project-UFCG) (Intelligent Analysis of DebAtes) at the Federal University of Campina Grande (UFCG), Brazil. It extends the [DEBISS corpus](https://github.com/AINDA-Project-UFCG/DEBISS) with debater-level quality assessments from five expert judges, and contains all data and code needed to reproduce the results of the paper:

> Klaywert Souza and Cláudio Campelo. *DEBISS-eval: Expert-Annotated Assessment of Brazilian Portuguese Debate Data for LLM Evaluation.* arXiv:2612.01856, 2026.

## Contents

| | |
|---|---|
| **Debates** | 16 semi-structured classroom debates (67 debaters), theme: *Generative AI and its impacts on society* |
| **Expert judges** | 5 judges with backgrounds in Linguistics (Brazilian Portuguese) |
| **Criteria** | 9 criteria rated on a 5-point scale: Organization and Clarity, Use of Examples, Argumentation, Coherence, Persuasion, Engagement, Adaptability, Preparation, Mastery of the Topic |
| **Qualitative data** | General impressions, per-debater observations, best-debater choice with justification, and in-context notes on the transcriptions |
| **Agreement** | ICC(2,k) = 0.806, ICC(3,k) = 0.915, Krippendorff's α = 0.438 |
| **LLM experiments** | 3 models × 4 instructions × 16 debates × 3 runs = 576 outputs |

The debate transcriptions and audio themselves are distributed with the DEBISS corpus ([GitHub](https://github.com/AINDA-Project-UFCG/DEBISS) · [Zenodo](https://zenodo.org/records/20029425)).

## Repository structure

```
debiss-eval/
├── data/
│   ├── expert_evaluations/
│   │   ├── judges_evaluation.xlsx        # consolidated expert ratings (5 judges × 16 debates)
│   │   └── raw_forms/                    # original form responses, one file per judge
│   ├── annotated_transcripts/            # transcriptions with the judges' in-context notes
│   ├── evaluation_protocol/              # evaluation guidelines given to the judges (Portuguese)
│   └── participant_questionnaire/        # post-debate questionnaire answered by the debaters
├── llm_experiments/
│   ├── prompts/                          # the four evaluation instructions (Appendix A)
│   ├── outputs/                          # raw LLM outputs: prompt_X/debate_Y/<model>_run_<r>.json
│   └── run_prompts.ipynb                 # script used to query the LLM APIs
├── analysis/
│   ├── inter_annotator_agreement.py      # Table 5
│   └── llm_evaluation.py                 # Tables 7–14
└── requirements.txt
```

## Data description

**Expert evaluations.** Each judge listened to every recording, read the transcription and rated each debater on the nine criteria (*Muito ruim* = 1 … *Muito bom* = 5). Judges also wrote a general impression of each debate, detailed observations for each debater and chose the best debater with a justification. Debater labels (`DEBATER 1`, `DEBATER 2`, …) match those of the DEBISS transcriptions.

**Participant questionnaire.** Collected in the original DEBISS protocol. Among other items, each participant indicated the best debater of their group (`melhor_debatedor`). In the paper, the number of nominations received by each debater defines the participant ranking (47 nominations, 3 of them self-nominations). Responses are available for 15 of the 16 debates (none for Debate 17).

**LLM outputs.** Models (API identifiers): GPT-4o (`gpt-4o`), Gemini 2.5 Flash (`gemini-2.5-flash`) and Claude Opus 4.1 (`claude-opus-4-1-20250805`). GPT-4o and Claude were run at temperature 0. Instructions were written in English; transcriptions were kept in Brazilian Portuguese. Each condition was run three times.

> Debates are numbered 1–18; numbers 4 and 15 do not exist in the corpus.

## Reproducing the results

```bash
pip install -r requirements.txt

python analysis/inter_annotator_agreement.py   # Table 5
python analysis/llm_evaluation.py              # Tables 7–14
```

Both scripts read only the files in this repository; no API calls are made. In short, the evaluation pipeline:

1. converts each judge's mean score per debater into a within-debate ranking (standard competition ranking: 1, 2, 2, 4);
2. builds two expert consensus rankings: *hard vote* (mean of the judges' ranks) and *soft vote* (mean of the judges' scores);
3. averages each LLM's scores over the three runs and converts them into a ranking;
4. compares rankings with Winners Accuracy, Debaters Accuracy, MRR, NDCG, Kendall's τ and Spearman's ρ (when several debaters tie for first place, the one with the lowest label is taken as the winner);
5. runs Friedman and Wilcoxon signed-rank tests, with Benjamini–Hochberg correction over the 36 pairwise tests.

Rerunning the LLM experiments requires the transcriptions from DEBISS and API keys for the three providers (see `llm_experiments/run_prompts.ipynb`). Because commercial APIs are not fully deterministic, even at temperature 0, new runs will not reproduce the stored outputs exactly.

## Citation

If you use DEBISS-eval, please cite both this work and the DEBISS corpus:

```bibtex
@misc{souza2026debisseval,
  title         = {{DEBISS-eval}: Expert-Annotated Assessment of {Brazilian Portuguese} Debate Data for {LLM} Evaluation},
  author        = {Souza, Klaywert and Campelo, Cl{\'a}udio},
  year          = {2026},
  eprint        = {2612.01856},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}

@inproceedings{debiss-stil-2025,
  author    = {Klaywert Souza and David Pereira and Claudio E. C. Campelo and Larissa Vasconcelos},
  title     = {{DEBISS}: a Corpus of Individual, Semi-structured and Spoken Debates},
  booktitle = {Anais do XVI Simp{\'o}sio Brasileiro de Tecnologia da Informa{\c{c}}{\~a}o e da Linguagem Humana},
  location  = {Fortaleza/CE},
  year      = {2025},
  pages     = {580--587},
  publisher = {SBC},
  address   = {Porto Alegre, RS, Brasil},
  doi       = {10.5753/stil.2025.37860}
}
```

## License

Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: MIT.

## Acknowledgements

This study was financed in part by CAPES (Finance Code 001). We thank the five expert judges and the 67 students who took part in the debates and consented to the use of their data for research.

## Contact

Klaywert Souza: klaywertdanillo@copin.ufcg.edu.br · Cláudio Campelo: campelo@computacao.ufcg.edu.br
