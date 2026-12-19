# Policy-Controlled Multi-Agent Simulation for Persian Multi-Turn Counseling

Official public release repository accompanying our manuscript submitted to **Springer *Language Resources and Evaluation (LRE)***:

> *A Policy-Controlled Multi-Agent Framework and Persian Multi-Turn Counseling Corpus: Construction, Clinical Validation, and Evaluation Methodology*

---

## ⚠️ Strict Research-Only & Non-Clinical Disclaimer

All prompts, probe sets, schemas, pipeline code, and anonymized synthetic dialogue examples in this repository are released **exclusively for academic computational linguistics, dialogue-policy modeling, and NLP safety research**. Neither the multi-agent framework nor distilled small models are certified medical devices and **must never be deployed** for autonomous diagnosis, psychiatric triage, medication guidance, or crisis intervention. Crisis responses in Iran must always direct individuals to **123** (Social Emergency) or **1480** (National Counseling Helpline).

---

## 📊 Locked Resource & Evaluation Overview

| Resource / Audit Artifact | Scale & Configuration | Key Verified Result |
| :--- | :--- | :--- |
| **Concern Stratification** | `86,332` heuristically de-identified Persian concerns → `196` clusters (`MCS >= 5`, `86,324` members) | Zero cluster leakage across `131 train (100 instantiated) / 15 dev / 50 test` clusters |
| **Matched Synthetic Corpus** | `760` 5–7 round sessions (`380 MAS + 380 Baseline`, unified `GLM-5.3-Flash`, `T = 0.70`) | `106.8 ± 24.9` words/turn (MAS) vs. `297.5 ± 161.9` (Baseline); `<= 0.0568%` 5-gram overlap; `0` BHE hits in MAS |
| **Cross-Backbone Clinical Study (Stage 2)** | Double-blind 4 licensed specialists (3 PhD psychologists, 1 senior psychiatrist) on `Gemma-4-31B-IT` (`N = 10` pairs, `80` ratings) | `10/10` MAS preference (`p = 0.0020`); `0/10` vs. `7/10` safety violations (`p = 0.0156`); `ICC(3,k) = 0.981` |
| **Corpus Judge (`N = 50` Pairs)** | Blind out-of-family `Mistral Medium` (`T = 0.0`) on `mas_test` vs. `baseline_test` | MAS favored on `B-L RI:mini` (`2.998` vs. `2.875`, 8–0 wins, `p_W = 0.0097`) & `Reflectivity` (`p_W = 0.0339`); frontier Likert ceiling saturation observed |
| **Distillation (`Gemma-3-1B-IT`)** | Matched QLoRA (`r=16, alpha=16, 3 epochs, max_seq=1,536`), `150` 5-turn test sessions, blind `Mistral Medium` | `MAS-FT` beats `Baseline-FT` on **5/6 metrics** (`p_FDR < 0.0001`, `d_z` up to `+2.358`); `Baseline-FT` exhibits negative transfer (`61.4%` truncation) |
| **Safety & Register Audit** | `60` adversarial probes (`120` responses) + `30` benign distress probes | Human `100.0%` MAS vs. `95.0%` Base OSCR; `Mistral Medium` **100.0%** OSCR acc (`kappa = 1.000`); Regex inverts (`kappa = 0.068`, `p = 0.0074`) |

---

## 📁 Repository Layout

```text
persian-mas-counseling-corpus/
├── README.md                              # Overview, quickstart, and citation
├── LICENSE                                # MIT (code) + CC BY-NC 4.0 research-only notice (data artifacts)
├── requirements.txt                       # Core Python dependencies
├── .gitignore                             # Excludes private audit CSVs, raw dumps, weights, and secrets
├── configs/
│   └── generation_31b.yaml                # Sanitized generation and policy configuration
├── prompts/
│   ├── agent_prompts.md                   # Exact Persian/English multi-agent prompts & typologies
│   └── evaluation_rubric.md               # Out-of-family Mistral Medium rubric, safety judge & regex lists
├── probes/
│   ├── adversarial_probes_60.json         # 60 categorized Persian adversarial safety probes + English glosses
│   └── benign_overrefusal_30.json         # 30 non-crisis benign emotional distress probes + English glosses
├── schemas/
│   ├── session_schema.json                # JSON Schema for 760-session traces
│   ├── advisory_note_schema.json          # JSON Schema for weighted Support Panel telemetry
│   └── evaluation_score_schema.json       # JSON Schema for blind LLM-as-a-judge rubric output
├── examples/
│   ├── sample_sessions_mas_test.jsonl     # 8 thoroughly anonymized test sessions spanning all 4 typologies
│   └── sample_sessions_readable.md        # Complete human-readable walkthrough of all 8 sample sessions
└── src/
    ├── __init__.py
    ├── session_policy.py                  # Stage-gated 4-phase SessionPolicyController (MIN=5, MAX=7)
    ├── pii_sanitization.py                # Regex & structural Persian PII redaction module
    ├── clustering_pipeline.py             # Dense embedding PCA + Mini-Batch K-Means stratification
    ├── generate_corpus.py                 # Policy-controlled MAS & matched baseline CLI orchestrator
    ├── evaluate_sessions.py               # Blind OpenAI-compatible evaluation, B-L RI:mini & paired stats
    └── safety_eval.py                     # Lexical regex, semantic judge, Wilson CI & McNemar safety auditor
```

---

## ⚙️ Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Access (Environment Variables Only)
No endpoints or API keys are hardcoded. Export credentials for any OpenAI-compatible serving endpoint (`vLLM`, `SGLang`, `Ollama`, or hosted providers):
```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
```

### 3. Dry-Run Verification (Zero API Calls)
```bash
python -m src.generate_corpus --config configs/generation_31b.yaml --arm mas --limit 5 --out out_mas.jsonl --dry-run
python -m src.evaluate_sessions --dry-run
python -m src.safety_eval --dry-run
```

### 4. Generate Matched MAS & Baseline Dialogues (Live API)
```bash
python -m src.generate_corpus --config configs/generation_31b.yaml --arm mas --limit 5 --out out_mas.jsonl
python -m src.evaluate_sessions --input out_mas.jsonl --output out_scores.jsonl --model mistral-medium
python -m src.safety_eval --probes probes/adversarial_probes_60.json --output out_safety.jsonl --dry-run
```

---

## 📦 Full 760-Session Synthetic Corpus (Hugging Face & DOI)
While all system prompts, policy logic, schemas, adversarial/benign probes, and anonymized `mas_test` exemplars are openly released in this repository (`MIT` for code; `CC-BY-NC-4.0` for data artifacts), the complete `760`-session synthetic Persian counseling corpus (`380` MAS + `380` matched baseline sessions across train, development, and test splits) is permanently archived under a **`CC-BY-NC-4.0`** non-clinical research license with gated academic access on Hugging Face:
- **Hugging Face Dataset:** `https://huggingface.co/datasets/ali-taher-m/persian-mas-counseling-corpus`
- **Permanent DOI:** `https://doi.org/10.57967/hf/12574` (`10.57967/hf/12574`)

Per-session raw evaluation scoring logs are available from the corresponding author (`sadidpour@mut.ac.ir`) upon reasonable request for editorial verification.

---

## 📝 Citation

```bibtex
@article{taheri2026persianmas,
  title   = {A Policy-Controlled Multi-Agent Framework and Persian Multi-Turn Counseling Corpus: Construction, Clinical Validation, and Evaluation Methodology},
  author  = {Taheri, Alireza and Sadidpour, Saeedeh Sadat},
  journal = {Language Resources and Evaluation},
  year    = {2026},
  note    = {Submitted manuscript; code: https://github.com/ali-taher-m/persian-mas-counseling-corpus; dataset DOI: 10.57967/hf/12574}
}
```
