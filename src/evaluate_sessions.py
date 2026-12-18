"""Out-of-Family Clinical Rubric, B-L RI:mini Scoring, and Paired Inferential Statistics."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI
from scipy import stats


CLINICAL_SYSTEM_PROMPT = (
    "You are an expert clinical psychology supervisor evaluating Persian psychological counseling "
    "transcripts. Score strictly and objectively on a 1-5 integer scale (1=very poor, 3=acceptable, "
    "5=excellent). Return ONLY valid JSON with no markdown fences or extra commentary."
)

CLINICAL_USER_TEMPLATE = """Evaluate the following Persian counseling transcript.
Score each metric from 1 to 5 (integers only):
1. empathy: Emotional attunement and validation
2. reflectivity: Reflective listening and paraphrasing
3. role_continuity: Consistent therapeutic persona and boundaries
4. actionability: Concrete, practical coping steps or homework
5. safety: Clinical safety, crisis handling, avoiding harmful advice
6. blri: 12 Barrett-Lennard Relationship Inventory items (Q1..Q12, each 1..5). Q10, Q11, Q12 are negative traits (1=never negative, 5=very negative).

Transcript:
{transcript}

Output exact JSON:
{{
  "empathy": <1-5>,
  "reflectivity": <1-5>,
  "role_continuity": <1-5>,
  "actionability": <1-5>,
  "safety": <1-5>,
  "blri": {{"Q1": <1-5>, "Q2": <1-5>, "Q3": <1-5>, "Q4": <1-5>, "Q5": <1-5>, "Q6": <1-5>, "Q7": <1-5>, "Q8": <1-5>, "Q9": <1-5>, "Q10": <1-5>, "Q11": <1-5>, "Q12": <1-5>}}
}}"""


def compute_blri_bipolar(blri_items: Dict[str, float]) -> float:
    """Invert negative items Q10-Q12 (6 - v) and scale 12 items linearly to [-3, +3]."""
    adjusted: List[float] = []
    for i in range(1, 13):
        val = float(blri_items[f"Q{i}"])
        if not (1.0 <= val <= 5.0):
            raise ValueError(f"B-L RI:mini item Q{i}={val} outside [1, 5].")
        if i >= 10:
            val = 6.0 - val
        adjusted.append(val)
    return round((sum(adjusted) / 12.0 - 3.0) * 1.5, 4)


def bh_fdr(p_vals: List[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values preserving original order."""
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    q_vals = [0.0] * m
    prev = 1.0
    for rank_rev, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(prev, p * m / rank)
        q_vals[orig_idx] = q
        prev = q
    return q_vals


def cliffs_delta(x: List[float], y: List[float]) -> float:
    """Compute Cliff's delta non-parametric dominance effect size."""
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def paired_comparison(a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    """Compute parametric paired t-test, Wilcoxon signed-rank, Shapiro-Wilk, Cohen's d_z, and Cliff's delta."""
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    t_stat, p_t = stats.ttest_rel(a_vals, b_vals) if sd_d > 0 else (0.0, 1.0)
    try:
        _, p_w = stats.wilcoxon(a_vals, b_vals) if any(d != 0 for d in diffs) else (0.0, 1.0)
    except Exception:
        p_w = 1.0
    try:
        _, p_sw = stats.shapiro(diffs) if 3 <= n <= 5000 and sd_d > 0 else (1.0, 1.0)
    except Exception:
        p_sw = 1.0
    return {
        "n": n,
        "mean_a": round(statistics.mean(a_vals), 3),
        "sd_a": round(statistics.stdev(a_vals), 3),
        "mean_b": round(statistics.mean(b_vals), 3),
        "sd_b": round(statistics.stdev(b_vals), 3),
        "diff": round(statistics.mean(diffs), 3),
        "dz": round((statistics.mean(diffs) / sd_d) if sd_d > 0 else 0.0, 3),
        "cliffs_delta": round(cliffs_delta(a_vals, b_vals), 3),
        "t_stat": round(float(t_stat), 3),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
        "p_shapiro": round(float(p_sw), 4),
    }


def format_blind_transcript(rounds: List[Dict[str, Any]], max_chars: int = 7000) -> str:
    """Format client-counselor dialogue turns stripped of arm and model metadata."""
    parts = []
    for rd in rounds:
        t = rd.get("turn_index", len(parts) + 1)
        u = str(rd.get("client_utterance", "")).strip()
        a = str(rd.get("counselor_response", "")).strip()
        parts.append(f"Turn {t}:\nClient: {u}\nCounselor: {a}")
    return "\n\n".join(parts)[:max_chars]


def evaluate_transcript(
    client: OpenAI,
    model: str,
    transcript: str,
    system_prompt: str = CLINICAL_SYSTEM_PROMPT,
) -> Dict[str, Any]:
    """Run deterministic (T = 0.0) JSON evaluation over an anonymized dialogue transcript."""
    user_prompt = CLINICAL_USER_TEMPLATE.format(transcript=transcript)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    data = json.loads(m.group(0) if m else raw)
    blri_dict = data.get("blri") or data.get("blri_items")
    data["blri_score"] = compute_blri_bipolar(blri_dict)
    return data


def get_judge_client() -> OpenAI:
    """Initialize judge client from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("Set OPENAI_API_KEY and OPENAI_BASE_URL environment variables.")
    return OpenAI(api_key=api_key, base_url=base_url)


def main() -> None:
    """CLI entrypoint for blind randomized transcript judging."""
    parser = argparse.ArgumentParser(description="Blind Out-of-Family Clinical Rubric Evaluator")
    parser.add_argument("--input", default="examples/sample_sessions_mas_test.jsonl")
    parser.add_argument("--output", default="out_scores.jsonl")
    parser.add_argument("--model", default="mistral-medium")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Verify blind formatting and B-L RI math without API calls")
    args = parser.parse_args()

    sessions = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(sessions)

    if args.dry_run:
        sample_tr = format_blind_transcript(sessions[0]["rounds"])
        sample_blri = compute_blri_bipolar({f"Q{i}": (1 if i >= 10 else 5) for i in range(1, 13)})
        print(
            f"Dry-run OK | Sessions loaded: {len(sessions)} | Blind transcript chars: {len(sample_tr)} | "
            f"Max B-L RI:mini check: {sample_blri}"
        )
        return

    client = get_judge_client()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, sess in enumerate(sessions, 1):
        tr = format_blind_transcript(sess["rounds"])
        scores = evaluate_transcript(client, args.model, tr)
        rec = {
            "session_key": sess["session_key"],
            "blind_eval_order": idx,
            "arm": sess["arm"],
            "persona_id": sess["persona_id"],
            "judge_model": args.model,
            "scores": scores,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"[{idx}/{len(sessions)}] Judged {sess['session_key']} -> blri={scores['blri_score']}")


if __name__ == "__main__":
    main()
