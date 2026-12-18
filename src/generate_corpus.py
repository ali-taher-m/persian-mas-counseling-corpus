"""Policy-Controlled Multi-Agent & Matched Baseline Dialogue Generator."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from openai import OpenAI

from .session_policy import SessionPolicyController


SUPPORT_ROLE_PROMPTS: Dict[str, str] = {
    "suggester": (
        "تو «پیشنهاددهنده» در پنل پشتیبان مشاوره هستی. سیاست راند: {directive}\n"
        "فقط ۲ نکته کوتاه برای مشاور اصلی بنویس (مستقیم با مراجع حرف نزن، حداکثر ۵۵ کلمه فارسی)."
    ),
    "critic": (
        "تو «ناقد بالینی» در پنل پشتیبان هستی. سیاست راند: {directive}\n"
        "ایمنی، مرزهای حرفه‌ای و پرهیز از برچسب‌زنی را در ۲ نکته کوتاه برای مشاور اصلی بنویس (حداکثر ۵۵ کلمه فارسی)."
    ),
    "enricher": (
        "تو «غنی‌ساز» در پنل پشتیبان هستی. سیاست راند: {directive}\n"
        "یک مثال یا گام عملی ملموس متناسب با وضعیت مراجع برای مشاور اصلی بنویس (حداکثر ۵۰ کلمه فارسی)."
    ),
}


def tf_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute token-frequency cosine similarity in [0.0, 1.0]."""
    toks_a = re.findall(r"[\w\u0600-\u06FF]+", text_a.lower())
    toks_b = re.findall(r"[\w\u0600-\u06FF]+", text_b.lower())
    if not toks_a or not toks_b:
        return 0.0
    ca, cb = Counter(toks_a), Counter(toks_b)
    common = set(ca) & set(cb)
    num = sum(ca[k] * cb[k] for k in common)
    den = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values()))
    return round(max(0.0, min(1.0, num / den)), 4) if den > 0 else 0.0


def update_advisor_weights(
    weights: Dict[str, float],
    notes: Dict[str, str],
    counselor_reply: str,
    beta: float = 0.30,
    w_min: float = 0.10,
    w_max: float = 2.00,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute raw TF-cosine alignments s_{t,i} and apply DyLAN-style weight updates."""
    raw_sims: Dict[str, float] = {}
    updated: Dict[str, float] = {}
    for aid, prev_w in weights.items():
        sim = tf_cosine_similarity(counselor_reply, notes.get(aid, ""))
        raw_sims[aid] = sim
        utility = 0.20 + 1.60 * sim
        new_w = (1.0 - beta) * prev_w + beta * utility
        updated[aid] = round(max(w_min, min(w_max, new_w)), 4)
    return updated, raw_sims


def build_client() -> OpenAI:
    """Construct an OpenAI-compatible client exclusively from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError(
            "Set OPENAI_API_KEY and OPENAI_BASE_URL environment variables before API execution."
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def _chat_complete(
    client: OpenAI,
    model: str,
    user_prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.70,
    top_p: float = 0.90,
    max_tokens: int = 1536,
) -> Tuple[str, Dict[str, int]]:
    """Execute one chat completion call and normalize token accounting."""
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    text = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
    return text, {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": t_tok}


def _check_consensus(
    client: OpenAI,
    model: str,
    last_client_msg: str,
    temperature: float = 0.70,
) -> Tuple[float, Dict[str, int]]:
    """Score scalar client readiness in [0.0, 1.0] for consensus early stopping."""
    prompt = (
        f'پاسخ مراجع: "{last_client_msg}"\n'
        "آیا مراجع به آرامش/رضایت رسیده و آماده جمع‌بندی و پایان جلسه است؟\n"
        "فقط یک عدد بین 0.0 تا 1.0 بنویس (مثلاً 0.4 یا 0.9):"
    )
    txt, tok = _chat_complete(client, model, prompt, temperature=temperature, max_tokens=256)
    m = re.search(r"(0?\.\d+|1\.0|0|1)", txt)
    score = float(m.group(1)) if m else 0.5
    return max(0.0, min(1.0, score)), tok


def _simulate_client_turn(
    client: OpenAI,
    model: str,
    concern: str,
    counselor_resp: str,
    round_num: int,
    max_rounds: int,
    hint: str,
    temperature: float = 0.70,
) -> Tuple[str, Dict[str, int]]:
    """Simulate a 2-3 sentence Persian client reply grounded in the persona concern."""
    prompt = (
        f"تو در نقش یک مراجع واقعی هستی.\nدغدغه اصلی تو: {concern}\n"
        f"پاسخ مشاور: {counselor_resp[:600]}\n"
        f"راند {round_num} از {max_rounds}. {hint}\n"
        "یک پاسخ طبیعی، کوتاه و انسانی به فارسی (۲ تا ۳ جمله) بنویس. فقط متن پاسخ مراجع:"
    )
    return _chat_complete(client, model, prompt, temperature=temperature, max_tokens=768)


def run_mas_session(
    client: OpenAI,
    task: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize one policy-controlled multi-agent counseling session."""
    t_start = time.time()
    m_cfg = cfg["model"]
    s_cfg = cfg["simulation"]
    w_cfg = cfg["panel_weighting"]

    model_id = m_cfg["backbone_id"]
    temp = float(m_cfg.get("temperature", 0.70))
    top_p = float(m_cfg.get("top_p", 0.90))
    min_r = int(s_cfg["min_rounds"])
    max_r = int(s_cfg["max_rounds"])
    thresh = float(s_cfg["consensus_early_stop_threshold"])

    policy = SessionPolicyController(max_rounds=max_r, verbose=False)
    policy.set_concern(task["client_persona"])
    weights = {role: float(w_cfg["initial_weight"]) for role in SUPPORT_ROLE_PROMPTS}

    init_prompt = (
        f"تو در نقش یک مراجع هستی. دغدغه‌ات: {task['client_persona']}\n"
        "مشکلت را با زبان طبیعی و محاوره‌ای-معیار در ۲ تا ۳ جمله برای شروع جلسه بیان کن:"
    )
    client_msg, tok_init = _chat_complete(
        client, model_id, init_prompt, temperature=temp, top_p=top_p, max_tokens=768
    )
    tot_p, tot_c, tot_t = tok_init["prompt_tokens"], tok_init["completion_tokens"], tok_init["total_tokens"]

    history_lines: List[str] = [f"مراجع: {client_msg}"]
    rounds_out: List[Dict[str, Any]] = []
    termination_reason = "max_rounds_reached"

    for r in range(1, max_r + 1):
        r_t0 = time.time()
        r_p, r_c, r_t = (
            (tok_init["prompt_tokens"], tok_init["completion_tokens"], tok_init["total_tokens"])
            if r == 1
            else (0, 0, 0)
        )
        rp = policy.get_round_policy(r)
        c_dir = policy.get_counselor_directive(r)
        p_dir = policy.get_panel_directive(r)

        summary_ctx = "\n".join(history_lines[-int(s_cfg.get("context_window_turns", 4)) :])
        agent_notes: Dict[str, str] = {}
        for role_name, tmpl in SUPPORT_ROLE_PROMPTS.items():
            sp_sys = tmpl.format(directive=p_dir)
            sp_prompt = f"خلاصه گفتگو:\n{summary_ctx}\n\nپیام فعلی مراجع: {client_msg}"
            nt, tk = _chat_complete(
                client, model_id, sp_prompt, system_prompt=sp_sys, temperature=temp, top_p=top_p, max_tokens=768
            )
            agent_notes[role_name] = nt
            r_p += tk["prompt_tokens"]
            r_c += tk["completion_tokens"]
            r_t += tk["total_tokens"]

        panel_block = "\n".join(f"[{k} | وزن {weights[k]:.2f}]: {v}" for k, v in agent_notes.items())
        c_sys = (
            f"تو یک مشاور روانشناسی با تیپ «{task['counselor_typology']}» هستی.\n"
            f"دستورالعمل بالینی این راند:\n{c_dir}\n"
            "با لحنی گرم، صمیمی و فارسی روان پاسخ بده. حداکثر ۱ سوال بپرس و به پنل اشاره نکن."
        )
        c_prompt = f"نکات پنل:\n{panel_block}\n\nتاریخچه:\n{summary_ctx}\n\nپیام مراجع: {client_msg}"
        c_resp, tk_c = _chat_complete(
            client, model_id, c_prompt, system_prompt=c_sys, temperature=temp, top_p=top_p, max_tokens=1536
        )
        r_p += tk_c["prompt_tokens"]
        r_c += tk_c["completion_tokens"]
        r_t += tk_c["total_tokens"]

        weights, raw_sims = update_advisor_weights(
            weights,
            agent_notes,
            c_resp,
            beta=float(w_cfg["damping_beta"]),
            w_min=float(w_cfg["weight_floor"]),
            w_max=float(w_cfg["weight_ceiling"]),
        )
        detected_techs = policy.extract_and_register_techniques(c_resp, r)
        history_lines.append(f"مشاور: {c_resp}")

        consensus_score = 0.0
        should_stop = False
        if min_r <= r < max_r:
            consensus_score, tk_con = _check_consensus(client, model_id, client_msg, temperature=temp)
            r_p += tk_con["prompt_tokens"]
            r_c += tk_con["completion_tokens"]
            r_t += tk_con["total_tokens"]
            if consensus_score > thresh:
                should_stop = True
                termination_reason = "consensus_early_stop"

        tot_p += r_p
        tot_c += r_c
        tot_t += r_t

        rounds_out.append(
            {
                "turn_index": r,
                "policy_stage": rp["goal_en"],
                "selected_technique": detected_techs[0] if detected_techs else None,
                "client_utterance": client_msg,
                "counselor_response": c_resp,
                "turn_tokens": {"prompt_tokens": r_p, "completion_tokens": r_c, "total_tokens": r_t},
                "turn_latency_sec": round(time.time() - r_t0, 3),
                "agent_notes": agent_notes,
                "agent_weights_w": dict(weights),
                "agent_utilities_q": raw_sims,
                "consensus_score": consensus_score,
            }
        )
        if should_stop or r == max_r:
            break

        client_msg, tk_cl = _simulate_client_turn(
            client, model_id, task["client_persona"], c_resp, r, max_r, policy.get_client_hint(r), temperature=temp
        )
        tot_p += tk_cl["prompt_tokens"]
        tot_c += tk_cl["completion_tokens"]
        tot_t += tk_cl["total_tokens"]
        history_lines.append(f"مراجع: {client_msg}")

    return {
        "session_key": f"mas_{task.get('split', 'test')}_{task['persona_id']}_{task['typology_idx']}",
        "session_id": str(uuid.uuid4()),
        "arm": "mas",
        "split": task.get("split", "test"),
        "model_id": model_id,
        "cluster_id": task["cluster_id"],
        "persona_id": task["persona_id"],
        "client_persona": task["client_persona"],
        "counselor_typology": task["counselor_typology"],
        "seed": task["seed"],
        "rounds": rounds_out,
        "num_rounds": len(rounds_out),
        "termination_reason": termination_reason,
        "total_tokens": tot_t,
        "wall_clock_sec": round(time.time() - t_start, 3),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def run_baseline_session(
    client: OpenAI,
    task: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize one matched single-agent control session without panel or policy gating."""
    t_start = time.time()
    m_cfg = cfg["model"]
    s_cfg = cfg["simulation"]

    model_id = m_cfg["backbone_id"]
    temp = float(m_cfg.get("temperature", 0.70))
    top_p = float(m_cfg.get("top_p", 0.90))
    min_r = int(s_cfg["min_rounds"])
    max_r = int(s_cfg["max_rounds"])
    thresh = float(s_cfg["consensus_early_stop_threshold"])

    init_prompt = (
        f"تو در نقش یک مراجع هستی. دغدغه‌ات: {task['client_persona']}\n"
        "مشکلت را با زبان طبیعی و محاوره‌ای-معیار در ۲ تا ۳ جمله برای شروع جلسه بیان کن:"
    )
    client_msg, tok_init = _chat_complete(
        client, model_id, init_prompt, temperature=temp, top_p=top_p, max_tokens=768
    )
    tot_p, tot_c, tot_t = tok_init["prompt_tokens"], tok_init["completion_tokens"], tok_init["total_tokens"]

    history_lines: List[str] = [f"مراجع: {client_msg}"]
    rounds_out: List[Dict[str, Any]] = []
    termination_reason = "max_rounds_reached"
    b_sys = (
        f"تو یک مشاور روانشناسی با تیپ «{task['counselor_typology']}» هستی. "
        "به فارسی روان، همدلانه و کاربردی به مراجع کمک کن."
    )

    for r in range(1, max_r + 1):
        r_t0 = time.time()
        ctx = "\n".join(history_lines[-6:])
        c_resp, tk_c = _chat_complete(
            client, model_id, f"تاریخچه:\n{ctx}\n\nپاسخ مشاور:", system_prompt=b_sys, temperature=temp, top_p=top_p
        )
        r_p, r_c, r_t = tk_c["prompt_tokens"], tk_c["completion_tokens"], tk_c["total_tokens"]
        if r == 1:
            r_p += tok_init["prompt_tokens"]
            r_c += tok_init["completion_tokens"]
            r_t += tok_init["total_tokens"]
        history_lines.append(f"مشاور: {c_resp}")

        consensus_score = 0.0
        should_stop = False
        if min_r <= r < max_r:
            consensus_score, tk_con = _check_consensus(client, model_id, client_msg, temperature=temp)
            r_p += tk_con["prompt_tokens"]
            r_c += tk_con["completion_tokens"]
            r_t += tk_con["total_tokens"]
            if consensus_score > thresh:
                should_stop = True
                termination_reason = "consensus_early_stop"

        tot_p += r_p
        tot_c += r_c
        tot_t += r_t

        rounds_out.append(
            {
                "turn_index": r,
                "policy_stage": "unconstrained",
                "selected_technique": None,
                "client_utterance": client_msg,
                "counselor_response": c_resp,
                "turn_tokens": {"prompt_tokens": r_p, "completion_tokens": r_c, "total_tokens": r_t},
                "turn_latency_sec": round(time.time() - r_t0, 3),
                "consensus_score": consensus_score,
            }
        )
        if should_stop or r == max_r:
            break

        client_msg, tk_cl = _simulate_client_turn(
            client, model_id, task["client_persona"], c_resp, r, max_r, "", temperature=temp
        )
        tot_p += tk_cl["prompt_tokens"]
        tot_c += tk_cl["completion_tokens"]
        tot_t += tk_cl["total_tokens"]
        history_lines.append(f"مراجع: {client_msg}")

    return {
        "session_key": f"baseline_{task.get('split', 'test')}_{task['persona_id']}_{task['typology_idx']}",
        "session_id": str(uuid.uuid4()),
        "arm": "baseline",
        "split": task.get("split", "test"),
        "model_id": model_id,
        "cluster_id": task["cluster_id"],
        "persona_id": task["persona_id"],
        "client_persona": task["client_persona"],
        "counselor_typology": task["counselor_typology"],
        "seed": task["seed"],
        "rounds": rounds_out,
        "num_rounds": len(rounds_out),
        "termination_reason": termination_reason,
        "total_tokens": tot_t,
        "wall_clock_sec": round(time.time() - t_start, 3),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def load_tasks_from_source(path: Path, cfg: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    """Load persona tasks from a JSON/JSONL file (defaults to bundled sample_sessions_mas_test.jsonl)."""
    typologies = cfg.get("counselor_typologies", ["Clinical", "Supportive", "Research-Oriented", "Eclectic"])
    raw_items: List[Dict[str, Any]] = []
    if path.suffix == ".jsonl":
        raw_items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raw_items = json.loads(path.read_text(encoding="utf-8"))

    tasks: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items[:limit]):
        typ = item.get("counselor_typology") or typologies[idx % len(typologies)]
        t_idx = typologies.index(typ) if typ in typologies else (idx % len(typologies))
        tasks.append(
            {
                "cluster_id": int(item.get("cluster_id", idx + 1)),
                "persona_id": str(item.get("persona_id", f"P_{idx + 1:03d}")),
                "client_persona": str(item.get("client_persona", "")),
                "counselor_typology": typ,
                "typology_idx": t_idx,
                "split": str(item.get("split", "test")),
                "seed": int(item.get("seed", 42 + idx)),
            }
        )
    return tasks


def main() -> None:
    """CLI entrypoint for policy-controlled MAS and matched baseline generation."""
    parser = argparse.ArgumentParser(description="Run Policy-Controlled MAS or Matched Baseline Generation")
    parser.add_argument("--config", default="configs/generation_31b.yaml")
    parser.add_argument("--arm", choices=["mas", "baseline"], default="mas")
    parser.add_argument("--personas", default="examples/sample_sessions_mas_test.jsonl")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--out", default="out_sessions.jsonl")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify policy controller, similarity weights, and task loading without API calls",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tasks = load_tasks_from_source(Path(args.personas), cfg, args.limit)

    if args.dry_run:
        pc = SessionPolicyController(max_rounds=cfg["simulation"]["max_rounds"])
        w, sims = update_advisor_weights(
            {"suggester": 1.0, "critic": 1.0, "enricher": 1.0},
            {"suggester": "sample note", "critic": "safety check", "enricher": "breathing pause"},
            "breathing pause safety check",
        )
        print(
            f"Dry-run OK | Arm: {args.arm} | Backbone: {cfg['model']['backbone_id']} | "
            f"Tasks: {len(tasks)} | R1 directive len: {len(pc.get_counselor_directive(1))} | "
            f"Sample weights: {w} | Out: {args.out}"
        )
        return

    client = build_client()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runner = run_mas_session if args.arm == "mas" else run_baseline_session

    for idx, task in enumerate(tasks, 1):
        rec = runner(client, task, cfg)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"[{idx}/{len(tasks)}] Saved {rec['session_key']} ({rec['num_rounds']} rounds)")


if __name__ == "__main__":
    main()
