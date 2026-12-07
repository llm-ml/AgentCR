"""Source-conditioned listwise ranking prompt.

Single source of truth for the prompt, imported by BOTH the SFT data builder
and the evaluator, so train==infer by construction.

Four blocks:
  A. User State           — long/short-term memory + recent history titles
  B. Retrieval Context    — SASRec source order as RANKS (no numeric scores)
  C. Candidate States     — id/title/brand/category/price/snippet per candidate
  D. Candidate Relation   — DETERMINISTIC: same-category / same-brand groups,
                            near-duplicate titles, safe-continuation vs
                            exploratory-jump flag, source-top blockers

Output is a FULL ranked permutation (not an edit action). No evidence agent.
No numeric SASRec score anywhere — this is source-conditioned reasoning, not
score fusion. Source order is context; the model still decides every position.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional


def rank_system_sc(source_name: str = "SASRec") -> str:
    """System prompt for the source-conditioned ranker.

    source_name names the recall backbone that produced+ordered the candidates
    (default 'SASRec'). Only the NAME varies; the reasoning instructions are
    identical for any backbone.
    """
    return (
        "You are a source-conditioned listwise recommendation ranker. A collaborative "
        f"sequential recommender ({source_name}) already retrieved and ordered these candidates; "
        "its order is a strong collaborative prior, and its first candidate may still "
        "be incorrect. Your job: output a full ranked list predicting the user's NEXT "
        "interaction. Preserve the source order when user-specific evidence is weak or "
        "ambiguous; override it only when candidate/user evidence clearly supports a "
        "different item. The next item is often an exploratory jump (new brand/category) "
        "— do not down-rank a candidate merely because it is novel. Give short decision "
        "rules, no long chain-of-thought. Output valid JSON only."
    )


INSTRUCTION_SC = (
    "Produce the final ranking over ALL candidates, predicting the user's next "
    "interaction. Output valid JSON only."
)


def _dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, indent=2)


def _norm_brand(b: str) -> str:
    if not b:
        return ""
    b = b.split("Format:")[0]
    return " ".join(b.lower().split())


def _title_key(t: str) -> str:
    return " ".join((t or "").lower().split())


def _user_state_block(user_memory: Dict[str, Any], history_titles: List[str]) -> str:
    """Block A. Compact user state."""
    ltm = user_memory.get("long_term_memory", {}) or {}
    stm = user_memory.get("short_term_memory", {}) or {}
    guide = user_memory.get("ranking_guidance", {}) or user_memory.get(
        "ranking_guidance"
    )
    state = {}
    if ltm.get("stable_preferences"):
        state["stable_preferences"] = [
            p.get("content")
            for p in ltm["stable_preferences"][:4]
            if isinstance(p, dict)
        ]
    if ltm.get("profile_hypotheses"):
        state["profile_hypotheses"] = [
            p.get("content")
            for p in ltm["profile_hypotheses"][:2]
            if isinstance(p, dict)
        ]
    if stm:
        # short_term_memory may be a dict or list; stringify compactly
        state["short_term_intent"] = stm
    if guide:
        state["ranking_guidance"] = guide
    txt = f"[user_state]\n{_dumps(state)[:2200]}\n"
    if history_titles:
        recent = history_titles[-12:]
        txt += (
            f"\n[recent_history] (most recent last, {len(recent)} items)\n"
            + _dumps(recent)
            + "\n"
        )
    txt += (
        "\nPredict the user's NEXT interaction — not the item most globally "
        "similar to their history. Users frequently explore adjacent styles.\n"
    )
    return txt


def _retrieval_context_block(
    candidates: List[Dict[str, Any]], source_name: str = "SASRec"
) -> str:
    """Block B. Source order as ranks (NO numeric scores)."""
    ranked = sorted(
        [c for c in candidates if c.get("sasrec_rank") is not None],
        key=lambda c: c["sasrec_rank"],
    )
    if not ranked:
        return ""
    lines = [
        "[retrieval_context]",
        "The candidate list below was retrieved and ordered by a collaborative "
        f"sequential recommender ({source_name}). Source order (rank 1 = strongest "
        "collaborative prior). This is context, NOT a score and NOT ground truth:",
    ]
    for c in ranked:
        lines.append(f"  {c['sasrec_rank']}. {c['candidate_id']}")
    lines.append(
        "Treat source order as a strong prior: keep it when your evidence is weak; "
        "reorder only where user/candidate evidence clearly justifies it."
    )
    return "\n".join(lines) + "\n"


def _candidate_states_block(candidates: List[Dict[str, Any]]) -> str:
    """Block C. Per-candidate metadata."""
    out = []
    for c in candidates:
        info = c.get("item_compact_info", {}) or {}
        out.append(
            {
                "candidate_id": c.get("candidate_id"),
                "title": info.get("title") or info.get("product_name") or "",
                "brand": info.get("brand_name") or "",
                "category": info.get("category_l2") or info.get("category_l1") or "",
                "price": info.get("price") or "",
                "attributes": (info.get("content_snippet") or "")[:200],
            }
        )
    return "[candidate_states]\n" + _dumps(out) + "\n"


def _relation_context_block(
    candidates: List[Dict[str, Any]],
    history_brands: set,
    history_cats: set,
) -> str:
    """Block D. Deterministic relational signals among candidates."""
    cid = {c["candidate_id"]: c for c in candidates}
    info_of = {
        c["candidate_id"]: (c.get("item_compact_info", {}) or {}) for c in candidates
    }

    # same-category groups
    cat_groups: Dict[str, List[str]] = {}
    for c in candidates:
        cat = (
            info_of[c["candidate_id"]].get("category_l2")
            or info_of[c["candidate_id"]].get("category_l1")
            or ""
        )
        cat_groups.setdefault(cat, []).append(c["candidate_id"])
    cat_groups = {k: v for k, v in cat_groups.items() if len(v) > 1 and k}

    # same-brand groups
    brand_groups: Dict[str, List[str]] = {}
    for c in candidates:
        b = _norm_brand(info_of[c["candidate_id"]].get("brand_name", ""))
        brand_groups.setdefault(b, []).append(c["candidate_id"])
    brand_groups = {k: v for k, v in brand_groups.items() if len(v) > 1 and k}

    # near-duplicate titles
    ids = list(cid)
    near_dups = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            ta = _title_key(
                info_of[ids[i]].get("title")
                or info_of[ids[i]].get("product_name")
                or ""
            )
            tb = _title_key(
                info_of[ids[j]].get("title")
                or info_of[ids[j]].get("product_name")
                or ""
            )
            if ta and tb and SequenceMatcher(None, ta, tb).ratio() >= 0.85:
                near_dups.append([ids[i], ids[j]])

    # safe-continuation vs exploratory-jump relative to history
    continuation = {}
    for c in candidates:
        b = _norm_brand(info_of[c["candidate_id"]].get("brand_name", ""))
        cat = (
            info_of[c["candidate_id"]].get("category_l2")
            or info_of[c["candidate_id"]].get("category_l1")
            or ""
        )
        if b and b in history_brands:
            continuation[c["candidate_id"]] = "safe_brand_continuation"
        elif cat and cat in history_cats:
            continuation[c["candidate_id"]] = "safe_category_continuation"
        else:
            continuation[c["candidate_id"]] = "exploratory_jump"

    # source-top blockers: candidates ranked ABOVE the median source rank
    # (i.e. the strong-prior items the model must consciously decide to keep/override)
    ranked = sorted(
        [c for c in candidates if c.get("sasrec_rank") is not None],
        key=lambda c: c["sasrec_rank"],
    )
    blockers = [c["candidate_id"] for c in ranked[:3]]

    rel = {
        "same_category_groups": list(cat_groups.values()),
        "same_brand_groups": list(brand_groups.values()),
        "near_duplicate_titles": near_dups,
        "continuation_type": continuation,
    }
    rel["source_top_blockers"] = blockers
    txt = (
        "[candidate_relations] (deterministic, computed from metadata + history)\n"
        + _dumps(rel)
        + "\n"
    )
    txt += (
        "continuation_type flags whether each candidate continues a known "
        "brand/category or is an exploratory jump."
    )
    txt += (
        " source_top_blockers are the strongest collaborative priors — keep "
        "one at the top unless clear evidence promotes another candidate."
    )
    txt += "\n"
    return txt


def build_source_conditioned_prompt(
    sample_id: str,
    user_memory: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    history_titles: Optional[List[str]] = None,
    history_brands: Optional[set] = None,
    history_cats: Optional[set] = None,
    source_name: str = "SASRec",
):
    """Return the shared training/evaluation prompt."""
    candidate_ids = [c.get("candidate_id") for c in candidates]
    history_titles = history_titles or []
    history_brands = history_brands or set()
    history_cats = history_cats or set()

    parts = [f"{INSTRUCTION_SC}\n\n[sample_id] {sample_id}\n"]

    # Blocks A-D: user state, source order, item metadata and relations.
    parts.append(_user_state_block(user_memory, history_titles))
    parts.append(_retrieval_context_block(candidates, source_name=source_name))
    parts.append(_candidate_states_block(candidates))
    parts.append(_relation_context_block(candidates, history_brands, history_cats))

    # candidate ids + output schema
    parts.append(f"[candidate_ids] {json.dumps(candidate_ids)}\n")
    parts.append(
        "Output JSON with EXACTLY this schema:\n"
        "{\n"
        f'  "sample_id": "{sample_id}",\n'
        f'  "ranking": [{", ".join(repr(c) for c in candidate_ids)}],\n'
        '  "top_reason": "...",\n'
        '  "decision_rules": ["..."]\n'
        "}\n"
        "Rules:\n"
        "- 'ranking' MUST be a permutation containing every candidate_id exactly once.\n"
        "- Consider the source order a strong collaborative prior; preserve it when "
        "evidence is weak, override only with clear support.\n"
        "- Do not assume the next item repeats the most frequent history category.\n"
        "- Output a full ranked list, not edit actions. JSON only."
    )
    return rank_system_sc(source_name), "\n".join(parts)
