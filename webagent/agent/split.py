"""Split a look-up task with separate parts (one per website, product or item) into sub-tasks, one helper agent each.

Why: on tasks about 3 sites the single agent got lost between them (capability check 7 Dec, C11: "the latest
versions of Python, Node.js and Go" took many steps and failed), and the model never chose the delegate tool itself.
So code decides when to try a split: a cheap word check first, then one small model call writes the parts, and code
checks them. Tasks that act (fill, buy, send, a sheet, a log-in) are never split: helpers only look things up.
"""
from __future__ import annotations

import re

# A list of two or more separate things: "A, B and C", "compare A and B", "each of", "A vs B", Arabic lists.
LIST = re.compile(
    r"[\w.+#-]+,\s*[\w.+#-]+(?:\s+[\w.+#-]+){0,3},?\s+(?:and|or)\s+\w"   # Python, Node.js and Go
    r"|\bcompar\w*\b.{3,}?\b(?:and|with|to|against)\b"                   # compare A on X and Y
    r"|\beach of\b|\bvs\.?\s|\bversus\b|\bboth\b.{2,}?\band\b"
    r"|[،,]\s*\S+(?:\s+\S+){0,3}\s+و\S"                                    # أ، ب وج
    r"|قارن.{3,}?(?:\sو|\sمع\s|\sبين\s)|كل من", re.I)

# Tasks that do something (not only look things up), or work in one place: never split. Helpers cannot act
# (no approvals, no log-in, no uploads), and a sheet or form must be done by one agent in one tab.
ACTS = re.compile(
    r"\b(?:fill|submit|buy|purchase|place (?:an |the )?order|order (?:it|them|one|a|an|the)|checkout|check out|"
    r"add (?:it |them |\w+ )?to (?:the |my )?(?:cart|basket|bag|trolley|list|sheet)|"
    # "book" and "post" are also things ("the book Atomic Habits", "the latest post"): only the action counts
    r"(?:book|reserve) (?:me |us )?(?:a |an |the |my )?(?:flights?|hotels?|rooms?|tables?|tickets?|appointments?|"
    r"seats?|trips?|cars?|stays?|tours?)|(?:book|reserve) (?:it|them|now)|send|reply|"
    r"e-?mail (?:it|them|this|that|to|me)|post (?:it|this|that|them|a comment|a review|a reply)|publish|"
    r"tweet (?:it|this|that)|upload|download|log ?in|sign ?in|sign ?up|register|subscribe|pay|donate|transfer|"
    r"delete|remove|cancel|save (?:it|them|this|that|to|as|in)|write (?:it |them |\w+ )?(?:in|into|to)|"
    r"create (?:a|an|the|new)|my (?:account|inbox|orders?|cart|basket|profile|drive|files?|documents?|email|calendar)|"
    r"spreadsheet|excel|google (?:docs?|sheets?|drive)|docs\.google|(?:the|a|my|new) sheet|sheet\d|dashboard|"
    r"notepad|calculator|desktop)\b"
    r"|اشتر|اطلب|أرسل|ارسل|احجز|املأ|املا|عبئ|ادفع|احذف|ارفع|حمّل|شيت|اكسل|إكسل|جوجل شيت|حسابي|بريدي",
    re.I)

# The task is about the page or site that is open now: one agent there, not helpers with new tabs.
THIS_PAGE = re.compile(r"\bthis (?:page|site|website|list|tab|table|chat)\b|\bon the page\b|\bhere\b|"
                       r"هذه الصفحة|هذا الموقع|هنا", re.I)


def may_split(task: str, start_url: str = "", chat_page: str = "") -> bool:
    """Worth asking the model for parts: a list of separate things, nothing to act on, no page already open."""
    task = (task or "").strip()
    if start_url or chat_page or len(task.split()) < 5:
        return False
    return bool(LIST.search(task)) and not ACTS.search(task) and not THIS_PAGE.search(task)


def split_prompt(task: str, today: str, history: list[dict] | None = None) -> str:
    user = f"TASK: {task}\n{today}\n"
    if history:
        user += "EARLIER IN THIS CHAT (the task may build on it):\n" + "\n".join(
            f"- Q: {h.get('request', '')}\n  A: {(h.get('answer') or '')[:300]}" for h in history[-2:]) + "\n"
    return user


MOST_PARTS = 12   # more things than this do not fit in one task's time (10 minutes), even grouped


def clean_parts(data: dict, task: str, most: int = MOST_PARTS) -> list[str]:
    """The model's parts, or [] when they are not safe to give to helpers: fewer than 2 or more than `most`, one part
    too short or too long, a part that acts (buy, send, ...), the same part twice, or a part that is the whole task.
    One bad part means no split at all: dropping it would lose that part of the task."""
    parts = data.get("parts") if isinstance(data, dict) else None
    if not isinstance(parts, list) or not 2 <= len(parts) <= most:
        return []
    out: list[str] = []
    whole = re.sub(r"\W+", " ", task).strip().lower()
    for p in parts:
        p = re.sub(r"\s+", " ", str(p or "")).strip()
        key = re.sub(r"\W+", " ", p).strip().lower()
        if len(p.split()) < 3 or len(p) > 300 or ACTS.search(p) or key == whole or \
                key in (re.sub(r"\W+", " ", o).strip().lower() for o in out):
            return []
        out.append(p)
    return out


def group(parts: list[str], helpers: int) -> list[str]:
    """One part per helper, up to `helpers` (WA_MAX_HELPERS, 6 by default). With more parts than helpers, the first
    helpers take 2 (or more) parts each, in the task's order: 8 parts and 6 helpers give 2, 2, 1, 1, 1, 1. Before,
    parts past the limit were simply dropped (a 5-site task with 4 helpers lost its 5th site)."""
    helpers = max(1, helpers)
    if len(parts) <= helpers:
        return list(parts)
    out, i = [], 0
    for g in range(helpers):
        size = len(parts) // helpers + (1 if g < len(parts) % helpers else 0)
        chunk, i = parts[i:i + size], i + size
        if len(chunk) == 1:
            out.append(chunk[0])
            continue
        items = " ".join(f"({k}) {p.rstrip('. ')}." for k, p in enumerate(chunk, 1))
        arabic = any(re.search(r"[؀-ۿ]", p) for p in chunk)
        out.append((f"ابحث عن هذه الأشياء الـ {len(chunk)} وأجب عن كل واحد منها: " if arabic else
                    f"Do these {len(chunk)} look-ups and answer each one: ") + items)
    return out


def failed_parts(parts: list[str], notes: list[dict]) -> list[str]:
    """The parts no helper answered (run_helpers notes a part as "<part> -> <answer>" only when its helper finished)."""
    return [p for p in parts if not any(str(n.get("fact", "")).startswith(f"{p} -> ") for n in notes)]


def join_hint(step_n: int, parts: list[str], failed: list[str], combine: str = "") -> str:
    """What the main agent hears after the helpers: join their answers; redo only a part that failed."""
    if len(failed) == len(parts):
        return (f"Helper agents tried the {len(parts)} parts of this task (step {step_n}) and none finished. Do the "
                "task yourself, one part at a time, and note each answer before you go to the next part.")
    how = f" ({combine.strip().rstrip('.')})" if combine and combine.strip() else ""
    if not failed:
        return (f"Helper agents already did all {len(parts)} parts of this task (step {step_n}; their answers are in "
                f"NOTES). Do not open the same pages again. Call finish now with one answer that joins them{how}, "
                "and give each part's source link.")
    todo = "; ".join(f'"{p}"' for p in failed)
    return (f"Helper agents did {len(parts) - len(failed)} of the {len(parts)} parts of this task (step {step_n}; "
            f"their answers are in NOTES). Not done yet: {todo}. Look up ONLY that yourself, note it, then call finish "
            f"with one answer that joins all parts{how}, with each part's source link.")
