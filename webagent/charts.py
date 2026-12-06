"""Charts in an answer. A ```chart block holds one chart as JSON ({"type": "bar"|"pie"|"line", "title", "labels",
"values"}), and the app's page draws it. Code makes the charts from a sheet's own numbers (never the model), and
everything that reads an answer as words (voice, chat history, judges, exports) leaves the blocks out.

Local 6 Dec: "take this sheet and do some analysis, and build simple dashboard" gave correct tables, and the person
asked "it doesn't open a charts? draw a charts i mean"."""
from __future__ import annotations

import json
import re

CHART_FENCE = re.compile(r"\n*```chart[ \t]*\n.*?\n```[ \t]*", re.S)
WANTS_CHART = re.compile(r"\b(dashboards?|charts?|graphs?|visuali[sz]\w*|visuals?|plots?|diagrams?|pie)\b|"
                         r"لوحة|داشبورد|رسم|رسوم|مخطط|بيان[يى]", re.I)


def chart_block(spec: dict) -> str:
    return "```chart\n" + json.dumps(spec, ensure_ascii=False) + "\n```"


def without_charts(text: str | None) -> str:
    """The answer as words only: chart blocks are for the page, not for voice, history or a model."""
    return CHART_FENCE.sub("", str(text or "")).strip()
