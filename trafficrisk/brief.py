"""Plain-language assessment. Rules write it; an optional LLM may reword but must keep numbers and the caveat."""
from __future__ import annotations

import json
import re
from typing import Callable

from .llm import LLMConfig, chat as http_chat

SYSTEM = ("Rewrite this road-risk note for a safety officer in 2-3 sentences. Keep every number exactly and add none. "
          'Do not imply the model is accurate or that any individual will be harmed. Reply with JSON {"text": str}.')
CAVEAT = ("Weak signal: on historical data this model ranks risk only modestly better than chance (AUC about 0.6). Use it to "
          "prioritise attention, not to predict individual accidents.")


def rule_text(a: dict) -> str:
    t = (f"Estimated chance that an accident in this context is serious or fatal: {a['p_serious_or_fatal']:.0%} "
         f"({a['vs_average']:.1f}x the average, {a['band']}).")
    up = [f["feature"].replace("_", " ").lower() for f in a["factors"] if f["effect"] == "raises risk"]
    if up:
        t += " Factors raising it: " + ", ".join(up) + "."
    return t


def _nums(s: str) -> set[str]:
    return set(re.findall(r"\d+\.?\d*", s))


class Briefer:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def write(self, a: dict) -> dict:
        text, mode = rule_text(a), "rules"
        if self.llm:
            try:
                msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], None)
                raw = (msg.get("content") or "").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").removeprefix("json").strip()
                cand = str(json.loads(raw)["text"]).strip()[:700]
                if _nums(cand) == _nums(text):
                    text, mode = cand, f"llm:{self.llm.model}"
            except Exception:
                pass
        return {"text": text, "mode": mode, "caveat": CAVEAT}
