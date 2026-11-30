"""Degraded mode: useful answers without any LLM (outage, missing key, budget exhausted).

If the message contains something that looks like a model number, SKU or UPC, answer straight
from the catalog; otherwise apologise and point to support.
"""

from __future__ import annotations

import re

from app.agent.loop import Reply
from app.agent.state import Session
from app.tools.context import ToolContext
from app.tools.lookup import product_with_context
from app.tools.resolve import resolve
from app.tools.views import status_note

_CANDIDATE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9\-/]{2,}\b")


def degraded_reply(ctx: ToolContext, session: Session, text: str, support_url: str) -> Reply:
    for token in _candidates(text):
        res = resolve(ctx.catalog, ctx.retriever, token)
        if res.single:
            result = product_with_context(ctx, res.single)
            session.ledger.add(result.products, "")
            return Reply("answer", _describe(ctx, res.single.model_number), [res.single.model_number])
        if res.match_type == "family":
            session.ledger.add(res.products, "")
            lines = [f"**{token}** has {len(res.products)} variants in the catalog:", ""]
            for p in res.products[:8]:
                lines.append(f"- **{p.model_number}** ({p.variant_label}): MSRP ${p.msrp_usd:,.2f}, {p.status}")
            if len(res.products) > 8:
                lines.append(f"- …and {len(res.products) - 8} more; send a full model number for details.")
            lines.append("\nMSRP is the list price; retailer prices may vary.")
            return Reply("answer", "\n".join(lines), [p.model_number for p in res.products[:6]])

    return Reply("dont_know",
                 "Sorry, the assistant is temporarily limited right now. I can still look up a product "
                 "if you send its model number (for example GSR18V-535CN), or you can contact Bosch "
                 f"customer support: {support_url}.")


def _candidates(text: str) -> list[str]:
    tokens = [t for t in _CANDIDATE.findall(text) if any(c.isdigit() for c in t)]
    return tokens[:3]


def _describe(ctx: ToolContext, model: str) -> str:
    p = ctx.catalog.get(model)
    note = status_note(p, ctx.today)
    lines = [f"**{p.product_name}** ({p.model_number})",
             f"- Status: {note or p.status}",
             f"- MSRP ${p.msrp_usd:,.2f} (list price; retailer prices may vary)",
             f"- {p.short_description}",
             f"- [Product page]({p.product_url})"]
    if p.replacement_model:
        lines.append(f"- Official replacement listed: **{p.replacement_model}**")
    return "\n".join(lines)
