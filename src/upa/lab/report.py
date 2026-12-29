"""Plain-English portfolio report: Claude if an API credential exists, else rules."""
from __future__ import annotations

import os

MODEL = "claude-opus-5-5"

SYSTEM = (
    "You are a careful portfolio analyst writing for a retail investor. Use ONLY the "
    "numbers in the facts provided; never invent figures. Write 5-8 short bullet points "
    "covering: how the portfolio did versus SPY, concentration and diversification, the "
    "biggest risks, what the factor/sector exposure implies, and one or two things worth "
    "investigating. Mention that results are historical and this is not investment advice. "
    "Plain language, no jargon without a one-line explanation."
)


def rule_based_report(f: dict) -> str:
    """Deterministic fallback so the page works without any API credential."""
    out = []
    p, b = f["perf"], f["bench"]
    verb = "beat" if p["CAGR"] > b["CAGR"] else "trailed"
    out.append(f"- Over the period the portfolio returned {p['CAGR']:.1%} a year and {verb} SPY "
               f"({b['CAGR']:.1%}), with {p['Volatility']:.1%} volatility vs {b['Volatility']:.1%}.")
    out.append(f"- Worst peak-to-trough fall: {p['Max drawdown']:.1%} (SPY {b['Max drawdown']:.1%}). "
               f"Beta {p['Beta vs SPY']:.2f}: it moved {abs(p['Beta vs SPY']):.2f}x as much as the market.")
    top = f["top_weights"]
    out.append("- Largest positions: " + ", ".join(f"{t} {w:.0%}" for t, w in top) +
               f". Average pairwise correlation is {f['avg_corr']:.2f} "
               f"({'high - diversification is limited' if f['avg_corr'] > 0.6 else 'moderate'}).")
    if f.get("sectors"):
        s = max(f["sectors"].items(), key=lambda kv: kv[1])
        out.append(f"- Biggest sector: {s[0]} at {s[1]:.0%} of the portfolio.")
    if f.get("factors"):
        k = max(f["factors"].items(), key=lambda kv: abs(kv[1]))
        out.append(f"- Strongest style tilt (excluding market): {k[0]} loading {k[1]:+.2f}.")
    out.append(f"- Daily 95% Value-at-Risk is {f['var']:.1%}: on 1 day in 20 expect a loss at least that large.")
    out.append("- Historical results do not predict the future; this is not investment advice.")
    return "\n".join(out)


def ai_report(facts: dict) -> tuple[str, str]:
    """Return (text, source). Falls back to the rule-based report on any failure."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or _has_cli_profile()):
        return rule_based_report(facts), "rules (no Claude credential found)"
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=2000, system=SYSTEM,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": "Portfolio facts (JSON):\n" + _dump(facts)}],
        )
        if resp.stop_reason == "refusal":
            return rule_based_report(facts), "rules (Claude declined)"
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return (text or rule_based_report(facts)), f"Claude ({resp.model})"
    except Exception as e:  # noqa: BLE001
        return rule_based_report(facts), f"rules (Claude call failed: {type(e).__name__})"


def _dump(o) -> str:
    import json
    return json.dumps(o, default=float, indent=1)


def _has_cli_profile() -> bool:
    from pathlib import Path
    return (Path.home() / ".config" / "anthropic").exists()
