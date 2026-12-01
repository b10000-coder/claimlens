"""Gradio demo on top of the ClaimLens API.

CLAIMLENS_API=http://localhost:8080 uv run --group demo python demo/gradio_app.py [--share]
"""

import os
import sys

import gradio as gr
import httpx

API = os.environ.get("CLAIMLENS_API", "http://localhost:8080")

BADGE = {
    "SUPPORTS": "🟢 SUPPORTED",
    "REFUTES": "🔴 REFUTED",
    "CONFLICTING": "🟠 CONFLICTING EVIDENCE",
    "NEI": "⚪ NOT ENOUGH EVIDENCE",
}

EXAMPLES = [
    ["Vitamin D supplementation reduces the risk of fractures in older adults.", "claim"],
    ["Antibiotics are effective against viral infections.", "claim"],
    [
        "Statins lower LDL cholesterol. They may also reduce the risk of heart attacks, "
        "and taking them at night is required for them to work.",
        "answer",
    ],
    ["D vitamini takviyesi yaşlılarda kırık riskini azaltır.", "claim"],
]


def render(report: dict) -> str:
    if not report["claims"]:
        return "No checkable claim found."
    out = []
    if report.get("decomposition") == "fallback":
        out.append("_The decomposer returned nothing; the text was split into sentences._\n")
    for c in report["claims"]:
        route = (
            "✅ answered automatically" if c["route"] == "auto" else "👤 **sent to human review**"
        )
        out.append(f"### {BADGE[c['label']]}  ·  confidence {c['confidence']:.2f}  ·  {route}")
        out.append(f"> {c['claim']}\n")
        for d in c["documents"]:
            out.append(f"- **{d['label']}** ({d['confidence']:.2f}) — {d['title']}")
            for s in d["rationale"]:
                out.append(f"    - _{s}_")
        out.append("")
    t = report["timings_s"]
    out.append("Timings: " + ", ".join(f"{k} {v:.2f}s" for k, v in t.items() if v >= 0.01))
    return "\n".join(out)


def verify(text: str, mode: str) -> str:
    try:
        r = httpx.post(f"{API}/verify", json={"text": text, "mode": mode}, timeout=120)
        r.raise_for_status()
    except httpx.HTTPError as e:
        return f"API error: {e}"
    return render(r.json())


with gr.Blocks(title="ClaimLens") as demo:
    gr.Markdown(
        "# ClaimLens\nEvidence-grounded verification of medical claims against 5,183 "
        "scientific abstracts (SciFact). Research demo, **not medical advice**."
    )
    with gr.Row():
        text = gr.Textbox(label="Claim or answer", lines=4, scale=4)
        mode = gr.Radio(["claim", "answer"], value="claim", label="Input", scale=1)
    button = gr.Button("Verify", variant="primary")
    result = gr.Markdown()
    gr.Examples(EXAMPLES, [text, mode])
    button.click(verify, [text, mode], result)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, server_name="0.0.0.0")
