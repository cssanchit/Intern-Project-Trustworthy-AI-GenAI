"""Shared, offline comparison view for the notebook and workstation reports."""

from html import escape
from math import isfinite


def _number(value):
    if value is None:
        return "Unavailable"
    if not isfinite(value):
        raise ValueError("A comparison measurement is not finite")
    return f"{value:.8g}"


def _table(headings, rows):
    head = "".join(f'<th scope="col">{escape(title)}</th>' for title in headings)
    body = []
    for name, *values in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
        body.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    return (
        f'<div style="overflow-x:auto"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _scatter(pca):
    """Fit the viewport to the displayed points. PCA itself was fitted on training only."""
    points = pca["points"]
    if not points:
        return "<p>No projected positions available.</p>"
    pc1, pc2 = pca["shares"]

    def bounds(values):
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.04 or 1
        return lo - pad, hi + pad

    left, right = bounds([p[3] for p in points])
    low, high = bounds([p[4] for p in points])
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" role="img" '
            'style="display:block;width:100%;max-width:820px;margin:auto" '
            'font-family="system-ui,sans-serif" font-size="15" fill="#183049">'
        ),
        (
            f"<title>Activation differences for {len(points)} token positions. "
            f"PC1 and PC2 explain {pc1 + pc2:.2%} of training variation.</title>"
        ),
        (
            "<desc>Blue dots mark training positions, orange squares mark validation "
            "positions and green diamonds mark test positions.</desc>"
        ),
        '<rect x="104" y="18" width="568" height="252" fill="#f5f9fc"/>',
    ]
    for i in range(5):
        x, y = 104 + 142 * i, 270 - 63 * i
        u, v = left + (right - left) * i / 4, low + (high - low) * i / 4
        svg.extend(
            [
                f'<path d="M{x} 18V270 M104 {y}H672" stroke="#d5e1ea"/>',
                f'<text x="{x}" y="293" text-anchor="middle">{u:.3g}</text>',
                f'<text x="95" y="{y + 5}" text-anchor="end">{v:.3g}</text>',
            ]
        )
    svg.extend(
        [
            f'<text x="388" y="325" text-anchor="middle">PC1 ({pc1:.2%})</text>',
            f'<text transform="translate(18 144) rotate(-90)" text-anchor="middle">PC2 ({pc2:.2%})</text>',
        ]
    )
    # Draw test positions last so the training cloud cannot obscure them.
    for split, colour in (("training", "#39699e"), ("validation", "#b54d05"), ("test", "#007260")):
        svg.append(f'<g fill="{colour}" fill-opacity="{0.45 if split == "training" else 0.85}">')
        for group, row, pos, u, v in points:
            if split != group:
                continue
            x = 104 + (u - left) * 568 / (right - left)
            y = 270 - (v - low) * 252 / (high - low)
            tip = f"<title>{split} · row {int(row)} · position {int(pos)} · ({u:.5g}, {v:.5g})</title>"
            if split == "training":
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5">{tip}</circle>')
            elif split == "validation":
                svg.append(f'<rect x="{x - 3:.2f}" y="{y - 3:.2f}" width="6" height="6">{tip}</rect>')
            else:
                svg.append(
                    f'<path d="M{x:.2f} {y - 5:.2f}l5 5-5 5-5-5Z" stroke="white" stroke-width=".7">{tip}</path>'
                )
        svg.append("</g>")
    svg.append("</svg>")
    return "".join(svg)


def comparison_html(study):
    """Render the measured values without recomputing a fit or loading models."""
    test, pca = study["test"], study["pca"]
    n = int(study["n_test"])
    names = {"crosscoder": "Crosscoder", "diff_sae": "Diff-SAE"}
    weights = study.get("weights")
    weight_value = "Unavailable"
    if weights:
        weight_value = (
            f"{weights['relative_norm']:.5%} · {weights['name']} "
            f"({weights['count']} {weights['unit']} scanned)"
        )
    summary = [
        ("Weights", "Largest relative update across checkpoints", weight_value),
        ("Output", "Mean next-token KL (parent to tuned)", f"{_number(test['kl'])} nats"),
        ("Activations", "Mean length of the change vector (L2)", _number(test["l2"])),
        ("PCA · 2 components", "Change FVE", _number(test["pca"])),
        *((label, "Change FVE", _number(test[key])) for key, label in names.items()),
    ]
    scale_rows, notes = [], []
    for key, label in names.items():
        m = study["methods"][key]
        active, first = int(m["active"]), int(m["first"])
        training = str(int(m["train_active"]))
        if "n_train" in study:
            training += f"/{int(study['n_train'])}"
        scale_rows.append(
            [
                f"{label} #{int(m['feature'])}",
                training,
                f"{active}/{n}",
                *(_number(m[k]) for k in ("beta", "original", "removed", "scaled")),
            ]
        )
        if not active:
            notes.append(
                f"The {label} feature never activated on these test positions. "
                "These examples cannot show whether it helps."
            )
        elif first * 2 > active:
            notes.append(
                f"For the {label} feature, {first} of {active} test activations "
                "occurred at position 0. Check whether it tracks the start of a passage."
            )
    shared = study["methods"]["crosscoder"]["shared"]
    streams = [
        (label, _number(shared[key]["beta"]), _number(shared[key]["fve"]))
        for key, label in (("parent", "Parent"), ("tuned", "Tuned"))
    ]
    return "".join(
        [
            """<div class="md-study"><style>
        .md-study{font:15px/1.5 system-ui,sans-serif;background:white;color:#183049}
        .md-study h2,.md-study h3{color:#103f60;margin:1em 0 .5em}
        .md-study table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
        .md-study th,.md-study td{padding:8px;text-align:left;border-bottom:1px solid #d6e0e5;
            color:#183049;overflow-wrap:normal;vertical-align:top}
        .md-study thead th{background:#e9f3f7}
        .md-study tbody th{background:transparent;white-space:nowrap}
        .md-study td:last-child{overflow-wrap:anywhere;min-width:6em}
        .md-study svg g>*:hover{fill:#161a20;fill-opacity:1;stroke:#161a20;stroke-width:2}
        </style><h2>Compare the methods</h2>""",
            (
                f"<p>Block {int(study['layer'])} · {n} test positions. The weight update describes the whole "
                "model pair. Compare the three change FVE scores on the same inputs. Higher is better. "
                "Zero ties the training mean.</p>"
            ),
            _table(["Signal", "Measurement", "Result"], summary),
            "<h3>How much variation do two directions capture?</h3>",
            (
                f"<p>PC1 and PC2 together explain {sum(pca['shares']):.2%} of training variation. "
                "Each point shows one token’s change on those axes. The plot shows up to 1,200 positions. "
                "Hover for the cache row and position.</p>"
            ),
            (
                '<div style="display:flex;gap:1em;justify-content:center;flex-wrap:wrap">'
                '<b style="color:#39699e">● Training</b><b style="color:#b54d05">■ Validation</b>'
                '<b style="color:#007260">◆ Test</b></div>'
            ),
            _scatter(pca),
            "<h3>Does one feature help reconstruction?</h3>",
            (
                "<p>Count active positions for each feature selected on validation. The last three columns "
                "show test change FVE when we keep, remove or rescale that contribution. "
                "We fit each multiplier on training data with the other features fixed.</p>"
            ),
            _table(
                [
                    "Feature",
                    "Active train",
                    "Active test",
                    "Multiplier",
                    "Original",
                    "Removed",
                    "Scaled",
                ],
                scale_rows,
            ),
            *(f"<p>{note}</p>" for note in notes),
            "<h3>Can one crosscoder direction help both models?</h3>",
            (
                "<p>Use only the selected activation and the tuned decoder direction. Fit a separate training "
                "multiplier for each model. Here FVE measures improvement over that model’s own mean vector. "
                "These reconstruction checks leave the language models unchanged.</p>"
            ),
            _table(["Model", "Multiplier", "Single-feature test FVE"], streams),
            "</div>",
        ]
    )
