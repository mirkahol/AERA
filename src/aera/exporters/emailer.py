"""Email a findings report through SendGrid, for example to a city's accessibility office."""

from __future__ import annotations

import base64
import html
from collections.abc import Iterable, Sequence
from pathlib import Path

import requests

from aera.schema import Label, LabelType

SENDGRID_URL = "https://api.sendgrid.com/v3/mail/send"
SEVERITY_WORD = {1: "Low", 2: "Medium", 3: "High"}
QUALITY_WORD = {1: "Good", 2: "Okay", 3: "Low quality"}


class EmailError(RuntimeError):
    pass


def report_html(labels: Sequence[Label], title: str, intro: str = "") -> str:
    """An HTML report of problems (worst first), then the features recorded."""
    problems = sorted(
        (label for label in labels if not LabelType(label.label_type).is_feature),
        key=lambda label: (-label.severity, -label.confidence),
    )
    features = [label for label in labels if LabelType(label.label_type).is_feature]

    def rows(items: Iterable[Label], words: dict[int, str]) -> str:
        out = []
        for label in items:
            where = "no GPS fix"
            if label.lat is not None and label.lon is not None:
                link = f"https://www.openstreetmap.org/?mlat={label.lat}&mlon={label.lon}#map=19/{label.lat}/{label.lon}"
                where = f'<a href="{link}">{label.lat:.5f}, {label.lon:.5f}</a>'
            out.append(
                "<tr>"
                f"<td>{html.escape(label.label_type)}</td>"
                f"<td>{words[label.severity]}</td>"
                f"<td>{html.escape(label.description)}</td>"
                f"<td>{where}</td>"
                f"<td>{label.confidence_level} ({label.agree_count} of {label.n_experts} "
                "models agree)</td>"
                "</tr>"
            )
        return "\n".join(out)

    def table(heading: str, rating: str, body: str) -> str:
        if not body:
            return ""
        return (
            f"<h3>{heading}</h3>"
            '<table border="1" cellpadding="6" cellspacing="0" '
            'style="border-collapse:collapse;font-size:14px">'
            f"<tr><th>Type</th><th>{rating}</th><th>What was seen</th><th>Where</th>"
            f"<th>Confidence</th></tr>{body}</table>"
        )

    return (
        '<div style="font-family:Arial,Helvetica,sans-serif;max-width:900px">'
        f"<h2>{html.escape(title)}</h2>"
        + (f"<p>{html.escape(intro)}</p>" if intro else "")
        + f"<p>{len(problems)} possible barrier(s) and {len(features)} accessibility "
        "feature(s) were recorded.</p>"
        + table("Possible barriers", "Severity", rows(problems, SEVERITY_WORD))
        + table("Features recorded", "Quality", rows(features, QUALITY_WORD))
        + '<p style="color:#555;font-size:12px">These findings were produced by AI models '
        "reading photos taken by a survey robot. Nothing was measured on site, and each "
        "location is the camera's position, not the exact position of the item. Please "
        "treat them as places to inspect.</p></div>"
    )


def send_report(
    api_key: str | None,
    from_email: str | None,
    to: Sequence[str],
    subject: str,
    body_html: str,
    from_name: str = "AERA",
    attachments: Iterable[str | Path] = (),
) -> None:
    """Send the report. Raises :class:`EmailError` if SendGrid does not accept it."""
    if not api_key or not from_email:
        raise EmailError("SENDGRID_API_KEY and SENDGRID_FROM_EMAIL must both be set")
    if not to:
        raise EmailError("no recipients given")
    payload = {
        "personalizations": [{"to": [{"email": address} for address in to]}],
        "from": {"email": from_email, "name": from_name},
        "subject": subject,
        "content": [{"type": "text/html", "value": body_html}],
    }
    files = [Path(a) for a in attachments]
    if files:
        payload["attachments"] = [
            {
                "content": base64.b64encode(path.read_bytes()).decode(),
                "filename": path.name,
                "disposition": "attachment",
            }
            for path in files
        ]
    response = requests.post(
        SENDGRID_URL,
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60,
    )
    if response.status_code >= 300:
        raise EmailError(f"SendGrid refused the message: {response.status_code} {response.text}")
