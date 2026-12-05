import os

import requests
from django.core.mail import send_mail as django_send_mail

BREVO_URL = "https://api.brevo.com/v3/smtp/email"


def send_mail(subject, message, from_email=None, recipient_list=None,
              fail_silently=False, html_message=None, **kwargs):
    """Brevo API key irundha HTTP API vazhiya anuppum (Render free la SMTP block).
    Illana pazhaya Django SMTP use pannum (local ku)."""
    api_key = os.environ.get("BREVO_API_KEY")
    if not api_key:
        return django_send_mail(
            subject, message, from_email, recipient_list,
            fail_silently=fail_silently, html_message=html_message, **kwargs,
        )

    payload = {
        "sender": {
            "name": "Handloom Crafts",
            "email": os.environ.get("BREVO_SENDER_EMAIL", ""),
        },
        "to": [{"email": e} for e in (recipient_list or [])],
        "subject": subject,
        "textContent": message,
    }
    if html_message:
        payload["htmlContent"] = html_message

    try:
        r = requests.post(
            BREVO_URL,
            headers={
                "api-key": api_key,
                "content-type": "application/json",
                "accept": "application/json",
            },
            json=payload,
            timeout=15,
        )
        if not r.ok:
            print("BREVO ERROR", r.status_code, r.text)
            r.raise_for_status()
        return 1
    except Exception:
        if fail_silently:
            return 0
        raise