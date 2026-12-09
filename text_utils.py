import re


def clean_text(text):
    """Lowercase the text and remove noise so TF-IDF sees clean words."""
    text = str(text).lower()
    # The dataset hides real links/emails/phones as placeholders like #URL_ab12#
    text = re.sub(r"#url_[a-z0-9]+#", " urltoken ", text)
    text = re.sub(r"#email_[a-z0-9]+#", " emailtoken ", text)
    text = re.sub(r"#phone_[a-z0-9]+#", " phonetoken ", text)
    # In real pasted text, turn actual links and emails into the same tokens
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+\.\S+", " emailtoken ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
