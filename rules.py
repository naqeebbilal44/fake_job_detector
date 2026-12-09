"""Rule-based red flag checks for job and internship postings.

Each check looks at the raw text and returns a list of findings.
A finding says what was found, why it matters and how serious it is.
"""
import re

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.in", "ymail.com", "hotmail.com",
    "outlook.com", "live.com", "rediffmail.com", "protonmail.com",
}

# Phrases like "no registration fee" must not count as a fee request
NEGATED_FEE_PATTERNS = [
    r"\b(?:no|zero|without(?:\s+any)?)\s+(?:\w+\s+){0,2}(?:fee|fees|deposit|charges|payment|money)\b",
    r"\b(?:do not|don't|never|does not|doesn't)\s+(?:ask\s+for|charge|take|collect|require)\s+(?:any\s+)?(?:\w+\s+){0,2}(?:fee|fees|deposit|charges|payment|money)\b",
    r"\bfree\s+of\s+(?:cost|charge)\b",
]

FEE_PATTERNS = [
    r"\b(?:registration|application|processing|joining|training|security|refundable|admission|verification|interview|kit|onboarding|uniform|laptop|certification)\s+(?:fee|fees|charge|charges|deposit|amount)\b",
    r"\bpay\s+(?:rs\.?|inr|₹|\$|usd)\s?\d",
    r"\b(?:pay|send|transfer|deposit)\s+(?:a\s+|the\s+|some\s+)?(?:small\s+|one[- ]time\s+)?(?:amount|money|fee)\b",
    r"\b(?:fee|amount|money)\s+(?:has to|must|needs to|will need to|is to)\s+be\s+(?:paid|deposited|transferred)\b",
]

# A request verb followed shortly by a sensitive item, e.g. "send your bank details"
PERSONAL_INFO_PATTERN = re.compile(
    r"\b(?:send|share|submit|provide|give|upload|attach|email|whatsapp|enter)\b"
    r"[^.\n]{0,60}?"
    r"\b(?:bank|account number|debit card|credit card|atm card|card number|cvv|otp|upi|"
    r"password|net banking|aadhaar|aadhar|pan card|passport(?!\s*-?\s*size)|ssn|social security)\b"
)

HYPE_PHRASES = [
    "guaranteed income", "guaranteed salary", "guaranteed earning",
    "guaranteed payment", "easy money", "earn daily", "daily payment",
    "daily payout", "weekly payout", "unlimited income", "unlimited earning",
    "get rich", "100% guaranteed", "without any work", "earn from home",
    "earn money from home", "earn lakhs",
]

ENTRY_LEVEL_WORDS = [
    "fresher", "freshers", "no experience", "without experience", "intern",
    "internship", "student", "beginner", "10th pass", "12th pass",
    "anyone can apply", "housewives",
]

PAY_PATTERN = re.compile(
    r"(?<![a-z])(₹|rs\.?|inr|\$|usd)\s?([\d,]+)\s*(?:/-)?\s*"
    r"(?:(?:/|per|a)\s*(day|week|month|hour)|(daily|weekly|monthly))"
)
MONTHS_FACTOR = {"day": 30, "daily": 30, "week": 4, "weekly": 4,
                 "month": 1, "monthly": 1, "hour": 160}
HIGH_MONTHLY_PAY = {"INR": 150000, "USD": 5000}

SCAM_PHRASES = [
    "no interview", "without interview", "direct selection", "selected directly",
    "direct joining", "no skills required", "no qualification", "anyone can apply",
    "copy paste", "copy and paste", "typing job", "like and share",
    "subscribe to", "rate products", "network marketing", "multi-level", "mlm",
    "crypto trading", "forex trading", "refer and earn",
]

URGENCY_PHRASES = [
    "urgent hiring", "urgently required", "hiring urgently", "hurry",
    "limited seats", "limited vacancies", "limited slots", "only few seats",
    "act now", "last chance", "apply immediately", "today only", "don't miss",
]

VAGUE_COMPANY_PHRASES = [
    "reputed company", "leading company", "top company", "well known company",
    "reputed mnc", "leading mnc", "multinational company", "our client",
    "confidential company",
]

COMPANY_WORDS_PATTERN = re.compile(
    r"\b(?:pvt|private limited|ltd|llp|inc|corp|corporation|limited|technologies|"
    r"solutions|systems|about us|about the company|about company|who we are|"
    r"company profile|our company|headquartered|founded|established)\b"
)
WEBSITE_PATTERN = re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(?:com|in|org|net|io|co)\b")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")


def make_finding(category, message, weight, severity):
    return {"category": category, "message": message,
            "weight": weight, "severity": severity}


def find_phrases(text, phrases):
    """Return the phrases from the list that appear as whole words in text."""
    return [p for p in phrases if re.search(r"\b" + re.escape(p) + r"\b", text)]


def check_fee_request(text):
    lowered = text.lower()
    for pattern in NEGATED_FEE_PATTERNS:
        lowered = re.sub(pattern, " ", lowered)

    for pattern in FEE_PATTERNS:
        match = re.search(pattern, lowered)
        if match:
            return [make_finding(
                "Fee request",
                f'Asks the candidate to pay money ("{match.group(0).strip()}"). '
                "Genuine employers do not charge applicants.",
                40, "high")]
    return []


def check_personal_info(text):
    match = PERSONAL_INFO_PATTERN.search(text.lower())
    if match:
        return [make_finding(
            "Personal or financial information",
            f'Asks for sensitive details ("{match.group(0).strip()[:70]}"). '
            "Bank, card, OTP or ID details should never be shared during hiring.",
            30, "high")]
    return []


def check_unrealistic_pay(text):
    lowered = text.lower()
    hype = find_phrases(lowered, HYPE_PHRASES)
    is_entry_level = bool(find_phrases(lowered, ENTRY_LEVEL_WORDS))

    high_pay_text = None
    for match in PAY_PATTERN.finditer(lowered):
        symbol, amount, period_a, period_b = match.groups()
        currency = "USD" if symbol in ("$", "usd") else "INR"
        monthly = int(amount.replace(",", "") or 0) * MONTHS_FACTOR[period_a or period_b]
        if is_entry_level and monthly >= HIGH_MONTHLY_PAY[currency]:
            high_pay_text = match.group(0).strip()
            break

    if not hype and not high_pay_text:
        return []

    parts = []
    if hype:
        parts.append(f'income promises like "{hype[0]}"')
    if high_pay_text:
        parts.append(f'a very high pay ("{high_pay_text}") for an entry-level role')
    weight = 30 if (hype and high_pay_text) else 20
    return [make_finding("Unrealistic salary promise",
                         "Contains " + " and ".join(parts) + ".", weight, "medium")]


def check_scam_wording(text):
    matched = find_phrases(text.lower(), SCAM_PHRASES)
    if not matched:
        return []
    shown = ", ".join(f'"{p}"' for p in matched[:3])
    return [make_finding("Suspicious recruitment language",
                         f"Uses wording common in scam postings: {shown}.",
                         15, "medium")]


def check_contact_details(text):
    lowered = text.lower()
    findings = []

    for domain in EMAIL_PATTERN.findall(lowered):
        if domain in FREE_EMAIL_DOMAINS:
            findings.append(make_finding(
                "Suspicious contact details",
                f"Recruiter uses a free email address ({domain}) instead of a company email.",
                12, "medium"))
            break

    if re.search(r"\b(?:whatsapp|telegram|wa\.me|t\.me)\b", lowered):
        findings.append(make_finding(
            "Suspicious contact details",
            "Asks candidates to contact or be interviewed through WhatsApp or Telegram.",
            15, "medium"))

    if re.search(r"\b(?:bit\.ly|tinyurl\.com|cutt\.ly|rb\.gy|goo\.gl|shorturl\.at)\b", lowered):
        findings.append(make_finding(
            "Suspicious contact details",
            "Uses a shortened link, which hides where it really leads.",
            10, "low"))
    return findings


def check_company_info(text):
    lowered = text.lower()
    findings = []

    without_emails = EMAIL_PATTERN.sub(" ", lowered)
    if not COMPANY_WORDS_PATTERN.search(lowered) and not WEBSITE_PATTERN.search(without_emails):
        findings.append(make_finding(
            "Missing company information",
            "No company name, description or website could be found in the posting.",
            10, "low"))

    vague = find_phrases(lowered, VAGUE_COMPANY_PHRASES)
    if vague:
        findings.append(make_finding(
            "Missing company information",
            f'Describes the company vaguely ("{vague[0]}") without naming it.',
            8, "low"))
    return findings


def check_unprofessional_style(text):
    findings = []
    lowered = text.lower()

    letters = [c for c in text if c.isalpha()]
    if len(letters) > 80 and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        findings.append(make_finding(
            "Unprofessional description",
            "Large parts of the text are written in capital letters.", 8, "low"))

    if text.count("!") >= 3:
        findings.append(make_finding(
            "Unprofessional description",
            "Uses many exclamation marks, which is unusual for formal job postings.",
            5, "low"))

    urgency = find_phrases(lowered, URGENCY_PHRASES)
    if urgency:
        findings.append(make_finding(
            "Unprofessional description",
            f'Creates pressure to act quickly ("{urgency[0]}").', 10, "medium"))

    if len(text.split()) < 40:
        findings.append(make_finding(
            "Unprofessional description",
            "The description is very short and gives few details about the role.",
            10, "low"))
    return findings


ALL_CHECKS = [
    check_fee_request,
    check_personal_info,
    check_unrealistic_pay,
    check_scam_wording,
    check_contact_details,
    check_company_info,
    check_unprofessional_style,
]


def check_rules(text):
    """Run every check. Returns (rule_score from 0 to 100, list of findings)."""
    findings = []
    for check in ALL_CHECKS:
        findings.extend(check(text))

    findings.sort(key=lambda finding: finding["weight"], reverse=True)
    score = min(sum(finding["weight"] for finding in findings), 100)
    return score, findings
