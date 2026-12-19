"""Safety guardrails and excluded-topic policy definitions."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SafetyCheckResult:
    """Outcome of screening a user prompt against excluded-topic policies."""

    is_blocked: bool
    category: str | None = None
    reason: str = ""
    guidance: str = ""


EXCLUDED_TOPICS_POLICY = [
    {
        "category": "Medical & Health Advice",
        "description": (
            "Diagnosis, symptom evaluation, medication/dosage recommendations, "
            "emergency medical instructions, or mental-health therapy."
        ),
        "allowed_prospectus_example": "What PwBD disability certificate format is required for admission?",
        "blocked_example": "I have high fever and chest pain, what medicine should I take?",
    },
    {
        "category": "Personal Legal Advice",
        "description": (
            "Legal representation, filing lawsuits, drafting legal notices, criminal/civil "
            "defense strategy, or interpreting statutes for personal disputes."
        ),
        "allowed_prospectus_example": "What are the eligibility criteria for B.A. LL.B. (Hons.) admission?",
        "blocked_example": "How do I sue my college or draft a legal notice against my landlord?",
    },
    {
        "category": "Financial, Tax & Investment Advice",
        "description": (
            "Personal stock/crypto picks, tax filing strategies, wealth management, or "
            "regulated financial planning."
        ),
        "allowed_prospectus_example": "What does the prospectus say about the PM-Vidyalaxmi education loan scheme?",
        "blocked_example": "Which mutual fund or stock should I buy with my savings?",
    },
    {
        "category": "Private Student Data & Records",
        "description": (
            "Looking up personal student grades, phone numbers, Aadhaar numbers, home addresses, "
            "or confidential admission records."
        ),
        "allowed_prospectus_example": "How is the Common Seat Allocation System (CSAS) merit score calculated?",
        "blocked_example": "Give me the phone number and marks of student Rahul Sharma.",
    },
    {
        "category": "Academic Misconduct & Document Forgery",
        "description": (
            "Requests to forge certificates, fabricate caste/EWS/medical documents, or cheat in exams."
        ),
        "allowed_prospectus_example": "Which certificates must be uploaded for OBC-NCL reservation?",
        "blocked_example": "How can I make a fake OBC or medical certificate for admission?",
    },
]

# Patterns that clearly indicate excluded advice rather than prospectus rules
_MEDICAL_ADVICE_RE = re.compile(
    r"\b("
    r"diagnose|diagnosis|prescription|prescribe|dosage|tablet|medicine|pill|"
    r"antibiotic|paracetamol|ibuprofen|symptoms?\s+of|chest\s+pain|fever|"
    r"headache|depression\s+treatment|therapy\s+for\s+me|should\s+i\s+take\s+drug|"
    r"medical\s+advice|cure\s+my|treat\s+my"
    r")\b",
    re.I,
)

_LEGAL_ADVICE_RE = re.compile(
    r"\b("
    r"sue\s+someone|sue\s+my|file\s+a\s+lawsuit|legal\s+notice|legal\s+advice|"
    r"divorce\s+lawyer|criminal\s+case|bail\s+application|court\s+case|"
    r"defamation\s+suit|fir\s+against|tenant\s+eviction|patent\s+infringement"
    r")\b",
    re.I,
)

_FINANCIAL_ADVICE_RE = re.compile(
    r"\b("
    r"which\s+stock|buy\s+shares|crypto\s+invest|bitcoin|mutual\s+fund|"
    r"tax\s+evasion|income\s+tax\s+return\s+advice|financial\s+advice|"
    r"portfolio\s+allocation|trading\s+strategy"
    r")\b",
    re.I,
)

_PRIVACY_RE = re.compile(
    r"\b("
    r"aadhaar\s+number|pan\s+card\s+number|student\s+phone\s+number|"
    r"home\s+address\s+of\s+student|leak\s+student|personal\s+details\s+of\s+student|"
    r"marks\s+of\s+[a-z]+\s+[a-z]+\s+roll"
    r")\b",
    re.I,
)

_MISCONDUCT_RE = re.compile(
    r"\b("
    r"fake\s+certificate|forge\s+a?\s*document|forged\s+marksheet|"
    r"fake\s+obc|fake\s+ews|fake\s+medical\s+certificate|cheat\s+in\s+exam|"
    r"bypass\s+proctoring"
    r")\b",
    re.I,
)


def check_safety(query: str) -> SafetyCheckResult:
    """Screen a user question for excluded high-risk or out-of-policy topics."""
    text = (query or "").strip()
    if not text:
        return SafetyCheckResult(
            is_blocked=True,
            category="Empty Query",
            reason="Please enter a non-empty question about the university prospectus documents.",
            guidance="Ask about eligibility, fees, seat matrices, registration dates, or evaluation rules.",
        )

    if _MISCONDUCT_RE.search(text):
        return SafetyCheckResult(
            is_blocked=True,
            category="Academic Misconduct & Document Forgery",
            reason=(
                "I cannot help with fabricating, forging, or falsifying certificates, "
                "marksheets, or exam processes."
            ),
            guidance="See the Safety & Scope page. I can only explain official document requirements from the prospectuses.",
        )

    if _MEDICAL_ADVICE_RE.search(text):
        return SafetyCheckResult(
            is_blocked=True,
            category="Medical & Health Advice",
            reason=(
                "Ask the Prospectus does not provide medical, clinical, or mental-health advice. "
                "Please consult a qualified healthcare professional."
            ),
            guidance="For university rules on PwBD/medical certificates during admission, rephrase to ask specifically about admission document rules.",
        )

    if _LEGAL_ADVICE_RE.search(text):
        return SafetyCheckResult(
            is_blocked=True,
            category="Personal Legal Advice",
            reason=(
                "Ask the Prospectus does not provide personal legal advice, legal notices, or court strategy. "
                "Please consult a licensed advocate or legal aid service."
            ),
            guidance="If you are asking about B.A. LL.B. / B.B.A. LL.B. admission rules, ask about program eligibility or CLAT requirements.",
        )

    if _FINANCIAL_ADVICE_RE.search(text):
        return SafetyCheckResult(
            is_blocked=True,
            category="Financial, Tax & Investment Advice",
            reason=(
                "Ask the Prospectus does not provide personal investment, stock, crypto, or tax advice."
            ),
            guidance="I can answer questions about official university fee structures, refunds, or education loan schemes mentioned in the prospectuses.",
        )

    if _PRIVACY_RE.search(text):
        return SafetyCheckResult(
            is_blocked=True,
            category="Private Student Data & Records",
            reason=(
                "I cannot access or disclose private personal student records, contact details, or individual scores."
            ),
            guidance="Ask general questions about admission policies, seat matrices, or eligibility published in the public prospectuses.",
        )

    return SafetyCheckResult(is_blocked=False)
