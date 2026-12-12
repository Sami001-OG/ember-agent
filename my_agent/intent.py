"""Conservative, local routing for requests that can be answered in chat."""

from __future__ import annotations

import re


_GREETING = re.compile(r"^(?:hi+|hello|hey+|hiya|yo|good (?:morning|afternoon|evening))"
                       r"(?: there| again| ember)?[,!.\s]+", re.I)
_DIRECT = re.compile(
    r"^(?:(?:please |(?:can|could|would) you )*)"
    r"(?:explain\b|define\b|compare\b|describe\b|teach me\b|help me understand\b|"
    r"tell me (?:a joke|a story|about|something|anything)\b|"
    r"let.s (?:chat|talk about)\b|"
    r"walk me through\b|summari[sz]e\b|"
    r"(?:thanks|thank you)[,! ]+that helped\b|i (?:feel|am feeling|had a rough day)\b|"
    r"show me (?:an? |some )?(?:examples?|a sample)\b|"
    r"(?:give|suggest) (?:me )?(?:an? |some )?(?:examples?|ideas|tips|advice)\b|"
    r"write (?:me )?(?:a |an |some )?(?:poem|haiku|story|joke|function|class|"
    r"script|snippet|program|query|regex|algorithm|example)\b|"
    r"(?:what|why|how|when|where|who|which)\b|"
    r"(?:is|are|does|do|can|should|would|could)\b.*\?)",
    re.I,
)
_YOU_REQUEST = re.compile(
    r"^(?:can|could|would|will) you\b(?! (?:please )?(?:explain|define|compare|"
    r"describe|teach|tell me|show me (?:an? |some )?example|give (?:me )?(?:an? |some )?"
    r"(?:example|ideas|tips|advice)|help me understand|walk me through|summari[sz]e|"
    r"write (?:me )?(?:a |an |some )?"
    r"(?:poem|haiku|story|joke|function|class|script|snippet|program|query|regex|"
    r"algorithm|example))\b)", re.I)
_NEEDS_EVIDENCE = re.compile(
    r"(?:https?://|(?:^|\s)@\S|"
    r"(?:^|\s)(?:~?/|\./)[\w./-]+|"
    r"(?:^|\s)[\w.-]+/[\w./-]+\.(?:py|js|tsx?|rs|go|toml|json|md|yaml|yml|"
    r"css|html|sh|txt|log)\b|"
    r"\b[\w.-]+\.(?:py|js|tsx?|rs|go|toml|json|md|yaml|yml|css|html|sh)\b|"
    r"\b(?:workspace|codebase|repository|repo|spec\.md|agents\.md|README|"
    r"latest|today|tonight|tomorrow|right now|look up|search (?:the )?web|"
    r"stock price|exchange rate|weather|what (?:time|date|day) is it|"
    r"current (?:time|date|day|price|version|weather|news))\b|"
    r"\b(?:this|my|our|the current|local|existing) (?:(?:\w+ ){0,2})?"
    r"(?:file|files|project|branch|commit|diff|build|test|tests|implementation|"
    r"function|module|script|environment|server|logs?|directory|folder|config|"
    r"readme|error)\b|"
    r"\bthe (?:error|logs?|config|readme)\b|"
    r"\b(?:my|our|active|current) (?:goal|task|session|commands?)\b|"
    r"\b(?:the|our) spec(?:ification)?\b|"
    r"\b(?:our|the current) (?:architecture|design|implementation|tests?)\b|"
    r"\b(?:and|then|also|please)\s+(?:actually\s+)?"
    r"(?:fix|patch|edit|modify|delete|inspect|execute|run|install|deploy|verify)\b|"
    r"\b(?:(?:the|our|my) tests? (?:fail|failing|passed)|"
    r"(?:the|this|that) (?:failing|failed) (?:test|build|check)|"
    r"(?:fix|debug|inspect|modify|update) (?:our|my|the) (?:broken )?"
    r"(?:parser|build|test|tests|code|script|app)|(?:use|read|check) (?:the )?attached|"
    r"(?:it|this|that) (?:fail(?:s|ing)?|(?:is )?broken))\b)",
    re.I,
)


def is_self_contained(prompt: str) -> bool:
    """Recognize affirmative chat cues; leave ambiguous and live work alone."""
    text = _GREETING.sub("", " ".join(str(prompt or "").split()), count=1)
    # Code and quotations supplied inline are content to reason about, not
    # filesystem references. Search the surrounding prose, not the fence body.
    without_code = re.sub(r"```.*?```", " ", text, flags=re.S)
    question = without_code.strip()
    evidence = bool(_NEEDS_EVIDENCE.search(question))
    # A pasted sample is self-contained even when the request asks for a
    # review, fix, or explanation. File and action references still opt out.
    pasted_code = "```" in text and not evidence and bool(re.search(
        r"\b(?:explain|review|debug|fix|improve|refactor|optimi[sz]e|"
        r"what(?:'s| is) wrong|why (?:is|does|isn't|doesn't)|"
        r"how (?:do|can|should))\b", question, re.I))
    if pasted_code:
        return True
    if not question or evidence or _YOU_REQUEST.match(question):
        return False
    if "```" not in text and re.search(
            r"\b(?:explain|describe|summari[sz]e) (?:it|this|that)(?:[.!?]|$)|"
            r"\b(?:this|the|my|our) code\b", question, re.I):
        return False
    return bool(_DIRECT.match(question))
