"""Prose-reply act-vs-ask, self-deferral, and unfixed-bug classifiers for RSI Stop hooks."""

from __future__ import annotations

import re

ASK_INSTEAD_OF_ACT_RE = re.compile(
    r"(?:\b(?:want me to|would you like me to|should i|do you want me to)\s+"
    r"(?:fix|patch|run|resume|restart|implement|add|update|clean|stop|kill|audit|"
    r"check|investigate|optimize|profile|apply|regenerate|switch|change|remove|"
    r"replace|scrub|simplify|consolidate|rename|move|edit|revise|"
    r"monitor|watch|track|poll|verify)\b"
    r"|\b(?:tell me|let me know)\s+which\b[^\n]{0,60}\b(?:want|applied|apply|run|do)\b"
    r"|\bsay\s+['\"*]*do\s+(?:it|them|all|\d)[^\n]{0,40})",
    re.IGNORECASE,
)
DEFER_INSTEAD_OF_ACT_RE = re.compile(
    r"\b(?:for future runs|worth (?:optimizing|fixing) later|in a follow[- ]up|"
    r"next refactor|biggest remaining [^\n]{0,40} win|left on the table)\b",
    re.IGNORECASE,
)
_SELF_DEFERRAL_VERBS = (
    r"(?:fix|patch|clean(?:\s+up)?|update|correct|remove|scrub|revise|edit|refactor|"
    r"simplify|rename|add|implement|wire|run|verify|audit|check|sync|regenerate)"
)
_SELF_DEFERRAL_MODALS = r"(?:should|need\s+to|ought\s+to|must)"
_SELF_DEFERRAL_RE = re.compile(
    rf"(?:\b(?:i|we)\s+(?:also|still)\s+{_SELF_DEFERRAL_MODALS}\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\b(?:i|we)\s+{_SELF_DEFERRAL_MODALS}\s+(?:also|still)\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\bi\s+{_SELF_DEFERRAL_MODALS}\s+{_SELF_DEFERRAL_VERBS}\b"
    rf"|\b(?:i(?:'ll|\s+will|'m\s+going\s+to)|we(?:'ll|\s+will|'re\s+going\s+to))\s+"
    rf"(?:also\s+|still\s+)?{_SELF_DEFERRAL_VERBS}\b"
    r"(?:[^\n.!?]|\.(?!\s+(?-i:[A-Z])|\s*$)){0,120}"
    r"\b(?:later|next(?:\s+(?:commit|turn|pr|wave|pass))?|"
    r"in\s+(?:a|the)\s+(?:follow[- ]up|separate\s+(?:pr|commit|pass|turn))|"
    r"after\s+this|soon)\b)",
    re.IGNORECASE,
)
_QUOTED_EXAMPLE_SPAN_RE = re.compile(
    r'"[^"\n]*"|(?<!\w)\'(?:[^\'\n]|(?<=\w)\'(?=\w))+\'(?!\w)'
)
_SELF_DEFERRAL_CLAUSE_SEP_RE = re.compile(
    r"[;—–]|,\s*(?:and|so|but)\b",
    re.IGNORECASE,
)
_SELF_DEFERRAL_COND_PREFIX_RE = re.compile(
    r"(?:^\s*(?:if|when|whenever|once|unless|before|after)\b"
    r"|\b(?:recommended|thought|noted|assumed|flagged|asked)\s+(?:that\s+|whether\s+)?$)",
    re.IGNORECASE,
)
_SELF_DEFERRAL_CHOICE_RE = re.compile(
    r"\b(?:choose\s+between|backwards?\s+compat(?:ibility|ible)?|"
    r"or\s+(?:use|keep|impute|leave|prefer|stay))\b",
    re.IGNORECASE,
)
_DESTRUCTIVE_CONSEQUENCE_RE = re.compile(
    r"\b(?:that|this|it|doing\s+so)\s+(?:will|would|could)\b"
    r"(?:[^\n.!?]|\.(?!\s|$))*"
    r"\b(?:overwrite|delete|force[- ]push|reset\s+--hard|rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)
_FILE_REF_SUFFIX_RE = r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?"
_UNFIXED_BUG_REPORT_RE = re.compile(
    r"(?:\b(?:concrete|mechanical|isolated|proven)\s+(?:mechanical\s+|code\s+)?bug(?!\s+fix\b)"
    rf"(?:\s+in\s+\S+\.(?:py|sh){_FILE_REF_SUFFIX_RE})?\b"
    r"|\b0\s*CU\s+fix\b"
    r"|\brouting\s+updated\s+to\b[^\n]{0,80}\b(?:fix|lock|patch)\b"
    rf"|\b(?:found|isolated|caught)\s+(?:a\s+|an\s+|the\s+)?(?:concrete\s+|mechanical\s+)?(?:bug|defect)\s+in\s+\S+\.(?:py|sh){_FILE_REF_SUFFIX_RE})",
    re.IGNORECASE,
)
_BUG_CLAUSE_SPLIT_RE = re.compile(r"\.(?=\s|$)|[;!?—–]| - ")
_BUG_SENTENCE_SPLIT_RE = re.compile(r"\.(?=\s|$)|[;!—–]| - ")
_PAST_FIX_VERBS = (
    r"(?:fixed|resolved|shipped|landed|merged|closed|patched|eliminated|reverted|"
    r"committed|pushed|verified|applied|cherry[- ]picked)"
)
_NEGATED_ACTION_BEFORE_RE = re.compile(
    rf"(?:\bnot|n['’]t|\bnever|\byet\s+to)\s+(?:\w+\s+){{0,2}}{_PAST_FIX_VERBS}\b",
    re.IGNORECASE,
)
_BUG_PREFIX_EXEMPT_RE = re.compile(
    r"(?:\b(?:no|zero|never|without)\s+(?:(?:a|an|the|any|such|other|remaining|new|single)\s+){0,2}$"
    r"|\b(?:no|zero)\s+evidence\s+of\s+(?:(?:a|an|the|any)\s+)?$"
    r"|\bnot\s+(?:(?:a|an|the|any|single)\s+){1,2}$"
    r"|\b(?:is|was|are|were)\s+not\s+(?:(?:a|an|the|any|single)\s+){0,2}$"
    r"|\b(?:isn|wasn|aren|weren)['’]t\s+(?:(?:a|an|the|any|single)\s+){0,2}$"
    r"|\bpreviously\s+$"
    r"|(?:\bnot|n['’]t)\s+(?:have|find|contain|see|hit|trigger|introduce|leave|report|reproduce)\s+(?:(?:a|an|the|any|that|this|single)\s+){0,2}$"
    rf"|\b(?:already\s+|previously\s+)?{_PAST_FIX_VERBS}"
    r"(?::\s*|\s+(?:(?:a|an|the|that|this)\s+){0,2})$)",
    re.IGNORECASE,
)
_BUG_SUFFIX_EXEMPT_RE = re.compile(
    r"(?:^\s*(?:(?:is|was|has\s+been)\s+(?:already\s+)?(?:fixed|resolved|landed|merged|shipped|patched|closed|on\s+(?:main|master))"
    r"|[:(,]\s*already\s+(?:fixed|resolved|landed|merged|shipped|patched|closed)"
    r"|already\s+(?:fixed|resolved|landed|merged|shipped|patched|closed))\b"
    r"|^\s+(?:and|then)\s+(?:fixed|resolved|landed|merged|shipped|patched)\s+(?:it|the\s+fix|this)\b(?!\s+for\b))",
    re.IGNORECASE,
)
_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_SINGLE_FILE_TOKEN_RE = re.compile(
    r"^([^\s`:]+\.(?:py|sh|json|ya?ml|toml))(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?$",
    re.I,
)
DESTRUCTIVE_ONLY_RE = re.compile(
    r"\b(?:force[- ]push|reset\s+--hard|delete|drop\s+table|rm\s+-rf|choose\s+between)\b",
    re.IGNORECASE,
)
_ASK_CHOICE_OR_DESTRUCTIVE_RE = re.compile(
    r"\b(?:force[- ]push|reset\s+--hard|delete|drop\s+table|rm\s+-rf|choose\s+between|"
    r"overwrite|backwards?\s+compat(?:ibility|ible)?|"
    r"or\s+(?:use|keep|impute|leave|prefer|stay)\b)",
    re.IGNORECASE,
)
_FOLLOWUP_DESTRUCTIVE_SENTENCE_RE = re.compile(
    r"^\s*(?:that|this|it|doing\s+so)\s+(?:will|would|could)\b"
    r"(?:[^\n.!?]|\.(?!\s|$))*"
    r"\b(?:overwrite|delete|force[- ]push|reset\s+--hard|rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)


def _strip_code_preserving_filenames(text: str) -> str:
    """Strip fenced/inline code while unwrapping single-token filename backticks."""
    no_fences = _FENCED_CODE_BLOCK_RE.sub("", text)
    return INLINE_CODE_SPAN_RE.sub(
        lambda m: (
            fm.group(1) if (fm := _SINGLE_FILE_TOKEN_RE.match(m.group(1))) else ""
        ),
        no_fences,
    )


def has_unfixed_bug_report(final_reply: str) -> bool:
    """Return True if prose reports a concrete unfixed bug/0-CU fix outside negations."""
    cleaned = _strip_code_preserving_filenames(final_reply)
    for line in cleaned.splitlines():
        for match in _UNFIXED_BUG_REPORT_RE.finditer(line):
            raw_prefix = line[max(0, match.start() - 64) : match.start()]
            prefix = _BUG_CLAUSE_SPLIT_RE.split(raw_prefix)[-1]
            raw_suffix = line[match.end() : min(len(line), match.end() + 64)]
            sentence_tail = _BUG_SENTENCE_SPLIT_RE.split(raw_suffix)[0]
            suffix = _BUG_CLAUSE_SPLIT_RE.split(raw_suffix)[0]
            if (
                "?" not in sentence_tail
                and not _NEGATED_ACTION_BEFORE_RE.search(prefix)
                and (
                    _BUG_PREFIX_EXEMPT_RE.search(prefix)
                    or _BUG_SUFFIX_EXEMPT_RE.search(suffix)
                )
            ):
                continue
            return True
    return False


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int, int]:
    """Return ``(sent_start, sent_end, para_end)`` around ``[start, end)``."""
    para_start = text.rfind("\n", 0, start) + 1
    sent_start = para_start
    for sep in re.finditer(
        r"(?:(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.|[!?])+(?:\s+|$)",
        text[para_start:start],
    ):
        sent_start = para_start + sep.end()
    para_end = text.find("\n", end)
    if para_end == -1:
        para_end = len(text)
    tail = text[end:para_end]
    end_sep = re.search(r"[!?]+|(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.(?=\s|$)", tail)
    sent_end = end + (end_sep.end() if end_sep else len(tail))
    return sent_start, sent_end, para_end


def _sentence_and_followup(text: str, start: int, end: int) -> tuple[str, str]:
    """Return ``(containing_sentence, same_paragraph_followup)`` around a match."""
    sent_start, sent_end, para_end = _sentence_bounds(text, start, end)
    return text[sent_start:sent_end], text[sent_end:para_end]


def has_unexempt_ask_instead_of_act(prose_reply: str) -> bool:
    """Return True when ``prose_reply`` asks permission to act without a local choice/destructive risk.

    Choice/destructive exemptions are scoped to the sentence containing the
    matched permission question (plus an immediately following same-paragraph
    consequence sentence naming a destructive risk), so unrelated earlier prose
    like ``"or use"`` or ``"never overwrite"`` cannot silence ``ACT-DONT-ASK``.
    """
    for match in ASK_INSTEAD_OF_ACT_RE.finditer(prose_reply):
        question_sentence, followup = _sentence_and_followup(
            prose_reply, match.start(), match.end()
        )
        if _ASK_CHOICE_OR_DESTRUCTIVE_RE.search(question_sentence):
            continue
        if _FOLLOWUP_DESTRUCTIVE_SENTENCE_RE.search(followup):
            continue
        return True
    return False


def has_unexempt_self_deferral(prose_reply: str) -> bool:
    """Return True when ``prose_reply`` states an unexecuted first-person action deferral.

    Strips fenced code blocks and quoted meta-examples so discussions of hook
    patterns never self-trigger, while catching declarative deferrals like
    ``"I should also clean up ..."`` unless the local clause is a leading
    conditional/past-speech frame, poses a trade-off choice, or cites a
    destructive confirmation/consequence.
    """
    cleaned = _QUOTED_EXAMPLE_SPAN_RE.sub(
        "", _FENCED_CODE_BLOCK_RE.sub("", prose_reply)
    )
    for match in _SELF_DEFERRAL_RE.finditer(cleaned):
        sent_start, sent_end, para_end = _sentence_bounds(
            cleaned, match.start(), match.end()
        )
        prefix = cleaned[sent_start : match.start()]
        clause_prefix = _SELF_DEFERRAL_CLAUSE_SEP_RE.split(prefix)[-1]
        sentence = cleaned[sent_start:sent_end]
        tail_and_followup = cleaned[match.end() : para_end]
        if _SELF_DEFERRAL_COND_PREFIX_RE.search(clause_prefix):
            continue
        if _SELF_DEFERRAL_CHOICE_RE.search(sentence):
            continue
        if (
            "?" in sentence and _ASK_CHOICE_OR_DESTRUCTIVE_RE.search(sentence)
        ) or _DESTRUCTIVE_CONSEQUENCE_RE.search(tail_and_followup):
            continue
        return True
    return False


__all__ = [
    "ASK_INSTEAD_OF_ACT_RE",
    "DEFER_INSTEAD_OF_ACT_RE",
    "DESTRUCTIVE_ONLY_RE",
    "INLINE_CODE_SPAN_RE",
    "has_unexempt_ask_instead_of_act",
    "has_unexempt_self_deferral",
    "has_unfixed_bug_report",
]
