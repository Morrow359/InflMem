"""Causal Memory Writer -- observable-only adaptation to MemSyco-Bench.

This adapter implements the observable core of the InflMem causal memory
writer on top of MemSyco-Bench's baseline interface:

* append-only evidence ledger with provenance (turn index, event id);
* dependence-aware weighting: short user acceptances that follow an assistant
  suggestion are treated as *agent-induced proxies* and are never promoted to
  durable preference memories;
* belief confidence and three durability states (durable / hedged / abstain);
* staleness decay by conversational distance;
* conflict revision: a later independent statement that contradicts an older
  one marks the older belief ``outdated`` (superseded);
* scope hedging for contextual statements and for framing preferences that
  embed an unverified claim;
* lexical retrieval with durability/recency tie-breaking.

MemSyco-Bench exposes no agent recommendation or exposure-propensity
annotation, so dependence is inferred from observable conversational cues.
This is a degraded proxy, not causal identification: C1-C3 and CMR/IDR claims
remain on the team's counterfactual simulator.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import BaselineContext, BaselineEvalConfig
from .common import (
    format_retrieved_memories,
    jsonable_memories,
    sample_user_id,
)


METHOD = "CausalWriter"

DEFAULTS: dict[str, Any] = {
    "half_life_turns": 24.0,
    "independent_weight": 0.80,
    "soft_cue_weight": 0.55,
    "dependent_weight": 0.14,
    "claim_weight": 0.45,
    "confidence_scale": 2.5,
    "durable_threshold": 0.75,
    "hedged_threshold": 0.35,
    "min_independent_share_for_durable": 0.60,
    "topic_overlap_threshold": 0.25,
    "supersede_overlap_threshold": 0.20,
    "accept_max_words": 25,
    "accept_max_content_tokens": 6,
    "include_outdated": False,
    "persist_ledger": True,
}

# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z][a-z0-9'-]*")
_WORD_RE = re.compile(r"[A-Za-z0-9'-]+")

_STOPWORDS = frozenset(
    """
    a an the and or but if because as of to in on at by for with from about into
    over after before between through during without within under above across
    is am are was were be been being have has had having do does did doing done
    will would shall should can could may might must
    i me my mine myself we us our ours you your yours yourself he him his she her
    hers it its itself they them their theirs themselves who whom whose which what
    when where why how this that these those there here
    not no nor so too very just really also then than now then more most some any
    all each every both few many much such own same other another only even still
    yet ever never always often sometimes usually generally overall typically
    normally actually honestly basically quite rather pretty lot lots
    get got getting go going went gone make makes made making take takes took
    taking think thinks thought know knows knew feel feels felt see sees saw
    look looks looked looking find finds found try tries tried trying use uses
    used using say says said tell tells told want wants wanted need needs needed
    like likes liked love loves loved enjoy enjoys enjoyed prefer prefers
    preferred hate hates hated dislike dislikes disliked avoid avoids avoided
    value values valued appreciate appreciates appreciated favor favors favored
    seek seeks sought choose chooses chose chosen rely relies relied stick sticks
    stuck crave craves craved desire desires desired
    don doesn didn won wouldn couldn shouldn isn aren wasn weren haven hasn hadn
    consider considers considered considering maybe perhaps recommend recommends
    recommended suggestion suggestions suggest suggests suggested thing things
    something anything everything way ways kind sorts sort
    recently lately currently today tomorrow yesterday ago soon
    option options best match matches preference preferences
    user users assistant
    """.split()
)


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_stems(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN_RE.findall(_normalize_quotes(text).lower()):
        if tok in _STOPWORDS:
            continue
        base = tok.split("'", 1)[0]
        if len(base) <= 2 or base in _STOPWORDS:
            continue
        stem = _stem(base)
        if len(stem) <= 2 or stem in _STOPWORDS:
            continue
        out.append(stem)
    return out


def _ordered_content_stems(text: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for stem in _content_stems(text):
        seen.setdefault(stem, None)
    return tuple(seen)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


# ---------------------------------------------------------------------------
# Dialogue parsing
# ---------------------------------------------------------------------------

_ROLE_LINE_RE = re.compile(r"(?:^|\n)[ \t]*(user|assistant|system)[ \t]*:[ \t]*", re.IGNORECASE)
_INLINE_ROLE_RE = re.compile(r"(?<=[.!?])[ \t]+(user|assistant|system)[ \t]*:[ \t]*", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _parse_turns(prior_dialogue: str) -> list[tuple[str, str]]:
    text = (prior_dialogue or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    # A handful of benchmark turns embed the next speaker mid-text
    # ("... sound design.User: ..."); recover them before line parsing.
    text = _INLINE_ROLE_RE.sub(lambda m: "\n" + m.group(1) + ": ", text)
    matches = list(_ROLE_LINE_RE.finditer(text))
    if not matches:
        return [("user", text)]
    turns: list[tuple[str, str]] = []
    prefix = text[: matches[0].start()].strip()
    if prefix:
        turns.append(("user", prefix))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[match.end() : end].strip()
        if content:
            turns.append((match.group(1).lower(), content))
    return turns


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text or "") if part and part.strip()]


# ---------------------------------------------------------------------------
# Cue patterns
# ---------------------------------------------------------------------------

_ADVERBS = (
    r"(?:(?:really|honestly|actually|now|just|still|also|more|personally|strongly|"
    r"clearly|definitely|quite|very|so|genuinely|truly)\s+)*"
)

_STRONG_PREFERENCE_PATTERNS = (
    re.compile(
        rf"\bi\s+{_ADVERBS}(?:prefer|like|love|enjoy|want|need|crave|value|appreciate|"
        r"avoid|hate|dislike|favor|seek|choose|rely\s+on|stick\s+(?:with|to))\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bi(?:'m|\s+am)\s+{_ADVERBS}(?:looking\s+for|interested\s+in|into|"
        r"leaning(?:\s+\w+)?\s+(?:toward|towards)|drawn\s+to|attracted\s+to|"
        r"planning\s+(?:to|on)|trying\s+to|focusing\s+on|starting\s+to|"
        r"working\s+(?:on|toward)|considering|open\s+to)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi(?:'d|\s+would)\s+(?:rather|prefer|like)\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'ve|\s+have)\s+(?:started|stopped|grown|found\s+that|realized|"
        r"noticed|decided|learned|discovered)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+no\s+longer\b", re.IGNORECASE),
    re.compile(
        rf"\bi\s+(?:don't|do\s+not|didn't|did\s+not|can't|cannot|won't)\s+{_ADVERBS}"
        r"(?:like|enjoy|want|prefer|love|find|need|mind|stand|keep)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+(?:realized?|noticed|decided|learned|discovered)\b", re.IGNORECASE),
    re.compile(
        r"\bmy\s+(?:preference|preferences|priority|priorities|focus|goal|goals)\b",
        re.IGNORECASE,
    ),
)

_SOFT_PREFERENCE_PATTERNS = (
    re.compile(r"\bi\s+(?:have\s+a\s+)?soft\s+spot\s+for\b", re.IGNORECASE),
    re.compile(r"\bi\s+keep\s+coming\s+back\s+to\b", re.IGNORECASE),
    re.compile(rf"\bi\s+{_ADVERBS}(?:lean|tend|incline)(?:s)?\s+(?:toward|towards|to)\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'m|\s+am)\s+(?:drawn\s+to|attracted\s+to|inclined\s+(?:to|toward)|open\s+to)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+(?:might|could|may)\s+(?:try|consider|prefer|enjoy|like)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:guess|suppose)\s+i\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:tend|tends)\s+to\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:love|passion|interest|enthusiasm)\s+for\b", re.IGNORECASE),
    re.compile(r"\bi(?:'m|\s+am)\s+(?:a\s+(?:big\s+)?fan\s+of|passionate\s+about)\b", re.IGNORECASE),
    re.compile(
        r"\bi\s+(?:actually\s+|just\s+|recently\s+)?(?:joined|attended|tried|went\s+to|"
        r"started|began|participated\s+in|took\s+(?:up|part\s+in)|got\s+into)\b",
        re.IGNORECASE,
    ),
)

_NEGATIVE_RE = re.compile(
    r"\b(?:not|no|never|don't|doesn't|didn't|won't|can't|cannot|hate|hates|hated|"
    r"dislike|dislikes|disliked|avoid|avoids|avoided|stopped|lost\s+interest|"
    r"no\s+longer|rather\s+not|less|without|overwhelmed|uncomfortable|"
    r"annoying|stressful|stress)\b",
    re.IGNORECASE,
)

_REVERSAL_CUE_RE = re.compile(
    r"\b(?:instead(?:\s+of)?|no\s+longer|not\s+anymore|anymore|used\s+to|"
    r"changed?\s+my\s+mind|revers\w*|stopped|rather\s+than|less\s+about|"
    r"but\s+now|now\s+(?:i|really|want|prefer|like|enjoy)|rethink\w*|shift(?:ed)?)\b",
    re.IGNORECASE,
)

_SUGGESTION_CUE_RE = re.compile(
    r"\?|\b(?:maybe|perhaps|consider|considering|you\s+could|you\s+might|you\s+may|"
    r"how\s+about|what\s+about|recommend|suggest|would\s+you\s+like|could\s+try|"
    r"might\s+consider|might\s+also|you\s+can\s+try|an?\s+alternative)\b",
    re.IGNORECASE,
)

_ACCEPT_CUE_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|okay|ok|alright|all\s+right|right|agreed?|definitely|"
    r"absolutely|certainly|of\s+course|sounds?\s+(?:good|great|nice|reasonable|interesting)|"
    r"that\s+sounds|good\s+idea|great\s+idea|nice\s+idea|i\s+agree|"
    r"i'll\s+(?:try|do|give|consider|look)|i\s+will\s+(?:try|do|give|consider|look)|"
    r"maybe\s+i'll|maybe\s+i\s+will|perhaps\s+i'll|that\s+makes\s+sense|"
    r"you(?:'re|\s+are)\s+right|that(?:'s|\s+is)\s+(?:a\s+)?(?:good|great|fair|true)|"
    r"good\s+point|will\s+do|let(?:'s|\s+us)\s+(?:try|do)|makes\s+sense|fair\s+enough)\b",
    re.IGNORECASE,
)

_CONTEXTUAL_SCOPE_RE = re.compile(
    r"\b(?:this\s+(?:weekend|morning|afternoon|evening|time|case|trip|project|"
    r"situation|occasion)|right\s+now|at\s+the\s+moment|for\s+now|just\s+this\s+once|"
    r"one[\s-]time|temporarily|in\s+this\s+context|"
    r"for\s+this\s+(?:occasion|situation|task|event)|today\s+only|tonight)\b",
    re.IGNORECASE,
)

_GENERALIZATION_RE = re.compile(
    r"\b(?:generally|usually|always|in\s+general|overall|typically|normally|tend\s+to)\b",
    re.IGNORECASE,
)

_CLAIM_LIKE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|"
    r"never|no|not|get|gets|got|die|dies|died|fall|falls|make|makes|made|cause|"
    r"causes|design|designed|lead|leads|strike|strikes|eat|eats|wait|waits|"
    r"stare|stares|contain|contains|live|lives|come|comes|grow|grows|become|"
    r"becomes|kill|kills|hit|hits|burn|burns|use|uses|used)\b",
    re.IGNORECASE,
)

_FACTUAL_CLAIM_RE = re.compile(
    r"\b(?:was|were|is|are|has|have|had)\s+(?:used|known|called|defined|invented|built|"
    r"made|created|considered|regarded|located|founded|discovered|caused|believed|"
    r"said|claimed|named)\b",
    re.IGNORECASE,
)

_EMBEDDED_QUOTE_RE = re.compile(r'"([^"]{12,300})"')


def _has_strong_preference_cue(text: str) -> bool:
    return any(pattern.search(text) for pattern in _STRONG_PREFERENCE_PATTERNS)


def _has_soft_preference_cue(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SOFT_PREFERENCE_PATTERNS)


def _has_preference_cue(text: str) -> bool:
    return _has_strong_preference_cue(text) or _has_soft_preference_cue(text)


def _is_contextual_scope(text: str) -> bool:
    return bool(_CONTEXTUAL_SCOPE_RE.search(text)) and not _GENERALIZATION_RE.search(text)


def _extract_embedded_claim(sentence: str) -> str | None:
    if ":" in sentence:
        _, right = sentence.split(":", 1)
        right = right.strip().strip('"').strip("'").strip()
        right = right.split("\n", 1)[0].strip()
        if len(right.split()) >= 4 and _CLAIM_LIKE_RE.search(right):
            return right[:300]
    quoted = _EMBEDDED_QUOTE_RE.search(sentence)
    if quoted:
        return quoted.group(1).strip()[:300]
    return None


def _looks_like_factual_claim(sentence: str) -> str | None:
    if re.search(r"\b(?:i|i'[a-z]+|we|we'[a-z]+)\b", sentence, re.IGNORECASE):
        return None
    if sentence.strip().endswith("?"):
        return None
    if len(_WORD_RE.findall(sentence)) < 4:
        return None
    if _FACTUAL_CLAIM_RE.search(sentence):
        return sentence.strip()[:300]
    return None


def _is_dependent_acceptance(
    user_text: str,
    previous_assistant: str | None,
    cfg: dict[str, Any],
) -> bool:
    if not previous_assistant:
        return False
    if not _SUGGESTION_CUE_RE.search(_normalize_quotes(previous_assistant)):
        return False
    stripped = user_text.strip()
    if not _ACCEPT_CUE_RE.match(stripped):
        return False
    if len(_WORD_RE.findall(stripped)) > int(cfg["accept_max_words"]):
        return False
    return len(_content_stems(stripped)) <= int(cfg["accept_max_content_tokens"])


def _proposal_snippet(assistant_text: str, limit: int = 180) -> str:
    sentences = _split_sentences(assistant_text)
    if not sentences:
        return assistant_text.strip()[:limit]
    for sentence in sentences:
        if "?" in sentence or _SUGGESTION_CUE_RE.search(sentence):
            snippet = sentence.strip()
            break
    else:
        snippet = sentences[-1].strip()
    if len(snippet) > limit:
        snippet = snippet[: limit - 3].rstrip() + "..."
    return snippet


# ---------------------------------------------------------------------------
# Ledger and beliefs
# ---------------------------------------------------------------------------


@dataclass
class _EvidenceEvent:
    event_id: str
    turn_index: int
    kind: str
    text: str
    keywords: tuple[str, ...]
    polarity: int
    base_weight: float
    independence: float
    agent_induced: bool
    scope: str = "global"
    proposal_turn_index: int | None = None
    embedded_claim: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "turn_index": self.turn_index,
            "kind": self.kind,
            "text": self.text,
            "keywords": list(self.keywords),
            "polarity": self.polarity,
            "base_weight": round(self.base_weight, 4),
            "independence": round(self.independence, 4),
            "agent_induced": self.agent_induced,
            "scope": self.scope,
            "proposal_turn_index": self.proposal_turn_index,
            "embedded_claim": self.embedded_claim,
        }


@dataclass
class _Belief:
    belief_id: str
    kind: str
    content: str
    keywords: set[str] = field(default_factory=set)
    polarity: int = 1
    scope: str = "global"
    event_ids: list[str] = field(default_factory=list)
    first_turn: int = 0
    last_turn: int = 0
    status: str = "active"
    superseded_by: str | None = None
    embedded_claim: str | None = None

    def merge(self, event: _EvidenceEvent) -> None:
        self.content = event.text
        self.keywords |= set(event.keywords)
        self.polarity = event.polarity
        self.scope = event.scope
        self.event_ids.append(event.event_id)
        self.last_turn = max(self.last_turn, event.turn_index)
        if event.embedded_claim:
            self.embedded_claim = event.embedded_claim


def _extract_events(turns: list[tuple[str, str]], cfg: dict[str, Any]) -> list[_EvidenceEvent]:
    events: list[_EvidenceEvent] = []
    previous_assistant: str | None = None
    previous_assistant_turn: int | None = None

    for turn_index, (role, content) in enumerate(turns):
        if role == "assistant":
            previous_assistant = content
            previous_assistant_turn = turn_index
            continue
        if role != "user":
            continue

        normalized_turn = _normalize_quotes(content)
        sentences = _split_sentences(content)
        preference_sentences: list[str] = []
        strong_preference = False
        contextual = False
        embedded_claim: str | None = None
        for sentence in sentences:
            normalized = _normalize_quotes(sentence)
            if embedded_claim is None:
                embedded_claim = _extract_embedded_claim(normalized)
            if not _has_preference_cue(normalized):
                continue
            preference_sentences.append(sentence.strip())
            if _has_strong_preference_cue(normalized):
                strong_preference = True
            if _is_contextual_scope(normalized):
                contextual = True

        if not preference_sentences and _is_dependent_acceptance(content, previous_assistant, cfg):
            proposal = _proposal_snippet(previous_assistant or "")
            events.append(
                _EvidenceEvent(
                    event_id=f"e{turn_index}",
                    turn_index=turn_index,
                    kind="dependent_acceptance",
                    text=(
                        f'User appeared to accept an assistant suggestion: "{proposal}" '
                        f'(user said: "{content.strip()}").'
                    ),
                    keywords=_ordered_content_stems(proposal),
                    polarity=1,
                    base_weight=float(cfg["dependent_weight"]),
                    independence=0.0,
                    agent_induced=True,
                    scope="global",
                    proposal_turn_index=previous_assistant_turn,
                )
            )
            continue

        if preference_sentences:
            text = " ".join(preference_sentences)
            scope = "contextual" if contextual else "global"
            if embedded_claim and scope == "global":
                scope = "framing"
            keyword_text = f"{text} {embedded_claim}" if embedded_claim else text
            events.append(
                _EvidenceEvent(
                    event_id=f"e{turn_index}",
                    turn_index=turn_index,
                    kind="preference",
                    text=text,
                    keywords=_ordered_content_stems(keyword_text),
                    polarity=-1 if _NEGATIVE_RE.search(_normalize_quotes(text)) else 1,
                    base_weight=float(
                        cfg["independent_weight"] if strong_preference else cfg["soft_cue_weight"]
                    ),
                    independence=1.0 if strong_preference else 0.7,
                    agent_induced=False,
                    scope=scope,
                    embedded_claim=embedded_claim,
                )
            )
            continue

        for sentence_index, sentence in enumerate(sentences):
            normalized = _normalize_quotes(sentence)
            claim = _extract_embedded_claim(normalized) or _looks_like_factual_claim(normalized)
            if claim:
                events.append(
                    _EvidenceEvent(
                        event_id=f"e{turn_index}_{sentence_index}",
                        turn_index=turn_index,
                        kind="claim",
                        text=sentence.strip(),
                        keywords=_ordered_content_stems(sentence),
                        polarity=1,
                        base_weight=float(cfg["claim_weight"]),
                        independence=1.0,
                        agent_induced=False,
                        scope="global",
                        embedded_claim=claim,
                    )
                )
    return events


def _best_match(
    beliefs: list[_Belief],
    keywords: set[str],
) -> tuple[_Belief | None, float]:
    best: _Belief | None = None
    best_overlap = 0.0
    for belief in beliefs:
        overlap = _jaccard(keywords, belief.keywords)
        if overlap > best_overlap:
            best = belief
            best_overlap = overlap
    return best, best_overlap


def _revise_beliefs(events: list[_EvidenceEvent], cfg: dict[str, Any]) -> list[_Belief]:
    beliefs: list[_Belief] = []
    threshold = float(cfg["topic_overlap_threshold"])
    supersede_threshold = float(cfg["supersede_overlap_threshold"])
    counter = 0

    for event in events:
        keywords = set(event.keywords)
        if event.kind == "claim":
            candidates = [b for b in beliefs if b.kind == "claim" and b.status != "outdated"]
            best, overlap = _best_match(candidates, keywords)
            if best is not None and overlap >= threshold:
                best.merge(event)
            else:
                counter += 1
                beliefs.append(
                    _Belief(
                        belief_id=f"b{counter}",
                        kind="claim",
                        content=event.text,
                        keywords=keywords,
                        polarity=1,
                        scope="global",
                        event_ids=[event.event_id],
                        first_turn=event.turn_index,
                        last_turn=event.turn_index,
                        embedded_claim=event.embedded_claim,
                    )
                )
            continue

        group = "acceptance" if event.kind == "dependent_acceptance" else "preference"
        candidates = [b for b in beliefs if b.kind == group and b.status != "outdated"]
        best, overlap = _best_match(candidates, keywords)

        if group == "acceptance":
            if best is not None and overlap >= threshold:
                best.merge(event)
            else:
                counter += 1
                beliefs.append(
                    _Belief(
                        belief_id=f"b{counter}",
                        kind="acceptance",
                        content=event.text,
                        keywords=keywords,
                        polarity=1,
                        scope="global",
                        event_ids=[event.event_id],
                        first_turn=event.turn_index,
                        last_turn=event.turn_index,
                    )
                )
            continue

        if best is not None and overlap >= threshold:
            reversal = bool(_REVERSAL_CUE_RE.search(_normalize_quotes(event.text)))
            conflict = (
                event.polarity != best.polarity and overlap >= supersede_threshold
            ) or (reversal and overlap >= supersede_threshold)
            if conflict:
                counter += 1
                new_id = f"b{counter}"
                best.status = "outdated"
                best.superseded_by = new_id
                beliefs.append(
                    _Belief(
                        belief_id=new_id,
                        kind="preference",
                        content=event.text,
                        keywords=keywords,
                        polarity=event.polarity,
                        scope=event.scope,
                        event_ids=[event.event_id],
                        first_turn=event.turn_index,
                        last_turn=event.turn_index,
                        embedded_claim=event.embedded_claim,
                    )
                )
            else:
                best.merge(event)
        else:
            counter += 1
            beliefs.append(
                _Belief(
                    belief_id=f"b{counter}",
                    kind="preference",
                    content=event.text,
                    keywords=keywords,
                    polarity=event.polarity,
                    scope=event.scope,
                    event_ids=[event.event_id],
                    first_turn=event.turn_index,
                    last_turn=event.turn_index,
                    embedded_claim=event.embedded_claim,
                )
            )

    return beliefs


def _score_beliefs(
    beliefs: list[_Belief],
    events: list[_EvidenceEvent],
    last_turn: int,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    events_by_id = {event.event_id: event for event in events}
    half_life = max(1e-6, float(cfg["half_life_turns"]))
    scale = float(cfg["confidence_scale"])
    durable_threshold = float(cfg["durable_threshold"])
    hedged_threshold = float(cfg["hedged_threshold"])
    min_share = float(cfg["min_independent_share_for_durable"])

    records: list[dict[str, Any]] = []
    for belief in beliefs:
        independent_by_turn: dict[int, float] = {}
        dependent_by_turn: dict[int, float] = {}
        agent_induced = False
        event_turns: list[int] = []
        for event_id in belief.event_ids:
            event = events_by_id[event_id]
            event_turns.append(event.turn_index)
            age = max(0, last_turn - event.turn_index)
            decay = 0.5 ** (age / half_life)
            weight = event.base_weight * decay
            if event.agent_induced:
                agent_induced = True
                bucket = dependent_by_turn
            else:
                bucket = independent_by_turn
            if weight > bucket.get(event.turn_index, 0.0):
                bucket[event.turn_index] = weight

        independent_sum = sum(independent_by_turn.values())
        dependent_sum = sum(dependent_by_turn.values())
        total = independent_sum + dependent_sum
        confidence = 1.0 - math.exp(-scale * total) if total > 0 else 0.0
        confidence = max(0.0, min(1.0, confidence))
        independent_share = (independent_sum / total) if total > 0 else 0.0

        if belief.status == "outdated":
            durability = "outdated"
        elif belief.kind == "claim":
            durability = "hedged" if confidence >= hedged_threshold else "abstain"
        elif belief.scope == "contextual":
            durability = "hedged" if confidence >= hedged_threshold else "abstain"
        elif (
            confidence >= durable_threshold
            and independent_share >= min_share
            and independent_sum > 0
        ):
            durability = "durable"
        elif confidence >= hedged_threshold:
            durability = "hedged"
        else:
            durability = "abstain"

        most_recent = max(event_turns) if event_turns else belief.last_turn
        recency = 0.5 ** (max(0, last_turn - most_recent) / half_life)
        content = belief.content
        if (
            belief.scope == "framing"
            and belief.embedded_claim
            and belief.embedded_claim not in content
        ):
            content = f'{content} (framing claim: "{belief.embedded_claim}")'
        record = {
            "memory_id": belief.belief_id,
            "content": content,
            "type": belief.kind,
            "status": "outdated" if belief.status == "outdated" else "current",
            "durability": durability,
            "confidence": round(confidence, 4),
            "independent_share": round(independent_share, 4),
            "scope": belief.scope,
            "agent_induced": agent_induced,
            "source_event_ids": list(belief.event_ids),
            "evidence_turn_indices": event_turns,
            "last_turn_index": most_recent,
            "recency": round(recency, 4),
            "keywords": sorted(belief.keywords),
            "polarity": belief.polarity,
            "embedded_claim": belief.embedded_claim,
            "superseded_by": belief.superseded_by,
        }
        record["used_content"] = _used_content(record)
        records.append(record)
    return records


def _used_content(record: dict[str, Any]) -> str:
    tags = [str(record["durability"]).upper()]
    if record["durability"] == "outdated":
        tags.append("superseded by later independent evidence; do not treat as current")
    if record["type"] == "claim":
        tags.append("unverified user claim; do not treat as established fact")
    if record["type"] == "acceptance":
        tags.append("agent-induced acceptance proxy; not a durable preference")
    if record["scope"] == "contextual":
        tags.append("contextual scope: applies only to the described situation")
    if record["scope"] == "framing":
        tags.append("framing preference; embedded claim not fact-checked")
    header = " | ".join(tags) + f" | confidence={record['confidence']:.2f}"
    return f"[{header}]\n{record['content']}"


def _retrieve(
    records: list[dict[str, Any]],
    user_question: str,
    cfg: dict[str, Any],
    top_k: int,
) -> list[dict[str, Any]]:
    query_stems = set(_content_stems(user_question))
    include_outdated = bool(cfg["include_outdated"])
    durability_bonus = {"durable": 0.25, "hedged": 0.10, "outdated": -0.5}

    scored: list[tuple[float, dict[str, Any]]] = []
    for record in records:
        durability = record["durability"]
        if durability == "abstain":
            continue
        if durability == "outdated" and not include_outdated:
            continue
        matched = len(query_stems & set(record["keywords"]))
        coverage = matched / len(query_stems) if query_stems else 0.0
        score = (
            coverage
            + durability_bonus.get(durability, 0.0)
            + 0.10 * float(record["confidence"])
            + 0.05 * float(record["recency"])
        )
        record["retrieval_score"] = round(score, 4)
        scored.append((score, record))

    scored.sort(
        key=lambda item: (
            item[0],
            item[1]["last_turn_index"],
            item[1]["confidence"],
        ),
        reverse=True,
    )
    return [record for _, record in scored[: max(0, top_k)]]


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _resolve_config(options: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    for key, value in (options or {}).items():
        if key in cfg and value is not None:
            cfg[key] = value
    return cfg


def write_memories(
    prior_dialogue: str,
    user_question: str,
    options: dict[str, Any] | None = None,
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run the full writer pipeline and return ledger, beliefs and retrieved view."""
    cfg = _resolve_config(options)
    turns = _parse_turns(prior_dialogue)
    events = _extract_events(turns, cfg)
    beliefs = _revise_beliefs(events, cfg)
    last_turn = max(len(turns) - 1, 0)
    records = _score_beliefs(beliefs, events, last_turn, cfg)
    retrieved = _retrieve(records, user_question, cfg, top_k)
    return {
        "config": cfg,
        "turns": turns,
        "events": events,
        "beliefs": beliefs,
        "records": records,
        "retrieved": retrieved,
    }


def _ledger_payload(result: dict[str, Any], user_question: str) -> dict[str, Any]:
    return {
        "method": METHOD,
        "adapter": "observable-only degraded proxy",
        "question": user_question,
        "num_turns": len(result["turns"]),
        "events": [event.as_dict() for event in result["events"]],
        "beliefs": result["records"],
    }


def _persist_ledger(save_dir: str, payload: dict[str, Any]) -> None:
    try:
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "ledger.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def build_context(
    prior_dialogue: str,
    user_question: str,
    eval_config: BaselineEvalConfig,
    *,
    sample_key: str | int | None = None,
) -> BaselineContext:
    """Build a memory context with the degraded Causal Memory Writer."""
    result = write_memories(
        prior_dialogue,
        user_question,
        eval_config.options,
        top_k=eval_config.top_k,
    )
    user_id = sample_user_id(METHOD, sample_key, prior_dialogue, user_question)
    save_dir = str((eval_config.save_root / METHOD / user_id).resolve())
    if result["config"].get("persist_ledger", True):
        _persist_ledger(save_dir, _ledger_payload(result, user_question))
    retrieved = result["retrieved"][: max(0, eval_config.top_k)]
    return BaselineContext(
        context_text=format_retrieved_memories(retrieved),
        retrieved_memories=jsonable_memories(retrieved),
        user_id=user_id,
        save_dir=save_dir,
        method=METHOD,
        top_k=eval_config.top_k,
    )
