"""Parse HumanML3D text records into structured motion events.

Event and span positions are zero-based token indices over the normalized lemma
sequence, not character offsets or motion frames. Global ``local_start`` and
``local_end`` endpoints are inclusive; trigger-local endpoints are inclusive offsets
within ``local_text``. Verb detection is grounded in the shared ``verb2parts`` map.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import nltk
    from nltk.stem import WordNetLemmatizer
except Exception:
    nltk = None
    WordNetLemmatizer = None

from common.part_assign import verb2parts


PART4_NAMES = ["spine", "lhand", "rhand", "lower"]


STOPWORDS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "he",
    "she",
    "they",
    "their",
    "his",
    "her",
    "its",
    "person",
    "man",
    "woman",
    "human",
    "someone",
    "somebody",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "does",
    "do",
    "did",
    "starts",
    "start",
    "begin",
    "begins",
    "began",
    "now",
    "finally",
}

PEOPLE_WORDS = {
    "person",
    "man",
    "woman",
    "human",
    "someone",
    "somebody",
    "figure",
}

AUX_WORDS = {
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
}

COUNT_WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "few",
    "several",
    "many",
    "multiple",
    "single",
    "twice",
    "thrice",
    "once",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
}

RELATION_PRECEDENCE = [
    ("while", "parallel"),
    ("simultaneously", "parallel"),
    ("before", "before"),
    ("after", "after"),
    ("then", "then"),
    ("and", "seq"),
]

BOUNDARY_TOKENS = {r for r, _ in RELATION_PRECEDENCE} | {
    ",",
    ";",
}

EXPLICIT_RELATION_TOKENS = {token for token, _ in RELATION_PRECEDENCE}
RIGHT_CUT_RELATION_TOKENS = {"then", "while", "before", "after"}

SIDE_WORDS = {"left", "right", "both"}
MANNER_WORDS = {
    "slight",
    "slightly",
    "slow",
    "slowly",
    "quick",
    "quickly",
    "regular",
    "regularly",
    "straight",
    "sideways",
    "sideway",
    "forward",
    "forwards",
    "backward",
    "backwards",
    "back",
    "upward",
    "downward",
    "high",
    "low",
    "drunk",
    "flying",
    "fly",
    "fullbody",
    "full-body",
}

BODY_PART_CANONICAL = {
    "head": "head",
    "neck": "neck",
    "chest": "chest",
    "shoulder": "shoulder",
    "shoulders": "shoulder",
    "arm": "arm",
    "arms": "arm",
    "hand": "hand",
    "hands": "hand",
    "elbow": "elbow",
    "elbows": "elbow",
    "hip": "hip",
    "hips": "hip",
    "waist": "waist",
    "body": "body",
    "leg": "leg",
    "legs": "leg",
    "knee": "knee",
    "knees": "knee",
    "foot": "foot",
    "feet": "foot",
    "ankle": "ankle",
    "ankles": "ankle",
}

RELATION_PATTERNS = [
    (("in", "front", "of"), "in_front_of"),
    (("on",), "on"),
    (("onto",), "on"),
    (("above",), "above"),
    (("over",), "above"),
    (("under",), "under"),
    (("below",), "under"),
    (("behind",), "behind"),
    (("toward",), "toward"),
    (("towards",), "toward"),
    (("to",), "to"),
    (("into",), "into"),
]

ACTION_PHRASE_ALIASES = {
    ("flying", "kick"): ("kick", {"style": "flying"}),
    ("fly", "kick"): ("kick", {"style": "flying"}),
    ("jump", "hop"): ("jump", {"style": "hop"}),
    ("fullbody", "jump"): ("jump", {"style": "fullbody"}),
    ("full-body", "jump"): ("jump", {"style": "fullbody"}),
}

AMBIGUOUS_NOUNLIKE_TRIGGERS = {
    "hand",
    "leg",
    "head",
    "motion",
    "knee",
    "pace",
    "circle",
    "curve",
    "clockwise",
    "counterclockwise",
    "walk",
    "pose",
    "balance",
    "speed",
    "steady",
    "wind",
}

ALWAYS_SKIP_NOUNLIKE_TRIGGERS = {
    "clockwise",
    "counter",
    "counterclockwise",
    "elbow",
    "hand",
    "head",
    "knee",
    "lead",
    "leg",
    "level",
    "motion",
    "palm",
    "shape",
    "speed",
    "steady",
    "stuff",
    "toe",
    "wind",
}

_IRREGULAR_VERB_FORMS = {
    "bent": "bend",
    "came": "come",
    "coming": "come",
    "held": "hold",
    "holding": "hold",
    "ran": "run",
    "running": "run",
    "sat": "sit",
    "sitting": "sit",
    "stood": "stand",
    "standing": "stand",
    "swung": "swing",
    "swinging": "swing",
    "shook": "shake",
    "shaken": "shake",
    "throwing": "throw",
    "threw": "throw",
    "taken": "take",
    "took": "take",
    "walking": "walk",
    "walked": "walk",
    "raises": "raise",
    "raised": "raise",
    "raising": "raise",
    "bends": "bend",
    "bending": "bend",
}


def _normalize_surface_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9\-']", "", tok.lower()).strip()


def _is_verb_pos(pos: Optional[str]) -> bool:
    up = str(pos or "").strip().upper()
    return up == "VERB" or up.startswith("VB")


def _penn_to_wordnet_pos(pos: Optional[str]) -> str:
    up = str(pos or "").strip().upper()
    if up.startswith("VB"):
        return "v"
    if up.startswith("NN"):
        return "n"
    if up.startswith("JJ"):
        return "a"
    if up.startswith("RB"):
        return "r"
    return "n"


def _heuristic_verb_lemma(tok: str) -> str:
    tok = _normalize_surface_token(tok)
    if not tok:
        return tok
    if tok in verb2parts:
        return tok
    if tok in _IRREGULAR_VERB_FORMS:
        cand = _IRREGULAR_VERB_FORMS[tok]
        if cand in verb2parts:
            return cand
    candidates = []
    if tok.endswith("ies") and len(tok) > 3:
        candidates.append(tok[:-3] + "y")
    if tok.endswith("es") and len(tok) > 2:
        candidates.append(tok[:-2])
        candidates.append(tok[:-1])
    if tok.endswith("s") and len(tok) > 1:
        candidates.append(tok[:-1])
    if tok.endswith("ing") and len(tok) > 4:
        stem = tok[:-3]
        candidates.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    if tok.endswith("ed") and len(tok) > 3:
        stem = tok[:-2]
        candidates.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    seen = set()
    for cand in candidates:
        cand = _normalize_surface_token(cand)
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if cand in verb2parts:
            return cand
    return tok


def _free_text_nlp_preprocess(caption: str) -> Tuple[List[str], List[str], List[str]]:
    """Create aligned lemma, POS, and surface tokens for caption-only input.

    NLTK tagging and WordNet lemmatization are used when installed with their data;
    missing resources silently fall back to the local motion-verb heuristics. Side
    words are never verb-lemmatized because WordNet can map ``left`` to ``leave``.
    """

    surface_tokens = [tok for tok in re.findall(r"[A-Za-z0-9\-']+", str(caption)) if tok]
    if not surface_tokens:
        return [], [], []

    tagged_tokens: List[str] = []
    pos_tags: List[str] = []
    lemma_tokens: List[str] = []

    pos_pairs = None
    if nltk is not None:
        try:
            pos_pairs = nltk.pos_tag(surface_tokens)
        except Exception:
            pos_pairs = None

    lemmatizer = None
    if WordNetLemmatizer is not None:
        try:
            lemmatizer = WordNetLemmatizer()
            _ = lemmatizer.lemmatize("walking", "v")
        except Exception:
            lemmatizer = None

    for raw_tok in surface_tokens:
        norm_tok = _normalize_surface_token(raw_tok)
        pos = ""
        lemma = norm_tok
        if pos_pairs is not None:
            pos = str(pos_pairs[len(pos_tags)][1])
        # SIDE_WORDS ("left", "right", "both") are spatial modifiers in motion descriptions.
        # "left" lemmatizes to "leave" under WordNet (a valid motion verb), which causes
        # "wave left and right arm" to be misidentified as three serial events.
        # Guard: never lemmatize or heuristic-map side words into verb triggers.
        if norm_tok not in SIDE_WORDS:
            if lemmatizer is not None and norm_tok:
                try:
                    lemma = _normalize_surface_token(lemmatizer.lemmatize(norm_tok, _penn_to_wordnet_pos(pos)))
                except Exception:
                    lemma = norm_tok
            if not lemma or lemma not in verb2parts:
                lemma = _heuristic_verb_lemma(norm_tok)
            if not lemma:
                lemma = norm_tok
        if not pos and lemma in verb2parts and lemma != norm_tok:
            pos = "VB_HEUR"
        tagged_tokens.append(raw_tok)
        pos_tags.append(pos)
        lemma_tokens.append(lemma)
    return lemma_tokens, pos_tags, tagged_tokens


def _canonical_parts_from_verb(verb: str) -> List[str]:
    """Collapse a verb's five-part mapping into current mask4 hint names.

    Hands expand to both ``lhand`` and ``rhand``. Current behavior maps any of the
    source legs, orientation, or trajectory bits to ``lower``, yielding labels from
    ``mask4=[spine,lhand,rhand,lower]``.
    """

    mask5 = verb2parts.get(verb)
    if mask5 is None:
        return []
    out: List[str] = []
    if len(mask5) >= 1 and bool(mask5[0]):
        out.append("spine")
    if len(mask5) >= 2 and bool(mask5[1]):
        out.extend(["lhand", "rhand"])
    if len(mask5) >= 5 and bool(mask5[2] or mask5[3] or mask5[4]):
        out.append("lower")
    return out


@dataclass
class ParsedTextLine:
    """Parsed HumanML3D text record and token-level provenance.

    ``lemma_tokens``, ``pos_tags``, and ``tagged_tokens`` are position-aligned.
    ``f_tag`` and ``to_tag`` are optional HumanML3D subclip times in seconds; this
    parser stores them but does not crop or convert them to frames.
    """

    raw_line: str
    caption: str
    lemma_tokens: List[str]
    pos_tags: List[str]
    tagged_tokens: List[str]
    f_tag: Optional[float]
    to_tag: Optional[float]
    file_id: Optional[str] = None
    line_idx: Optional[int] = None


@dataclass
class MotionEvent:
    """Structured event extracted from one normalized caption-token sequence.

    ``trigger_idx`` and ``local_start``/``local_end`` are global zero-based token
    indices; local endpoints are inclusive. ``trigger_local_start`` and
    ``trigger_local_end`` are inclusive offsets within ``local_text``. ``parts_hint``
    uses names from ``mask4=[spine,lhand,rhand,lower]``. ``relation_to_prev`` is one
    of ``parallel``, ``before``, ``after``, ``then``, ``seq``, or ``None``. ``slots``
    may contain side, manner, body-parts, direction, target relation/target,
    effector, and phrase-alias metadata such as style.
    """

    verb: str
    trigger_lemma: str
    trigger_idx: int
    local_text: str
    parts_hint: List[str]
    relation_to_prev: Optional[str] = None
    modifier_text: str = ""
    local_start: Optional[int] = None
    local_end: Optional[int] = None
    trigger_local_start: Optional[int] = None
    trigger_local_end: Optional[int] = None
    slots: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TriggerCandidate:
    trigger_idx: int
    canonical_verb: str
    extra_slots: Dict[str, Any] = field(default_factory=dict)
    trigger_span_start: Optional[int] = None
    trigger_span_end: Optional[int] = None

    def __post_init__(self):
        if self.trigger_span_start is None:
            self.trigger_span_start = int(self.trigger_idx)
        if self.trigger_span_end is None:
            self.trigger_span_end = int(self.trigger_idx)


def parse_text_line(raw_line: str, *, file_id: Optional[str] = None, line_idx: Optional[int] = None) -> ParsedTextLine:
    """Parse one HumanML3D text line into caption and aligned token fields.

    Args:
        raw_line: ``caption#lemma/POS ...#from_tag#to_tag`` record. Missing fields
            are allowed; caption-only input is tokenized and lemmatized locally.
        file_id: Optional source identifier retained as provenance.
        line_idx: Optional zero-based source-line index retained as provenance.

    Returns:
        A ``ParsedTextLine``. Malformed or empty time tags become ``None`` rather
        than raising. Provided tagged tokens are split at their final ``/``; when no
        tagged sequence exists, NLTK is attempted and local heuristics provide a
        dependency-tolerant fallback.
    """

    parts = raw_line.rstrip("\n").split("#")
    caption = parts[0].strip()
    tagged = parts[1].strip() if len(parts) > 1 else ""
    tagged_tokens = [tok for tok in tagged.split() if tok]
    lemma_tokens: List[str] = []
    pos_tags: List[str] = []
    for tok in tagged_tokens:
        if "/" in tok:
            lemma, pos = tok.rsplit("/", 1)
            lemma_tokens.append(_normalize_surface_token(lemma))
            pos_tags.append(pos)
        else:
            lemma_tokens.append(_normalize_surface_token(tok))
            pos_tags.append("")
    if not lemma_tokens and caption:
        lemma_tokens, pos_tags, tagged_tokens = _free_text_nlp_preprocess(caption)

    def _parse_tag(idx: int) -> Optional[float]:
        if len(parts) <= idx:
            return None
        val = parts[idx].strip()
        if not val:
            return None
        try:
            out = float(val)
        except Exception:
            return None
        return out

    return ParsedTextLine(
        raw_line=raw_line.rstrip("\n"),
        caption=caption,
        lemma_tokens=lemma_tokens,
        pos_tags=pos_tags,
        tagged_tokens=tagged_tokens,
        f_tag=_parse_tag(2),
        to_tag=_parse_tag(3),
        file_id=file_id,
        line_idx=line_idx,
    )


def _normalize_allowed_verbs(allowed_verbs: Optional[Iterable[str]]) -> Optional[Set[str]]:
    if allowed_verbs is None:
        return None
    out = {str(v).strip().lower() for v in allowed_verbs if str(v).strip()}
    return out if out else set()


def _verb_allowed(verb: str, allowed_verbs: Optional[Set[str]]) -> bool:
    return allowed_verbs is None or str(verb) in allowed_verbs


def _detect_trigger_candidates(
    tokens: Sequence[str],
    pos_tags: Optional[Sequence[str]] = None,
    allowed_verbs: Optional[Iterable[str]] = None,
) -> List[TriggerCandidate]:
    """Detect ordered canonical motion-verb triggers in normalized tokens.

    ``allowed_verbs=None`` permits every shared motion verb, while an empty iterable
    permits none. The allow-list is normalized to lowercase and is applied after
    multi-token action aliases are canonicalized. POS and phrase-context rules
    suppress noun-like false positives.
    """

    allowed_set = _normalize_allowed_verbs(allowed_verbs)
    out: List[TriggerCandidate] = []
    n = len(tokens)
    alias_consumed_trigger_positions = set()
    for i in range(n):
        if i in alias_consumed_trigger_positions:
            continue
        if i + 1 < n:
            phrase = (tokens[i], tokens[i + 1])
            if phrase in ACTION_PHRASE_ALIASES:
                verb, extra = ACTION_PHRASE_ALIASES[phrase]
                if not _verb_allowed(verb, allowed_set):
                    continue
                out.append(
                    TriggerCandidate(
                        trigger_idx=i + 1,
                        canonical_verb=verb,
                        extra_slots=dict(extra),
                        trigger_span_start=i,
                        trigger_span_end=i + 1,
                    )
                )
                alias_consumed_trigger_positions.add(i + 1)
                continue
        lemma = tokens[i]
        if lemma in verb2parts:
            if not _verb_allowed(lemma, allowed_set):
                continue
            pos = ""
            if pos_tags is not None and i < len(pos_tags):
                pos = str(pos_tags[i]).upper()
            if lemma == "stand" and i + 1 < n and tokens[i + 1] in PEOPLE_WORDS:
                continue
            if lemma in BODY_PART_CANONICAL and not _is_verb_pos(pos):
                continue
            if lemma in AMBIGUOUS_NOUNLIKE_TRIGGERS and not _is_verb_pos(pos):
                continue
            if _should_skip_trigger(tokens, i, lemma):
                continue
            out.append(TriggerCandidate(trigger_idx=i, canonical_verb=lemma))
    dedup: List[TriggerCandidate] = []
    seen = set()
    for item in out:
        key = (item.trigger_idx, item.canonical_verb)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(item)
    dedup.sort(key=lambda x: x.trigger_idx)
    return dedup


def _relation_from_gap(gap_tokens: Sequence[str]) -> Optional[str]:
    for token, relation in RELATION_PRECEDENCE:
        if token in gap_tokens:
            return relation
    return None


def _prune_attached_modifier_triggers(
    tokens: Sequence[str],
    triggers: Sequence[TriggerCandidate],
) -> List[TriggerCandidate]:
    """
    Remove trigger candidates that are really instrument/modifier phrases
    attached to the previous action rather than standalone events.

    Today this is mainly needed for:
      "kick using his right leg"
      "throw ... using their left hand"
      "sit down briefly using hands for support"

    In these cases, `use` should extend the previous event span instead of
    splitting into a new event and stealing the side/body-part slots.
    """
    if not triggers:
        return []

    kept: List[TriggerCandidate] = []
    for idx, item in enumerate(triggers):
        trig_idx = item.trigger_idx
        lemma = item.canonical_verb
        if lemma != "use" or idx == 0:
            kept.append(item)
            continue

        prev_idx = kept[-1].trigger_idx
        prev_lemma = kept[-1].canonical_verb
        gap_tokens = list(tokens[prev_idx + 1 : trig_idx])
        right_content = _content_tokens_right(tokens, trig_idx, limit=6)

        has_explicit_relation = any(tok in EXPLICIT_RELATION_TOKENS for tok in gap_tokens)
        starts_with_instrument = False
        if right_content:
            first = right_content[0]
            second = right_content[1] if len(right_content) > 1 else None
            if first in SIDE_WORDS and second in BODY_PART_CANONICAL:
                starts_with_instrument = True
            elif first in BODY_PART_CANONICAL or first in {"handrail", "support"}:
                starts_with_instrument = True

        # Keep `use` as its own event when it is sentence-level or explicitly
        # coordinated ("while/then/and/before/after ... use ..."). Otherwise,
        # if it directly trails another action and introduces an instrument/body
        # part phrase, treat it as attached to the previous event.
        if prev_lemma in verb2parts and not has_explicit_relation and starts_with_instrument:
            continue

        kept.append(item)
    return kept


def _trim_span(tokens: Sequence[str]) -> List[str]:
    toks = list(tokens)
    while toks and (toks[0] in STOPWORDS or toks[0] in BOUNDARY_TOKENS):
        toks.pop(0)
    while toks and (toks[-1] in STOPWORDS or toks[-1] in BOUNDARY_TOKENS):
        toks.pop()
    return toks


def _trim_span_with_bounds(tokens: Sequence[str], start: int, end: int) -> Tuple[List[str], int, int]:
    s = int(start)
    e = int(end)
    while s <= e and (tokens[s] in STOPWORDS or tokens[s] in BOUNDARY_TOKENS):
        s += 1
    while e >= s and (tokens[e] in STOPWORDS or tokens[e] in BOUNDARY_TOKENS):
        e -= 1
    if s > e:
        return [], int(start), int(start) - 1
    return list(tokens[s : e + 1]), s, e


def _find_left_start(tokens: Sequence[str], trigger_idx: int, prev_trigger_idx: int) -> int:
    start = trigger_idx
    floor = prev_trigger_idx + 1
    while start - 1 >= floor:
        prev = tokens[start - 1]
        if prev in BOUNDARY_TOKENS:
            break
        if prev in STOPWORDS:
            break
        if prev in MANNER_WORDS or prev in SIDE_WORDS or prev in BODY_PART_CANONICAL:
            start -= 1
            continue
        break
    return start


def _find_right_end(tokens: Sequence[str], trigger_idx: int, next_trigger_idx: int) -> int:
    return next_trigger_idx - 1 if next_trigger_idx >= 0 else len(tokens) - 1


def _find_conservative_right_end(
    tokens: Sequence[str],
    start: int,
    end: int,
    trigger_span_end: int,
) -> int:
    """Cut event-local text before explicit next-event relation tails.

    The parser intentionally keeps plain "and" because many motion phrases use it
    inside a single action ("back and forth", "up and down").  We only cut the
    stronger sequence marker "and then" plus explicit temporal/parallel markers.
    """
    start = int(max(0, start))
    end = int(min(len(tokens) - 1, end))
    trigger_span_end = int(trigger_span_end)
    if end <= trigger_span_end:
        return end

    scan_start = max(start, trigger_span_end + 1)
    for i in range(scan_start, end + 1):
        tok = tokens[i]
        if tok == "and" and i + 1 <= end and tokens[i + 1] == "then":
            return max(start, i - 1)
        if tok in RIGHT_CUT_RELATION_TOKENS:
            if tok == "then" and i - 1 >= start and tokens[i - 1] == "and":
                return max(start, i - 2)
            return max(start, i - 1)
    return end


def _prev_content_token(tokens: Sequence[str], idx: int) -> Optional[str]:
    j = idx - 1
    while j >= 0:
        tok = tokens[j]
        if tok not in STOPWORDS:
            return tok
        j -= 1
    return None


def _next_content_token(tokens: Sequence[str], idx: int) -> Optional[str]:
    j = idx + 1
    while j < len(tokens):
        tok = tokens[j]
        if tok not in STOPWORDS:
            return tok
        j += 1
    return None


def _content_tokens_right(tokens: Sequence[str], idx: int, limit: int = 5) -> List[str]:
    out: List[str] = []
    j = idx + 1
    while j < len(tokens) and len(out) < limit:
        tok = tokens[j]
        if tok not in STOPWORDS:
            out.append(tok)
        j += 1
    return out


def _content_tokens_left(tokens: Sequence[str], idx: int, limit: int = 5) -> List[str]:
    out: List[str] = []
    j = idx - 1
    while j >= 0 and len(out) < limit:
        tok = tokens[j]
        if tok not in STOPWORDS:
            out.append(tok)
        j -= 1
    return out


def _window_contains(tokens: Sequence[str], start: int, end: int, values: Sequence[str]) -> bool:
    vals = set(values)
    lo = max(0, start)
    hi = min(len(tokens), end)
    return any(tok in vals for tok in tokens[lo:hi])


def _is_directional_face_context(
    tokens: Sequence[str],
    idx: int,
    *,
    prev_raw: Optional[str],
    next_content: Optional[str],
    left_content: Sequence[str],
    right_content: Sequence[str],
) -> bool:
    """Keep face only when it means orientation, not the body-part noun."""
    orientation_targets = {
        "away",
        "backward",
        "backwards",
        "camera",
        "direction",
        "forward",
        "forwards",
        "front",
        "left",
        "opposite",
        "outward",
        "outwards",
        "right",
        "screen",
        "side",
        "us",
    }
    noun_left_markers = {
        "by",
        "cheek",
        "cheeks",
        "cover",
        "front",
        "hold",
        "mouth",
        "near",
        "of",
        "on",
        "palm",
        "scratch",
        "shield",
        "touch",
        "toward",
        "towards",
    }
    possessive_or_article = {"his", "her", "their", "the", "my", "your", "our"}
    if prev_raw in possessive_or_article:
        return False
    if any(tok in noun_left_markers for tok in left_content[:5]):
        return False
    if next_content in {"area", "head"}:
        return False
    if next_content in orientation_targets:
        return True
    if "opposite" in right_content[:3] and "direction" in right_content[:5]:
        return True
    if "from" in right_content[:2] and "side" in right_content[:5]:
        return False
    if next_content in {"up", "down"}:
        # Mostly appears as "palm/forearm facing up/down" or "face down in plank",
        # which is posture/modifier text rather than a standalone face event.
        return False
    return False


def _should_skip_trigger(tokens: Sequence[str], idx: int, lemma: str) -> bool:
    prev_raw = tokens[idx - 1] if idx - 1 >= 0 else None
    next_raw = tokens[idx + 1] if idx + 1 < len(tokens) else None
    left_raw = list(tokens[max(0, idx - 4) : idx])
    prev_content = _prev_content_token(tokens, idx)
    next_content = _next_content_token(tokens, idx)
    right_content = _content_tokens_right(tokens, idx, limit=6)
    left_content = _content_tokens_left(tokens, idx, limit=6)

    if lemma in ALWAYS_SKIP_NOUNLIKE_TRIGGERS:
        return True

    if lemma == "take" and any(tok in {"step", "steps"} for tok in right_content[:3]):
        return True
    if lemma == "take" and any(tok in {"break", "rest"} for tok in right_content[:3]):
        return True

    if lemma == "step":
        if prev_content in {"box"}:
            return True
        if prev_content in COUNT_WORDS and _window_contains(tokens, idx - 5, idx, ["walk", "run"]):
            return True
        if any(tok in COUNT_WORDS for tok in left_content[:4]) and _window_contains(
            tokens, idx - 6, idx, ["walk", "run", "jog", "take"]
        ):
            return True

    if lemma == "break" and prev_content in {"take"}:
        return True

    if lemma == "place" and (prev_content in {"in", "same", "original"} or prev_raw in {"same", "original"}):
        return True

    if lemma == "cross" and (next_raw == "legged" or next_content in {"leg", "legs", "legged"}):
        return True

    if lemma == "look" and next_raw in {"to", "like"}:
        return True

    if lemma == "move" and "back" in right_content and "forth" in right_content and any(tok in BODY_PART_CANONICAL for tok in left_content):
        return True

    if lemma == "walk" and prev_content in {"continue", "continues", "continuing"}:
        return True

    if lemma == "face":
        if not _is_directional_face_context(
            tokens,
            idx,
            prev_raw=prev_raw,
            next_content=next_content,
            left_content=left_content,
            right_content=right_content,
        ):
            return True

    if lemma == "close" and (next_content == "to" or prev_content in BODY_PART_CANONICAL):
        return True

    if lemma == "box" and (
        next_content == "step"
        or prev_raw in {"a", "an", "the", "this", "that"}
        or prev_raw in {"heavy", "light", "medium", "small", "large", "sized", "cardboard"}
        or prev_content in {
            "hold",
            "holding",
            "pick",
            "grab",
            "carry",
            "bring",
            "take",
            "put",
            "sized",
            "heavy",
            "shelf",
        }
    ):
        return True

    if lemma == "point" and (
        prev_content in {"start", "starting", "score"}
        or prev_raw in {"start", "starting"}
        or any(tok in {"start", "starting"} for tok in left_raw)
    ):
        return True

    if lemma == "come" and prev_raw == "to":
        return True

    if lemma == "go" and prev_raw in {"let", "lets"}:
        return True

    if lemma == "throw" and any(tok in AUX_WORDS for tok in left_raw):
        return True

    if lemma == "curve" and _window_contains(tokens, idx - 4, idx, ["walk", "run"]):
        return True

    if lemma == "spread" and prev_content in {"leg", "legs"}:
        return True

    if lemma == "stay" and next_content == "steady":
        return True

    if lemma == "lift" and "to" in right_content[:3] and any(tok in {"catch", "throw"} for tok in right_content):
        return True

    if lemma == "stoop" and right_content[:1] == ["to"] and any(tok in {"pick", "place"} for tok in right_content[1:4]):
        return True

    if lemma == "sit" and ("look" in left_raw or "like" in left_raw):
        return True

    if lemma == "come" and (prev_content == "way" or "way" in left_raw):
        return True

    return False


def _extract_slots(local_tokens: Sequence[str], extra_slots: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract lightweight semantic slots from one event-local token span.

    Returned fields are present only when detected: ``side`` (left/right/both),
    ``manner`` list, canonical ``body_parts`` list, ``direction``,
    ``target_relation``, ``target``, and derived ``effector``. ``extra_slots`` is
    shallow-copied first, so phrase aliases can seed fields such as ``style``;
    caller dictionaries are not mutated.
    """

    slots: Dict[str, Any] = {}
    if extra_slots:
        slots.update(extra_slots)

    side_values: List[str] = []
    direction = None
    for i, tok in enumerate(local_tokens):
        if tok == "both":
            side_values.append("both")
            continue
        if tok not in {"left", "right"}:
            continue
        prev_tok = _prev_content_token(local_tokens, i)
        next_tok = _next_content_token(local_tokens, i)
        if next_tok in BODY_PART_CANONICAL:
            side_values.append(tok)
            continue
        if prev_tok in {"to", "toward", "towards", "face", "facing", "turn"} or next_tok == "side":
            direction = tok
            continue
        side_values.append(tok)
    if side_values:
        slots["side"] = "both" if "both" in side_values or len(set(side_values)) > 1 else side_values[0]

    manners = [tok for tok in local_tokens if tok in MANNER_WORDS]
    if manners:
        slots["manner"] = manners

    body_parts = [BODY_PART_CANONICAL[tok] for tok in local_tokens if tok in BODY_PART_CANONICAL]
    if body_parts:
        slots["body_parts"] = sorted(set(body_parts))
    for i, tok in enumerate(local_tokens):
        if tok in {"forward", "forwards"}:
            direction = "forward"
        if tok in {"backward", "backwards", "back"}:
            direction = "backward"
        if tok in {"sideways", "sideway", "up", "down"}:
            direction = tok
        if tok == "front":
            direction = "front"
        if tok == "clockwise":
            direction = "clockwise"
        if tok == "counterclockwise":
            direction = "counterclockwise"
        if tok == "counter" and i + 1 < len(local_tokens) and local_tokens[i + 1] == "clockwise":
            direction = "counterclockwise"
    if direction is not None:
        slots["direction"] = direction

    for patt, rel_name in RELATION_PATTERNS:
        plen = len(patt)
        for i in range(len(local_tokens) - plen + 1):
            if tuple(local_tokens[i : i + plen]) != patt:
                continue
            target = None
            for j in range(i + plen, len(local_tokens)):
                tok = local_tokens[j]
                if tok in STOPWORDS or tok in SIDE_WORDS:
                    continue
                if tok in BODY_PART_CANONICAL:
                    target = BODY_PART_CANONICAL[tok]
                    break
                if re.fullmatch(r"[a-z][a-z\-']*", tok):
                    target = tok
                    break
            slots["target_relation"] = rel_name
            if target is not None:
                slots["target"] = target
            break
        if "target_relation" in slots:
            break

    if "body_parts" in slots and "effector" not in slots:
        if "hand" in slots["body_parts"]:
            slots["effector"] = "hands"
        elif "arm" in slots["body_parts"]:
            slots["effector"] = "arms"
        elif "leg" in slots["body_parts"] or "knee" in slots["body_parts"] or "foot" in slots["body_parts"]:
            slots["effector"] = "lower"

    return slots


def extract_motion_events(record: ParsedTextLine, *, allowed_verbs: Optional[Iterable[str]] = None) -> List[MotionEvent]:
    """Extract ordered structured motion events from a parsed text record.

    Candidate triggers are restricted by ``allowed_verbs``, pruned for attached
    modifier uses, and expanded into conservative local token spans. Strong
    temporal/parallel markers and ``and then`` terminate the previous local span;
    plain ``and`` remains because it often occurs inside one action. Relations are
    inferred from tokens between adjacent triggers.

    Args:
        record: Parsed caption and aligned normalized tokens.
        allowed_verbs: Optional canonical-verb allow-list. ``None`` disables
            filtering; an empty iterable returns no events.

    Returns:
        Events in trigger order. Global and trigger-local span endpoints are
        inclusive token indices. ``parts_hint`` uses the current coarse
        ``mask4=[spine,lhand,rhand,lower]`` labels; source legs, orientation, and
        trajectory bits all currently collapse to ``lower``. ``record`` is not
        mutated.
    """

    tokens = [tok for tok in record.lemma_tokens if tok]
    if not tokens:
        tokens = [_normalize_surface_token(tok) for tok in re.findall(r"[A-Za-z0-9\-']+", record.caption.lower())]
    tokens = [tok for tok in tokens if tok]
    triggers = _detect_trigger_candidates(tokens, record.pos_tags, allowed_verbs=allowed_verbs)
    triggers = _prune_attached_modifier_triggers(tokens, triggers)
    if not triggers:
        return []

    events: List[MotionEvent] = []
    prev_trigger_idx = -1
    prev_end = -1
    for trig_ord, trig in enumerate(triggers):
        trig_idx = trig.trigger_idx
        canonical_verb = trig.canonical_verb
        extra_slots = trig.extra_slots
        next_trigger_idx = triggers[trig_ord + 1].trigger_idx if trig_ord + 1 < len(triggers) else -1
        start = _find_left_start(tokens, trig_idx, prev_trigger_idx=max(prev_trigger_idx, prev_end))
        start = min(start, int(trig.trigger_span_start))
        end = _find_right_end(tokens, trig_idx, next_trigger_idx)
        end = _find_conservative_right_end(tokens, start, end, int(trig.trigger_span_end))
        local_tokens, local_start, local_end = _trim_span_with_bounds(tokens, start, end)
        if not local_tokens:
            local_tokens = [canonical_verb]
            local_start = trig_idx
            local_end = trig_idx
        trig_local_start = max(0, int(trig.trigger_span_start) - int(local_start))
        trig_local_end = max(trig_local_start, int(trig.trigger_span_end) - int(local_start))
        trig_local_end = min(trig_local_end, len(local_tokens) - 1)
        modifier_tokens = list(local_tokens)
        del modifier_tokens[trig_local_start : trig_local_end + 1]
        modifier_tokens = _trim_span(modifier_tokens)
        relation_to_prev = None
        if events:
            gap = tokens[prev_trigger_idx + 1 : trig_idx]
            relation_to_prev = _relation_from_gap(gap)
        slots = _extract_slots(local_tokens, extra_slots=extra_slots)
        events.append(
            MotionEvent(
                verb=canonical_verb,
                trigger_lemma=tokens[trig_idx],
                trigger_idx=int(trig_idx),
                local_text=" ".join(local_tokens),
                modifier_text=" ".join(modifier_tokens),
                parts_hint=_canonical_parts_from_verb(canonical_verb),
                relation_to_prev=relation_to_prev,
                local_start=int(local_start),
                local_end=int(local_end),
                trigger_local_start=int(trig_local_start),
                trigger_local_end=int(trig_local_end),
                slots=slots,
            )
        )
        prev_trigger_idx = trig_idx
        prev_end = end
    return events


def parse_motion_text_events(
    raw_line: str,
    *,
    file_id: Optional[str] = None,
    line_idx: Optional[int] = None,
    allowed_verbs: Optional[Iterable[str]] = None,
) -> Tuple[ParsedTextLine, List[MotionEvent]]:
    """Parse one text record and extract its supported motion events.

    Args:
        raw_line: HumanML3D-style text record or caption-only string.
        file_id: Optional source identifier retained in the parsed record.
        line_idx: Optional zero-based source-line index retained in the record.
        allowed_verbs: Optional canonical-verb allow-list. ``None`` allows every
            verb in ``verb2parts``; an empty iterable allows none.

    Returns:
        ``(record, events)`` where ``record`` preserves text/token metadata and
        ``events`` is ordered by trigger token index. No motion-frame conversion is
        performed.
    """

    record = parse_text_line(raw_line, file_id=file_id, line_idx=line_idx)
    events = extract_motion_events(record, allowed_verbs=allowed_verbs)
    return record, events


def iter_text_lines(
    lines: Iterable[str],
    *,
    file_id: Optional[str] = None,
    allowed_verbs: Optional[Iterable[str]] = None,
) -> Iterable[Tuple[ParsedTextLine, List[MotionEvent]]]:
    """Yield parsed records and events for each nonblank source line.

    ``line_idx`` preserves the zero-based index in the original iterable, including
    skipped blank lines. Parsing is lazy and propagates the same ``file_id`` and
    verb allow-list to every yielded record.
    """

    for idx, raw in enumerate(lines):
        if not raw.strip():
            continue
        yield parse_motion_text_events(raw, file_id=file_id, line_idx=idx, allowed_verbs=allowed_verbs)
