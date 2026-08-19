"""Normalize parsed long-text events to the generator's supported verb set.

The normalizer keeps a full audit trail: supported events remain anchors, aliases
are rewritten to supported verbs, parser noise is dropped, and selected out-of-
vocabulary (OOV) events contribute context to neighboring anchors.  Text offsets
in this module are inclusive indices over the parser's normalized caption tokens.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from newproj.data.motion_event_parser import MotionEvent, parse_motion_text_events


_DATASETS_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUPPORTED_VERBS = _DATASETS_ROOT / "newproj/configs/longtext_event_normalizer/supported_verbs_v1.json"
DEFAULT_OOV_RULES = _DATASETS_ROOT / "newproj/configs/longtext_event_normalizer/oov_rules_v1.json"


PREV_BIASED_MERGE_VERBS = {
    "return",
    "land",
    "rest",
    "stay",
    "remain",
    "pause",
    "regain",
    "close",
}

NEXT_BIASED_MERGE_VERBS = {
    "approach",
    "aim",
    "assist",
    "build",
    "prepare",
    "proceed",
    "recover",
}

CONTEXT_ONLY_MERGE_VERBS = {
    "face",
    "gesture",
    "counter",
    "clockwise",
    "shape",
    "level",
    "arch",
    "curve",
    "circle",
    "zag",
    "go",
}


@dataclass
class NormalizerRule:
    """Configured handling policy for one out-of-vocabulary verb."""

    handling: str
    target_verb: Optional[str] = None
    confidence: str = ""
    note: str = ""


@dataclass
class RawEventDecision:
    """Record how one parsed event is handled before generation.

    ``local_start``, ``local_end``, and ``trigger_idx`` are inclusive/global
    indices in the normalized caption-token sequence.  Merge target fields are
    populated only when a ``merge_to_neighbor`` decision finds an anchor.
    """

    raw_index: int
    raw_verb: str
    handling: str
    gen_verb: Optional[str]
    confidence: str
    note: str
    local_text: str
    local_start: Optional[int]
    local_end: Optional[int]
    trigger_idx: Optional[int]
    event: Dict[str, Any]
    merge_target_norm_index: Optional[int] = None
    merge_target_raw_index: Optional[int] = None
    merge_reason: str = ""
    merge_score: Optional[float] = None


@dataclass
class NormalizedEvent:
    """Represent one supported generation anchor and any merged OOV context.

    ``event`` is a detached dictionary derived from the parsed ``MotionEvent``.
    Its ``verb``/``gen_verb`` fields contain the supported generation verb while
    ``raw_verb`` preserves the parser output.
    """

    norm_index: int
    raw_index: int
    gen_verb: str
    raw_verb: str
    normalize_type: str
    local_text: str
    normalized_local_text: str
    event: Dict[str, Any]
    confidence: str
    note: str
    merged_oov_events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class NormalizedTextResult:
    """Collect normalized anchors and the complete per-event decision audit."""

    raw_line: str
    caption: str
    raw_events: List[Dict[str, Any]]
    decisions: List[RawEventDecision]
    normalized_events: List[NormalizedEvent]
    dropped_events: List[RawEventDecision]
    unsupported_events: List[RawEventDecision]
    unmerged_events: List[RawEventDecision]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the result while retaining the existing ``raw_events`` list.

        Dataclass-based decision/event lists are recursively copied by ``asdict``;
        the already serialized ``raw_events`` list is inserted by reference.
        """

        return {
            "raw_line": self.raw_line,
            "caption": self.caption,
            "raw_events": self.raw_events,
            "decisions": [asdict(x) for x in self.decisions],
            "normalized_events": [asdict(x) for x in self.normalized_events],
            "dropped_events": [asdict(x) for x in self.dropped_events],
            "unsupported_events": [asdict(x) for x in self.unsupported_events],
            "unmerged_events": [asdict(x) for x in self.unmerged_events],
        }


class LongTextEventNormalizer:
    """Apply configured supported-verb and OOV policies to parsed motion events.

    The instance copies the rule mapping and normalizes the supported verbs to
    lowercase.  Rule objects themselves are retained by reference; callers should
    treat them as immutable after construction.
    """

    def __init__(
        self,
        *,
        supported_verbs: Iterable[str],
        oov_rules: Dict[str, NormalizerRule],
    ) -> None:
        self.supported_verbs = {str(v).strip().lower() for v in supported_verbs if str(v).strip()}
        self.oov_rules = dict(oov_rules)

    @classmethod
    def from_files(
        cls,
        *,
        supported_verbs_path: Path | str = DEFAULT_SUPPORTED_VERBS,
        oov_rules_path: Path | str = DEFAULT_OOV_RULES,
    ) -> "LongTextEventNormalizer":
        """Load supported verbs and OOV normalization rules from JSON files.

        Args:
            supported_verbs_path: JSON file with a top-level ``verbs`` list.
            oov_rules_path: JSON file whose ``rules`` mapping associates each raw
                verb with ``handling``, optional ``target_verb``, ``confidence``,
                and ``note`` fields.

        Returns:
            A normalizer configured from the two files. Missing ``verbs`` or
            ``rules`` fields are treated as empty collections.

        Raises:
            OSError: If either configuration file cannot be opened.
            json.JSONDecodeError: If either file is not valid JSON.

        Notes:
            In the canonical checkout, the current default constants resolve under
            a nonexistent ``common/newproj`` directory. Callers must pass explicit
            paths until that implementation issue is corrected.
        """

        supported_path = Path(supported_verbs_path)
        rules_path = Path(oov_rules_path)
        with supported_path.open("r", encoding="utf-8") as f:
            supported_data = json.load(f)
        with rules_path.open("r", encoding="utf-8") as f:
            rules_data = json.load(f)
        rules = {}
        for verb, rule in (rules_data.get("rules") or {}).items():
            rules[str(verb).strip().lower()] = NormalizerRule(
                handling=str(rule.get("handling", "needs_review")),
                target_verb=rule.get("target_verb"),
                confidence=str(rule.get("confidence", "")),
                note=str(rule.get("note", "")),
            )
        return cls(supported_verbs=supported_data.get("verbs") or [], oov_rules=rules)

    def parse_and_normalize(
        self,
        raw_line: str,
        *,
        file_id: Optional[str] = None,
        line_idx: Optional[int] = None,
    ) -> NormalizedTextResult:
        """Parse one HumanML3D text line and normalize all detected events.

        Args:
            raw_line: ``caption#lemma/POS ...#from_tag#to_tag`` text record. A
                caption-only string is also accepted by the parser.
            file_id: Optional provenance identifier copied into the parsed record.
            line_idx: Optional zero-based source-line index used as provenance.

        Returns:
            A result containing the caption, raw event dictionaries, per-event
            decisions, supported normalized anchors, and separate dropped,
            unsupported, and unmerged lists. Parsing is intentionally unrestricted;
            supported-verb filtering happens during normalization.
        """

        record, raw_events = parse_motion_text_events(
            raw_line,
            file_id=file_id,
            line_idx=line_idx,
            allowed_verbs=None,
        )
        return self.normalize_events(raw_line=raw_line, caption=record.caption, raw_events=raw_events)

    def normalize_events(
        self,
        *,
        raw_line: str,
        caption: str,
        raw_events: Sequence[MotionEvent],
    ) -> NormalizedTextResult:
        """Normalize pre-parsed events and merge eligible OOV context into anchors.

        Native and alias events become generation anchors. ``drop_parser_noise``
        and ``unsupported`` rules are reported but omitted from anchors, while
        ``merge_to_neighbor`` rules choose a supported anchor using fixed
        return/resume rules, relation phrases, clause boundaries, direction bias,
        and token distance. Merged OOV text augments ``normalized_local_text`` but
        never changes the anchor's supported generation verb.

        Args:
            raw_line: Original source line retained for auditing.
            caption: Caption text used to locate punctuation-based clause boundaries.
            raw_events: Parsed events in caption order. Their global token spans are
                inclusive ``local_start``/``local_end`` indices.

        Returns:
            A detached ``NormalizedTextResult``. Input ``MotionEvent`` objects are
            not mutated; nested event dictionaries are copied before annotation.
        """

        decisions = [self._classify_event(i, ev) for i, ev in enumerate(raw_events)]
        clause_boundaries = self._clause_boundaries(caption)
        normalized_events: List[NormalizedEvent] = []
        raw_to_norm: Dict[int, int] = {}
        dropped: List[RawEventDecision] = []
        unsupported: List[RawEventDecision] = []
        merge_pending: List[RawEventDecision] = []

        for dec in decisions:
            if dec.handling in {"native_supported", "alias_to_supported"}:
                norm_index = len(normalized_events)
                raw_to_norm[dec.raw_index] = norm_index
                normalized_events.append(self._make_normalized_event(norm_index, dec))
            elif dec.handling == "drop_parser_noise":
                dropped.append(dec)
            elif dec.handling == "unsupported":
                unsupported.append(dec)
            elif dec.handling == "merge_to_neighbor":
                merge_pending.append(dec)
            else:
                # Unknown rules are deliberately treated as unsupported so the
                # generation chain never silently absorbs an undecided event.
                dec.handling = "unsupported"
                dec.note = (dec.note + " Unknown handling; treated as unsupported.").strip()
                unsupported.append(dec)

        unmerged: List[RawEventDecision] = []
        for dec in merge_pending:
            target = self._choose_merge_target(dec, decisions, raw_to_norm, clause_boundaries)
            if target is None:
                dec.merge_reason = "no_supported_or_alias_anchor"
                unmerged.append(dec)
                continue
            norm_idx, reason, score = target
            dec.merge_target_norm_index = norm_idx
            dec.merge_target_raw_index = normalized_events[norm_idx].raw_index
            dec.merge_reason = reason
            dec.merge_score = score
            normalized_events[norm_idx].merged_oov_events.append(
                {
                    "raw_index": dec.raw_index,
                    "raw_verb": dec.raw_verb,
                    "local_text": dec.local_text,
                    "local_start": dec.local_start,
                    "local_end": dec.local_end,
                    "merge_reason": reason,
                    "merge_score": score,
                    "confidence": dec.confidence,
                }
            )

        for item in normalized_events:
            item.normalized_local_text = self._compose_normalized_local_text(item)
            item.event["normalized_local_text"] = item.normalized_local_text
            item.event["merged_oov_events"] = deepcopy(item.merged_oov_events)

        return NormalizedTextResult(
            raw_line=raw_line,
            caption=caption,
            raw_events=[ev.to_dict() for ev in raw_events],
            decisions=decisions,
            normalized_events=normalized_events,
            dropped_events=dropped,
            unsupported_events=unsupported,
            unmerged_events=unmerged,
        )

    def _classify_event(self, raw_index: int, ev: MotionEvent) -> RawEventDecision:
        raw_verb = str(ev.verb).strip().lower()
        ev_dict = ev.to_dict()
        if raw_verb in self.supported_verbs:
            handling = "native_supported"
            gen_verb = raw_verb
            confidence = "native"
            note = "Already in supported verb set."
        else:
            rule = self.oov_rules.get(raw_verb, NormalizerRule(handling="unsupported", confidence="missing_rule"))
            handling = rule.handling
            gen_verb = str(rule.target_verb).strip().lower() if rule.target_verb else None
            confidence = rule.confidence
            note = rule.note
            if handling == "alias_to_supported" and gen_verb not in self.supported_verbs:
                handling = "unsupported"
                note = (note + f" Invalid alias target {gen_verb!r}; treated as unsupported.").strip()
                gen_verb = None

        return RawEventDecision(
            raw_index=int(raw_index),
            raw_verb=raw_verb,
            handling=handling,
            gen_verb=gen_verb,
            confidence=confidence,
            note=note,
            local_text=str(ev.local_text),
            local_start=ev.local_start,
            local_end=ev.local_end,
            trigger_idx=ev.trigger_idx,
            event=ev_dict,
        )

    def _make_normalized_event(self, norm_index: int, dec: RawEventDecision) -> NormalizedEvent:
        event = deepcopy(dec.event)
        assert dec.gen_verb is not None
        event["raw_verb"] = dec.raw_verb
        event["verb"] = dec.gen_verb
        event["gen_verb"] = dec.gen_verb
        event["normalize_type"] = dec.handling
        event["raw_index"] = dec.raw_index
        local_text = dec.local_text
        if dec.handling == "alias_to_supported":
            local_text = self._rewrite_alias_local_text(local_text, dec.raw_verb, dec.gen_verb)
            event["local_text_raw"] = dec.local_text
            event["local_text"] = local_text
        return NormalizedEvent(
            norm_index=int(norm_index),
            raw_index=dec.raw_index,
            gen_verb=dec.gen_verb,
            raw_verb=dec.raw_verb,
            normalize_type=dec.handling,
            local_text=local_text,
            normalized_local_text=local_text,
            event=event,
            confidence=dec.confidence,
            note=dec.note,
        )

    @staticmethod
    def _rewrite_alias_local_text(local_text: str, raw_verb: str, gen_verb: str) -> str:
        tokens = str(local_text).split()
        replaced = False
        out = []
        for tok in tokens:
            if not replaced and tok.lower() == raw_verb:
                out.append(gen_verb)
                replaced = True
            else:
                out.append(tok)
        if not replaced:
            return f"{gen_verb} ({local_text})"
        return " ".join(out)

    def _choose_merge_target(
        self,
        dec: RawEventDecision,
        decisions: Sequence[RawEventDecision],
        raw_to_norm: Dict[int, int],
        clause_boundaries: Sequence[int] = (),
    ) -> Optional[Tuple[int, str, float]]:
        anchors = [d for d in decisions if d.raw_index in raw_to_norm]
        if not anchors:
            return None

        prev_anchor = None
        next_anchor = None
        for anchor in anchors:
            if anchor.raw_index < dec.raw_index:
                prev_anchor = anchor
            elif anchor.raw_index > dec.raw_index and next_anchor is None:
                next_anchor = anchor

        if dec.raw_verb == "return" and prev_anchor is not None:
            return raw_to_norm[prev_anchor.raw_index], "fixed_return_prev", -100.0

        if dec.raw_verb == "resume" and next_anchor is not None:
            return raw_to_norm[next_anchor.raw_index], "fixed_resume_next", -100.0

        if prev_anchor is not None and self._is_to_infinitive_prev_anchor(prev_anchor):
            return raw_to_norm[prev_anchor.raw_index], "fixed_to_infinitive_prev", -90.0

        relation_target = self._target_anchor_from_relation_phrase(dec, anchors)
        if relation_target is not None:
            return (
                raw_to_norm[relation_target.raw_index],
                "anchor_by_relation_phrase",
                -20.0,
            )

        preferred = self._preferred_direction(dec.raw_verb)
        candidates = []
        for anchor in anchors:
            direction = "prev" if anchor.raw_index < dec.raw_index else "next"
            event_gap = abs(anchor.raw_index - dec.raw_index)
            token_gap = self._token_gap(dec, anchor)
            score = float(event_gap) * 10.0 + float(token_gap)
            crosses_clause = self._crosses_clause_boundary(dec, anchor, clause_boundaries)
            if crosses_clause:
                score += 25.0
            if preferred == direction:
                score -= 5.0
            elif preferred in {"prev", "next"}:
                score += 2.0
            if dec.raw_verb in CONTEXT_ONLY_MERGE_VERBS and event_gap == 1:
                score -= 2.0
            candidates.append((score, anchor, direction, token_gap, crosses_clause))

        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1].raw_index))
        score, anchor, direction, token_gap, crosses_clause = candidates[0]

        # If a strongly directional OOV has the preferred neighbor available,
        # keep that preference only when it does not cross an extra clause boundary.
        if preferred == "prev" and prev_anchor is not None:
            prev_crosses = self._crosses_clause_boundary(dec, prev_anchor, clause_boundaries)
            best_crosses = self._crosses_clause_boundary(dec, anchor, clause_boundaries)
            if not prev_crosses or best_crosses:
                anchor = prev_anchor
                direction = "prev"
                crosses_clause = prev_crosses
                score = (
                    float(abs(anchor.raw_index - dec.raw_index)) * 10.0
                    + float(self._token_gap(dec, anchor))
                    - 5.0
                    + (25.0 if prev_crosses else 0.0)
                )
        elif preferred == "next" and next_anchor is not None:
            next_crosses = self._crosses_clause_boundary(dec, next_anchor, clause_boundaries)
            best_crosses = self._crosses_clause_boundary(dec, anchor, clause_boundaries)
            if not next_crosses or best_crosses:
                anchor = next_anchor
                direction = "next"
                crosses_clause = next_crosses
                score = (
                    float(abs(anchor.raw_index - dec.raw_index)) * 10.0
                    + float(self._token_gap(dec, anchor))
                    - 5.0
                    + (25.0 if next_crosses else 0.0)
                )

        reason = f"{direction}_anchor_by_{preferred or 'nearest'}_rule"
        if crosses_clause:
            reason += "_cross_clause"
        if token_gap >= 10:
            reason += "_long_text_gap"
        return raw_to_norm[anchor.raw_index], reason, float(score)

    @staticmethod
    def _preferred_direction(raw_verb: str) -> str:
        if raw_verb in PREV_BIASED_MERGE_VERBS:
            return "prev"
        if raw_verb in NEXT_BIASED_MERGE_VERBS:
            return "next"
        return "nearest"

    @staticmethod
    def _is_to_infinitive_prev_anchor(anchor: RawEventDecision) -> bool:
        tokens = str(anchor.local_text or "").strip().lower().split()
        if not tokens:
            return False
        if tokens[-1] == "to":
            return True
        if len(tokens) >= 3 and tokens[-3:] == ["as", "if", "to"]:
            return True
        return False

    @staticmethod
    def _token_gap(a: RawEventDecision, b: RawEventDecision) -> int:
        if a.local_start is None or a.local_end is None or b.local_start is None or b.local_end is None:
            return abs(a.raw_index - b.raw_index)
        if a.local_end < b.local_start:
            return int(b.local_start - a.local_end)
        if b.local_end < a.local_start:
            return int(a.local_start - b.local_end)
        return 0

    @staticmethod
    def _clause_boundaries(caption: str) -> List[int]:
        """Return word-boundary indices after punctuation that splits clauses/sentences."""
        boundaries: List[int] = []
        word_idx = -1
        for tok in re.findall(r"[A-Za-z0-9\-']+|[,;.]", str(caption)):
            if tok in {",", ";", "."}:
                if word_idx >= 0:
                    boundaries.append(int(word_idx))
            else:
                word_idx += 1
        return boundaries

    @staticmethod
    def _crosses_clause_boundary(
        a: RawEventDecision,
        b: RawEventDecision,
        clause_boundaries: Sequence[int],
    ) -> bool:
        if a.local_start is None or a.local_end is None or b.local_start is None or b.local_end is None:
            return False
        left_end = min(int(a.local_end), int(b.local_end))
        right_start = max(int(a.local_start), int(b.local_start))
        return any(left_end <= int(boundary) < right_start for boundary in clause_boundaries)

    @staticmethod
    def _target_anchor_from_relation_phrase(
        dec: RawEventDecision,
        anchors: Sequence[RawEventDecision],
    ) -> Optional[RawEventDecision]:
        tokens = str(dec.local_text or "").lower().split()
        if "with" not in tokens:
            return None
        with_idx = tokens.index("with")
        tail = set(tokens[with_idx + 1 :])
        if not tail:
            return None
        candidates = []
        for anchor in anchors:
            names = {str(anchor.raw_verb), str(anchor.gen_verb)}
            if tail.intersection(names):
                candidates.append(anchor)
        if not candidates:
            return None
        candidates.sort(key=lambda x: abs(int(x.raw_index) - int(dec.raw_index)))
        return candidates[0]

    @staticmethod
    def _compose_normalized_local_text(event: NormalizedEvent) -> str:
        if not event.merged_oov_events:
            return event.local_text
        merged = " ; ".join(x["local_text"] for x in event.merged_oov_events if x.get("local_text"))
        if not merged:
            return event.local_text
        return f"{event.local_text} ; context: {merged}"
