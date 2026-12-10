"""Pure input, structured-answer, and rendered-citation validation."""

import json
import re
from collections.abc import Mapping


def validate_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Provide a nonempty question string")
    question = question.strip()
    if len(question) > 4000:
        raise ValueError("Question exceeds 4,000 characters; shorten it first")
    return question


def validate_session_id(session_id):
    if not isinstance(session_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,128}", session_id
    ):
        raise ValueError("Use a session ID containing 1-128 letters, digits, _ or -")
    return session_id


def _rag_unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _rag_bad_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def _rag_validate_answer(content, number_of_sources):
    if not isinstance(content, str) or len(content) > 24000:
        raise ValueError("Expected a bounded JSON string")
    payload = json.loads(
        content,
        object_pairs_hook=_rag_unique_object,
        parse_constant=_rag_bad_constant,
    )
    if not isinstance(payload, dict) or set(payload) != {"abstain", "claims"}:
        raise ValueError("The answer must have exactly abstain and claims")
    if type(payload["abstain"]) is not bool or not isinstance(payload["claims"], list):
        raise ValueError("abstain must be boolean and claims must be an array")

    claims = payload["claims"]
    if payload["abstain"]:
        if claims:
            raise ValueError("An abstention must have an empty claims array")
        return payload
    if not 1 <= len(claims) <= 12:
        raise ValueError("A non-abstaining answer needs 1 to 12 cited claims")

    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"text", "source_ids"}:
            raise ValueError("Each claim must have exactly text and source_ids")
        text = claim["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > 1200:
            raise ValueError("Each claim needs nonempty text of at most 1200 characters")

        ids = claim["source_ids"]
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError("Every claim needs integer source_ids")
        if len(ids) != len(set(ids)) or any(not 1 <= i <= number_of_sources for i in ids):
            raise ValueError(
                f"source_ids must be unique labels from 1 to {number_of_sources}"
            )
        if re.search(
            r"\[\s*(?:(?:source|s)\s*)?\d+(?:\s*[,;\-]\s*(?:(?:source|s)\s*)?\d+)*\s*\]",
            text,
            re.I,
        ):
            raise ValueError("Put citation labels in source_ids, not in claim text")
        if (
            re.search(
                r"(?i)(?:https?://|www\.|doi\.org/|\bdoi\s*:|\b10\.\d{4,9}/)",
                text,
            )
            or re.search(
                r"(?i)\b[a-z0-9][a-z0-9.-]*\.(?:com|org|net|edu|gov|io|ac|uk|de|fr)(?:[/?:#]|\b)",
                text,
            )
            or re.search(r"\[[^\]]+\]\([^)]*\)", text)
        ):
            raise ValueError("Claim text must not contain URLs, DOIs, or Markdown links")
    return payload


def validate_citations(
    answer_text: str,
    sources,
    *,
    abstain_text: str = "I cannot answer this from the retrieved abstracts.",
) -> dict:
    """Check citation IDs and citation coverage on each nonempty line."""
    if not isinstance(answer_text, str):
        raise TypeError("answer_text must be a string")

    if hasattr(sources, "to_dict"):
        sources = sources.to_dict(orient="records")
    if not isinstance(sources, list) or not all(
        isinstance(source, Mapping) for source in sources
    ):
        raise TypeError("sources must be a DataFrame or list of dictionaries")

    # Preserve existing labels if rows have been reordered or filtered.
    has_labels = any("citation" in source for source in sources)
    source_map = {}
    for position, source in enumerate(sources, start=1):
        if not {"doc_id", "title"}.issubset(source):
            raise ValueError("Each source must contain doc_id and title")

        label = source.get("citation") if has_labels else f"[{position}]"
        match = (
            re.fullmatch(r"\[([1-9][0-9]*)\]", label)
            if isinstance(label, str)
            else None
        )
        if match is None:
            raise ValueError(f"Missing or invalid source citation label: {label!r}")
        number = int(match.group(1))
        if number in source_map:
            raise ValueError(f"Duplicate source citation label: [{number}]")
        source_map[number] = source

    text = answer_text.strip()
    abstained = bool(text) and text == abstain_text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cited_indices = set()
    invalid_citations = []
    uncited_lines = []

    if not abstained:
        for line in lines:
            matches = [
                int(value)
                for value in re.findall(r"\[([0-9]+)\]", line)
            ]
            if not matches:
                uncited_lines.append(line)
            for number in matches:
                if number in source_map:
                    cited_indices.add(number)
                else:
                    invalid_citations.append((number, line))

    references = [
        f"[{number}] doc_id={source_map[number]['doc_id']} | "
        f"{source_map[number]['title']}"
        for number in sorted(source_map)
    ]
    return {
        "valid": bool(text) and not invalid_citations and not uncited_lines,
        "empty_answer": not bool(text),
        "abstained": abstained,
        "cited_sources": sorted(cited_indices),
        "unused_sources": sorted(set(source_map) - cited_indices),
        "invalid_citations": invalid_citations,
        "uncited_lines": uncited_lines,
        "references_block": "\n".join(references),
    }
