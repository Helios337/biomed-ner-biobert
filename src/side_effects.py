"""Find the health problems that papers mention together with a medicine."""

import re
from collections import Counter, defaultdict
from typing import Any

from .pubmed import Paper

# A sentence ends at a full stop before a capital letter, but not after "vs.", "Dr." or "E."
SENTENCE_END = re.compile(r"(?<!\bvs)(?<!\bDr)(?<!\bal)(?<!\b[A-Z])[.!?]\s+(?=[A-Z0-9(\[])")
# Too general to say anything about a medicine
GENERAL = {
    "disease", "disorder", "illness", "toxicity", "toxic", "injury", "complication",
    "abnormality", "symptom", "syndrome", "infection", "lesion", "toxicities",
    "poisoning", "overdose", "intoxication",
}

# Pieces of a name that the model cut in the wrong place, such as ", gastric (" or "loss of"
BROKEN = re.compile(r"^\W|[^\w)]$|\b(and|or|of|the)$", re.I)

# "famotidine-induced delirium", "famotidine caused delirium"
CAUSE_AFTER_MEDICINE = re.compile(
    r"^[\s-]*(\w+[\s-]+)?(induced|associated|related)\b"
    r"|(?<!-)\b(caus(e|es|ed|ing)|induc(e|es|ed|ing)|produc(e|es|ed|ing)|provok\w+|precipitat\w+"
    r"|trigger\w*|leads? to|led to|leading to|result(s|ed|ing)? in|associated with|risk (of|for)"
    r"|develop(s|ed|ing)?|side effects?|adverse (effects?|events?|reactions?))\b", re.I,
)
# "delirium caused by famotidine", "delirium after famotidine"
CAUSE_BEFORE_MEDICINE = re.compile(
    r"\b((caused|induced|produced|provoked|triggered|precipitated) by|due to|secondary to"
    r"|associated with|related to|attribut\w+ to|resulting from|following|after|during"
    r"|while (taking|on|receiving)"
    r"|(is|are|was|were|as)\b.{0,40}\b(side effects?|complications?) of)\b", re.I,
)
# Words that say the medicine was given for the problem, or that the problem did not happen
NOT_A_CAUSE = re.compile(
    r"\b(treat\w*|therapy for|prevent\w*|prophyla\w+|protect\w*|improv\w+|reliev\w+|attenuat\w+"
    r"|ameliorat\w+|revers\w+|reduc\w+|decreas\w+|efficacy|effective|no|not|without|never|nor"
    r"|patients with|used (for|in)|indicated)\b|^\W*for\b", re.I,
)
# "withdrawal of famotidine", "non-diabetic"
STOPPED = re.compile(r"\b(discontinu\w+|withdraw\w+|cessation|stopping)( \w+)?\s*$", re.I)
ABSENT = re.compile(r"\b(no|non|not|without)[\s-]*$", re.I)
# "children with cancer after cisplatin": they had the cancer before
HAD_IT_BEFORE = re.compile(
    r"\b(patients|children|adolescents|adults|women|men|people|subjects|individuals|survivors)"
    r" with (\w+ ){0,2}$", re.I,
)
# "cancer patients": also what they had before
WHO = re.compile(r"^\s*(patients?|survivors?|cells?|treatment|therapy)\b", re.I)
# "side effects in people with cancer"
IN_WHOM = re.compile(r"\b(in|among|for)\b", re.I)
# Words that end a list, as "in" does in "hearing loss in patients with cancer"
NOT_A_LIST = re.compile(
    r"\b(in|by|with|for|from|among|during|of|on|via|through|whereas|but|than|when)\b", re.I
)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """The first and last character of every sentence."""
    ends = [match.end() for match in SENTENCE_END.finditer(text)]
    return [(a, b) for a, b in zip([0, *ends], [*ends, len(text)]) if text[a:b].strip()]


def group_key(name: str) -> str:
    """The same for "Seizures" and "seizure"."""
    key = " ".join(re.sub(r"[-\s]+", " ", name.lower()).split())
    return key[:-1] if len(key) > 4 and re.search(r"[^sui]s$", key) else key


def short_forms(text: str, entities: list[dict[str, Any]]) -> dict[str, str]:
    """"torsades de pointes (TdP)" says that TdP is short for torsades de pointes."""
    found = {}
    for long, short in zip(entities, entities[1:]):
        between = text[long["end_char"]:short["start_char"]]
        if (
            between.strip() == "("
            and text[short["end_char"]:short["end_char"] + 1] == ")"
            and long["entity_type"] == short["entity_type"]
            and len(short["text"]) < len(long["text"])
        ):
            found[short["text"]] = long["text"]
    return found


def says_it_is_the_cause(
    text: str,
    medicine: tuple[int, int],
    problem: tuple[int, int],
    other_medicines: list[tuple[int, int]],
    other_problems: list[tuple[int, int]],
) -> bool:
    """
    Whether the words between the medicine and the problem say that one caused the other.
    This is a simple rule, not a trained model, so it is wrong at times.
    """
    first, second = sorted([medicine, problem])
    between = text[first[1]:second[0]]
    if NOT_A_CAUSE.search(between) or ";" in between:
        return False
    if any(first[1] <= start < second[0] for start, _ in other_medicines):
        return False  # Another medicine is nearer to the problem
    if STOPPED.search(text[:medicine[0]][-40:]) or ABSENT.search(text[:problem[0]][-12:]):
        return False
    if WHO.search(text[problem[1]:]):
        return False
    if first == medicine:
        # "treatment of famotidine-induced delirium" is still about delirium from famotidine
        nearer = [end for start, end in other_problems if first[1] <= start and end <= second[0]]
        if nearer and NOT_A_LIST.search(text[max(nearer):second[0]]):
            return False
        if not between.strip():
            return True  # "lithium tremor"
        cause = CAUSE_AFTER_MEDICINE.search(between)
        return bool(cause) and not IN_WHOM.search(between[cause.end():])
    if HAD_IT_BEFORE.search(text[:problem[0]][-60:]):
        return False
    cause = CAUSE_BEFORE_MEDICINE.search(between)
    # In "delirium after nausea from famotidine", what came before the delirium is the nausea
    return bool(cause) and not any(
        first[1] + cause.end() <= start < second[0] for start, _ in other_problems
    )


def _marked(text: str, start: int, end: int, marks: list[tuple[int, int, str]]) -> list[list[str]]:
    """The sentence in pieces, each with its kind: "", "medicine" or "problem"."""
    pieces, position = [], start
    for first, last, kind in sorted(marks):
        if first >= position:
            pieces += [[text[position:first], ""], [text[first:last], kind]]
            position = last
    pieces.append([text[position:end].rstrip(), ""])
    return [piece for piece in pieces if piece[0]]


def find_side_effects(medicine: str, papers: list[Paper], pipeline: Any) -> dict[str, Any]:
    """
    Read the papers and list the health problems named in a sentence with the medicine.

    Problems that at least one paper blames on the medicine come in "blamed", and the others in
    "mentioned", each with the number of papers and the sentences.
    """
    name = re.compile(rf"(?<!\w){re.escape(medicine.strip())}(?!\w)", re.I)
    texts = [f"{paper.title.rstrip('.')}. {paper.abstract}" for paper in papers]
    evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    spellings: dict[str, Counter] = defaultdict(Counter)

    for paper, text, entities in zip(papers, texts, pipeline.find_entities(texts)):
        full_names = short_forms(text, entities)
        aliases = {short for short, full in full_names.items() if name.search(full)}
        spans = [match.span() for match in name.finditer(text)]
        spans += [
            (e["start_char"], e["end_char"]) for e in entities
            if e["entity_type"] == "Chemical" and e["text"] in aliases
        ]
        others = [
            (e["start_char"], e["end_char"]) for e in entities
            if e["entity_type"] == "Chemical"
            and not any(a < e["end_char"] and e["start_char"] < b for a, b in spans)
        ]
        problems = [e for e in entities if e["entity_type"] == "Disease"]
        problem_spans = [(e["start_char"], e["end_char"]) for e in problems]

        best: dict[str, dict[str, Any]] = {}  # One sentence per problem and paper
        for start, end in split_sentences(text):
            here = [span for span in spans if start <= span[0] < end]
            for problem in problems if here else []:
                span = (problem["start_char"], problem["end_char"])
                full = full_names.get(problem["text"], problem["text"])
                key = group_key(full)
                if not start <= span[0] < end:
                    continue
                if key in GENERAL or len(key) < 3 or BROKEN.search(full) or name.search(full):
                    continue
                spellings[key][full if full.isupper() and len(full) <= 5 else full.lower()] += 1
                blamed = any(
                    says_it_is_the_cause(text, one, span, others, problem_spans) for one in here
                )
                if key not in best or (blamed and not best[key]["blamed"]):
                    marks = [(*one, "medicine") for one in here] + [(*span, "problem")]
                    best[key] = {
                        "blamed": blamed,
                        "sentence": _marked(text, start, end, marks),
                        "title": paper.title,
                        "year": paper.year,
                        "url": paper.url,
                    }
        for key, found in best.items():
            evidence[key].append(found)

    results = []
    for key, found in evidence.items():
        found.sort(key=lambda one: not one["blamed"])
        results.append({
            "name": spellings[key].most_common(1)[0][0],
            "papers": len(found),
            "blamed_by": sum(one["blamed"] for one in found),
            "evidence": found,
        })
    results.sort(key=lambda r: (-r["blamed_by"], -r["papers"], r["name"]))
    return {
        "medicine": medicine.strip(),
        "papers_read": len(papers),
        "blamed": [r for r in results if r["blamed_by"]],
        "mentioned": [r for r in results if not r["blamed_by"]],
    }
