"""
triple_extraction.py
=====================

Quality-gated entity/relationship extraction for a GraphRAG pipeline,
tuned for CSR / corporate-compliance documents (Companies Act 2013,
Schedule VII, CSR policies, etc.).

Why this is structured the way it is
------------------------------------
A good prompt lowers the rate of bad extractions but does NOT guarantee
quality -- LLMs drift on borderline cases. So extraction quality is enforced
by FOUR cooperating layers:

    1. PROMPT          - entityhood test + hard bans (reduces garbage at source)
    2. SCHEMA          - typed Enum + controlled FocusArea (model can't invent types)
    3. VALIDATOR       - deterministic rules that REJECT generic nouns, sentence
                         fragments, clause text, and activity phrases (hard floor)
    4. CANONICALIZER   - FocusArea phrases mapped to a Schedule VII taxonomy
                         (turns "Provision of safe drinking water" into a node)

Layers 3-4 are deterministic and auditable: ``extract_graph`` reports exactly
what was rejected and why, and also reduces the dedup load on the downstream
entity resolver.

Public API
----------
    extract_graph(chunks, llm_callable, ...)   # full pipeline
    validate_graph(entities, relationships)    # run the gate on existing output
    save_graph(graph, output_path)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ============================================================
# STRUCTURED OUTPUT SCHEMA
# ============================================================
class EntityType(str, Enum):
    """Closed vocabulary. The model cannot invent a type outside this set."""
    ORGANIZATION = "Organization"          # Sony India Private Limited
    COMMITTEE = "Committee"                # CSR Committee, Board of Directors, Audit Committee
    PERSON = "Person"                      # named individuals
    ROLE = "Role"                          # Chief Financial Officer, Managing Director
    POLICY = "Policy"                      # Corporate Social Responsibility Policy
    PROGRAM = "Program"                    # named programs only (e.g. "Project Saksham")
    PROJECT = "Project"                    # named projects only
    FOCUS_AREA = "FocusArea"               # Education, Healthcare (controlled vocab)
    LOCATION = "Location"                  # Maharashtra, Bengaluru
    BENEFICIARY_GROUP = "BeneficiaryGroup" # Women, Below Poverty Line Families
    REGULATION = "Regulation"              # Companies Act, 2013; Income Tax Act, 1961
    STATUTORY_PROVISION = "StatutoryProvision"  # Schedule VII, Section 135, Rule 4
    FUND = "Fund"                          # PM CARES Fund, PM National Relief Fund


class Entity(BaseModel):
    name: str = Field(..., description="Canonical proper name, no leading article.")
    type: EntityType


class Relationship(BaseModel):
    source: str
    relationship: str = Field(..., description="snake_case predicate.")
    target: str


class GraphExtraction(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]


# ============================================================
# CONTROLLED VOCABULARIES & REJECTION RULES (the deterministic gate)
# ============================================================

# Entities whose ENTIRE normalized name is one of these are generic -> reject.
# (Multi-word proper names like "CSR Committee" survive because the full name
#  is not in this set. "Board of Directors" survives; bare "board" does not.)
GENERIC_STOPLIST = {
    "project", "projects", "programme", "programmes", "program", "programs",
    "policy", "policies", "company", "companies", "act", "acts", "fund",
    "funds", "scheme", "schemes", "activity", "activities", "initiative",
    "initiatives", "committee", "board", "organization", "organisation",
    "organizations", "organisations", "regulation", "regulations", "rule",
    "rules", "section", "sections", "schedule", "schedules", "entity",
    "entities", "person", "persons", "location", "area", "focus area",
    "beneficiary", "beneficiaries", "group", "groups", "contribution",
    "contributions", "provision", "provisions", "objective", "objectives",
    "expenditure", "amount", "budget", "report", "meeting", "year",
    "financial year", "the company", "the board", "the committee",
    # generic legal boilerplate (not a specific named statute/provision)
    "act of parliament", "act of the legislature", "rules made thereunder",
    "law of the land", "applicable law", "applicable laws", "relevant act",
    "said act", "said section", "said rules", "the act", "the rules",
    "the policy", "the project", "the programme", "the program",
}

# A name STARTING with one of these is an activity/obligation phrase, not an
# entity (e.g. "Promoting education", "Provision of safe drinking water").
BANNED_LEADING_TOKENS = {
    "promoting", "promotion", "providing", "provision", "ensuring", "ensure",
    "contributing", "contribution", "supporting", "support", "enhancing",
    "eradicating", "conducting", "undertaking", "setting", "establishing",
    "making", "developing", "development", "improving", "improvement",
    "building", "creating", "organizing", "organising", "conserving",
    "conservation", "protecting", "protection", "empowering", "empowerment",
    "training", "reducing", "increasing", "distributing", "donating",
    "spending", "implementing", "facilitating", "strengthening", "raising",
    "generating", "providing", "rehabilitation", "rehabilitating",
    "measures", "activities", "setting-up", "running", "operating",
}

# Substrings that mark a name as a clause / sentence fragment -> reject.
FRAGMENT_MARKERS = (
    " if not ", " or similar", " of similar nature", " including ",
    " such as ", " etc", " thereof", " as specified", " not specified",
    " any other ", " and other ", " as may be ", " referred to ",
    " mentioned in ", " specified in ", " in respect of ", " relating to ",
    " for the purpose", " subject to ", " in accordance with ",
)

# Articles stripped from the front of an entity name during canonicalization.
_LEADING_ARTICLES = ("the ", "a ", "an ")

MAX_ENTITY_WORDS = 8  # proper names rarely exceed this; fragments blow past it

# FocusArea canonicalization -> Schedule VII (Companies Act 2013) taxonomy.
# Ordered: first matching keyword wins. Tune to your corpus.
FOCUS_AREA_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Sanitation & Drinking Water",
     ("drinking water", "safe water", "water supply", "sanitation",
      "toilet", "swachh", "hygiene")),
    ("Healthcare",
     ("health", "medical", "hospital", "clinic", "disease", "immuni",
      "nutrition", "malnutrition", "preventive")),
    ("Education",
     ("education", "school", "stem", "scholarship", "vocation", "skill",
      "literacy", "teacher", "student", "learning")),
    ("Gender Equality & Women Empowerment",
     ("women", "woman", "gender", "girl")),
    ("Environment",
     ("environment", "tree", "forest", "climate", "conservation of natural",
      "ecolog", "wildlife", "pollution", "renewable", "plantation",
      "sustainab")),
    ("Animal Welfare",
     ("animal", "livestock", "cattle")),
    ("Rural Development",
     ("rural development", "rural area", "rural")),
    ("Poverty, Hunger & Livelihood",
     ("poverty", "hunger", "livelihood", "destitute", "income generation",
      "employment enhancing")),
    ("Heritage & Culture",
     ("heritage", " art", "culture", "handicraft", "monument", "historical")),
    ("Sports",
     ("sport", "olympic", "paralympic", "athlet")),
    ("Armed Forces Welfare",
     ("armed force", "veteran", "war widow", "martyr", "ex-servicemen")),
    ("Disaster Relief",
     ("disaster", "relief fund", "calamity", "pandemic", "covid", "flood",
      "earthquake", "drought")),
    ("Research & Development",
     ("research", "incubator", "innovation", "technology business")),
]


# ============================================================
# NORMALIZATION HELPERS
# ============================================================
def _normalize(name: str) -> str:
    """Lowercase, strip a leading article, strip punctuation, collapse space."""
    s = (name or "").strip().lower()
    for art in _LEADING_ARTICLES:
        if s.startswith(art):
            s = s[len(art):]
            break
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canonical_surface(name: str) -> str:
    """User-facing canonical name: drop leading article, trim, keep casing."""
    s = (name or "").strip()
    low = s.lower()
    for art in _LEADING_ARTICLES:
        if low.startswith(art):
            s = s[len(art):].strip()
            break
    return re.sub(r"\s+", " ", s).strip(" .,:;")


def canonicalize_focus_area(name: str) -> Optional[str]:
    """
    Map a (possibly verbose) focus-area phrase to a short canonical category.

        "Promoting health care"              -> "Healthcare"
        "Provision of safe drinking water"   -> "Sanitation & Drinking Water"
        "Contribution towards STEM"          -> "Education"

    Returns None if nothing matches (caller rejects it).
    """
    low = f" {(name or '').lower()} "
    for canonical, keywords in FOCUS_AREA_RULES:
        if any(kw in low for kw in keywords):
            return canonical
    return None


# ============================================================
# ENTITY VALIDATION (the hard floor)
# ============================================================
def validate_entity(name: str, etype: EntityType) -> Tuple[Optional[Entity], Optional[str]]:
    """
    Returns (entity, None) if accepted (possibly with a canonicalized name),
    or (None, reason) if rejected.
    """
    norm = _normalize(name)
    if not norm:
        return None, "empty"

    # FocusArea is handled by canonicalization, not the generic rules.
    if etype == EntityType.FOCUS_AREA:
        canon = canonicalize_focus_area(name)
        if canon is None:
            return None, "focusarea_not_canonical"
        return Entity(name=canon, type=EntityType.FOCUS_AREA), None

    if norm in GENERIC_STOPLIST:
        return None, "generic_term"

    words = norm.split()
    if len(words) > MAX_ENTITY_WORDS:
        return None, "too_long_fragment"

    padded = f" {norm} "
    if any(marker in padded for marker in FRAGMENT_MARKERS):
        return None, "clause_fragment"

    if words[0] in BANNED_LEADING_TOKENS:
        return None, "activity_phrase"

    return Entity(name=_canonical_surface(name), type=etype), None


def _normalize_predicate(predicate: str) -> str:
    """snake_case, trimmed, single-underscore predicate."""
    p = (predicate or "").strip().lower()
    p = re.sub(r"[^\w\s]", " ", p)
    p = re.sub(r"\s+", "_", p).strip("_")
    return p or "related_to"


def validate_graph(
    entities: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """
    Run the deterministic gate on raw extracted entities/relationships.

    Accepts dict-form entities (``{"name","type",...provenance...}``) so it can
    also be run standalone on an existing raw_graph.json. Relationships whose
    source/target was rejected are dropped; surviving endpoints are rewritten
    to their canonical names.

    Returns (kept_entities, kept_relationships, rejection_counts).
    """
    kept_entities: List[Dict[str, Any]] = []
    rejection_counts: Counter = Counter()
    # original-normalized-name -> accepted canonical name
    accepted_map: Dict[str, str] = {}

    for ent in entities:
        raw_name = ent.get("name", "")
        raw_type = ent.get("type", "")
        try:
            etype = EntityType(raw_type)
        except ValueError:
            rejection_counts["invalid_type"] += 1
            continue

        validated, reason = validate_entity(raw_name, etype)
        if validated is None:
            rejection_counts[reason or "rejected"] += 1
            continue

        accepted_map[_normalize(raw_name)] = validated.name
        new_ent = dict(ent)
        new_ent["name"] = validated.name
        new_ent["type"] = validated.type.value
        kept_entities.append(new_ent)

    kept_relationships: List[Dict[str, Any]] = []
    for rel in relationships:
        src_key = _normalize(rel.get("source", ""))
        tgt_key = _normalize(rel.get("target", ""))
        src = accepted_map.get(src_key)
        tgt = accepted_map.get(tgt_key)
        if src is None or tgt is None:
            rejection_counts["relationship_dangling"] += 1
            continue
        if src == tgt:
            rejection_counts["relationship_self_loop"] += 1
            continue
        new_rel = dict(rel)
        new_rel["source"] = src
        new_rel["target"] = tgt
        new_rel["relationship"] = _normalize_predicate(rel.get("relationship", ""))
        kept_relationships.append(new_rel)

    return kept_entities, kept_relationships, dict(rejection_counts)


# ============================================================
# WINDOW CREATION
# ============================================================
def create_windows(chunks: List[Dict[str, Any]], window_size: int = 5, stride: int = 2):
    """Sliding windows over chunks. Overlap improves recall across boundaries."""
    windows = []
    for i in range(0, len(chunks), stride):
        selected = chunks[i:i + window_size]
        if not selected:
            continue
        windows.append(
            {
                "chunk_ids": [c["chunk_id"] for c in selected],
                "page_nos": sorted({c["page_no"] for c in selected}),
                "source_document": selected[0]["source"],
                "window_text": "\n\n".join(c["chunk_text"] for c in selected),
            }
        )
        if i + window_size >= len(chunks):
            break  # avoid trailing duplicate tail windows
    return windows


# ============================================================
# PROMPT
# ============================================================
SYSTEM_INSTRUCTIONS = """You are a precise knowledge-graph extraction system for \
corporate / CSR / statutory-compliance documents.

Your output feeds a graph database. A node must be a NAMED, REFERABLE THING that \
other facts can point to -- a proper noun, a titled body, a dated/numbered \
statutory reference, or a canonical focus-area label. If you would not naturally \
write it capitalized as a name, it is NOT an entity.

THE ENTITYHOOD TEST (apply to every candidate):
  - Is it a proper name, a titled body, a specific law/clause, or a canonical
    focus area?  -> extract
  - Is it a generic noun, a verb/gerund phrase, an activity description, an
    obligation, a category label, or a clause fragment?  -> DO NOT extract

ALLOWED ENTITY TYPES (use EXACTLY these):
  Organization        a specific company/NGO/agency   e.g. Sony India Private Limited
  Committee           a named/titled governing body    e.g. CSR Committee, Board of Directors
  Person              a named individual               e.g. Kenichiro Yoshida
  Role                a named office/title             e.g. Chief Financial Officer
  Policy              a named policy document          e.g. Corporate Social Responsibility Policy
  Program             a named program                  e.g. Project Saksham
  Project             a named project                  (named only -- never bare "Project")
  FocusArea           a SHORT canonical category       e.g. Education, Healthcare, Environment
  Location            a place                          e.g. Maharashtra, Bengaluru
  BeneficiaryGroup    a defined group of people        e.g. Women, Below Poverty Line Families
  Regulation          a named act/law                  e.g. Companies Act, 2013; Income Tax Act, 1961
  StatutoryProvision  a clause/section/schedule        e.g. Schedule VII, Section 135, Rule 4
  Fund                a named fund                     e.g. PM CARES Fund

HARD REJECTION RULES (never output these):
  - Bare generic nouns: Project, Projects, Policy, Company, The Company, Act,
    Fund, Programme, Committee, Board, Activity, Scheme, Section, Schedule.
  - Verb/gerund phrases & activity descriptions: "Promoting education",
    "Promoting health care", "Provision of safe drinking water",
    "Contribution towards STEM".
  - Clause / sentence fragments: "Any other Project or similar Programme of
    similar nature if not specified in Schedule VII to the Act".
  - Full CSR objective statements or obligation text.

CANONICALIZATION RULES (reduce duplicates BEFORE they reach the graph):
  - Drop leading articles: "The Company" -> resolve to the actual company name
    if it is stated in the text; otherwise do not extract it.
  - Use the fullest proper form and stay consistent:
        "CSR Committee" / "Corporate Social Responsibility Committee" -> ONE entity
        "Board" / "Board of Directors" -> "Board of Directors"
        "CSR Policy" / "Corporate Social Responsibility Policy" -> ONE entity
  - Convert every CSR ACTIVITY into a SHORT FocusArea node, not a sentence:
        "Promoting education, including special education ..." -> FocusArea: Education
        "Provision of safe drinking water"                    -> FocusArea: Sanitation & Drinking Water
  - Keep statute names exact, including the year: "Companies Act, 2013".

RELATIONSHIP RULES:
  - Both endpoints MUST be entities you extracted (no dangling endpoints).
  - Use short snake_case predicates from this preferred set when they fit:
        has_committee, governed_by, member_of, headed_by, responsible_for,
        complies_with, governed_under, focuses_on, contributes_to,
        allocates_budget_to, implements, benefits, located_in, defined_in
  - Extract ONLY relationships explicitly stated. Do not infer.

Return ONLY the structured entities and relationships. No commentary."""


def build_extraction_prompt(window_text: str) -> str:
    return f"{SYSTEM_INSTRUCTIONS}\n\nTEXT:\n\n{window_text}\n"


# ============================================================
# WINDOW EXTRACTION (LLM call + deterministic gate)
# ============================================================
def extract_from_window(window: Dict[str, Any], llm_callable: Callable[[str], GraphExtraction]):
    prompt = build_extraction_prompt(window["window_text"])
    graph: GraphExtraction = llm_callable(prompt)

    raw_entities = [{"name": e.name, "type": e.type.value} for e in graph.entities]
    raw_relationships = [
        {"source": r.source, "relationship": r.relationship, "target": r.target}
        for r in graph.relationships
    ]

    kept_entities, kept_relationships, rejections = validate_graph(
        raw_entities, raw_relationships
    )

    # Attach provenance + dedup within this window.
    prov = {
        "chunk_ids": window["chunk_ids"],
        "page_nos": window["page_nos"],
        "source_document": window["source_document"],
    }

    seen_e = set()
    entities = []
    for e in kept_entities:
        key = (e["name"], e["type"])
        if key in seen_e:
            continue
        seen_e.add(key)
        entities.append({**e, **prov})

    seen_r = set()
    relationships = []
    for r in kept_relationships:
        key = (r["source"], r["relationship"], r["target"])
        if key in seen_r:
            continue
        seen_r.add(key)
        relationships.append({**r, **prov})

    return {"entities": entities, "relationships": relationships, "rejections": rejections}


# ============================================================
# GRAPH EXTRACTION
# ============================================================
def extract_graph(
    chunks: List[Dict[str, Any]],
    llm_callable: Callable[[str], GraphExtraction],
    window_size: int = 5,
    stride: int = 2,
):
    windows = create_windows(chunks, window_size=window_size, stride=stride)
    all_entities: List[Dict[str, Any]] = []
    all_relationships: List[Dict[str, Any]] = []
    total_rejections: Counter = Counter()

    print(f"Processing {len(windows)} windows...")
    for idx, window in enumerate(windows, start=1):
        try:
            result = extract_from_window(window, llm_callable)
            all_entities.extend(result["entities"])
            all_relationships.extend(result["relationships"])
            total_rejections.update(result["rejections"])
            print(
                f"[{idx}/{len(windows)}] "
                f"kept E:{len(result['entities'])} R:{len(result['relationships'])} "
                f"rejected:{sum(result['rejections'].values())}"
            )
        except Exception as e:  # noqa: BLE001
            print(f"Failed window {idx}: {e}")

    print("\n--- Extraction quality report ---")
    print(f"Entities kept:       {len(all_entities)}")
    print(f"Relationships kept:  {len(all_relationships)}")
    if total_rejections:
        print("Rejected (by reason):")
        for reason, n in sorted(total_rejections.items(), key=lambda kv: -kv[1]):
            print(f"  {reason:24s} {n}")

    return {"entities": all_entities, "relationships": all_relationships}


# ============================================================
# SAVE GRAPH
# ============================================================
def save_graph(graph: Dict[str, Any], output_path: str = "data/raw_graph.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)
    print(f"Saved graph to {output_path}")