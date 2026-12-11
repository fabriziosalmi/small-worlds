#!/usr/bin/env python3
"""Validate Small Worlds Italian Q&A DNS seed files against schema, linguistic, and RFC 1035 rules."""

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
RETIRED_IDS_PATH = ROOT / "retired_ids.txt"

DNS_TXT_MAX_BYTES = 255
DNS_TXT_MIN_BYTES = 40
DNS_LABEL_MAX_LEN = 63

VALID_ERAS = [
    "origins", "ancient_civ", "classical", "medieval",
    "renaissance", "scientific_rev", "industrial", "modern", "contemporary",
]
VALID_CATEGORIES = [
    "PHY", "MAT", "CHE", "BIO", "GEO", "AST", "MED",
    "INF", "ING", "FIL", "SOC", "STO", "ART", "LET", "MUS",
]

ERA_YEAR_RANGES = {
    "origins":        (-14_000_000_000, -10_000),
    "ancient_civ":    (-10_000, -600),
    "classical":      (-600, 500),
    "medieval":       (500, 1400),
    "renaissance":    (1400, 1600),
    "scientific_rev": (1600, 1800),
    "industrial":     (1800, 1900),
    "modern":         (1900, 1950),
    "contemporary":   (1950, 2026),
}

REQUIRED_FIELDS = [
    "id", "slug", "year", "year_display", "era", "category", "discipline",
    "concept", "question", "answer", "author", "source_work",
    "prerequisites", "level", "tags",
]
ALLOWED_FIELDS = set(REQUIRED_FIELDS) | {"related", "anchors"}

ID_RE = re.compile(r"^[A-Z]{2,3}-\d{3,4}$")
ID_LOWER_RE = re.compile(r"^[a-z]{2,3}-\d{3,4}$")
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
DISC_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ANCHOR_RE = re.compile(r"^<[A-Z][A-Z0-9_:]+>$")
ENGLISH_DECIMAL_RE = re.compile(r"\d+\.\d+\s*(miliard|milion)", re.IGNORECASE)
CONTROL_OR_QUOTE_RE = re.compile(r'[\x00-\x1f\x7f"\\]')
DASH_CHARS = ("\u2014", "\u2013")

DISCIPLINE_ALIASES = {
    ("INF", "networks"): "networking",
    ("MUS", "composer"): "composition",
}

NEAR_DUP_JACCARD_THRESHOLD = 0.55
NEAR_DUP_MIN_SHARED = 6
ITALIAN_STOPWORDS = frozenset({
    "di", "da", "in", "con", "su", "per", "tra", "fra", "il", "lo", "la",
    "gli", "le", "un", "uno", "una", "del", "dello", "della", "dei", "degli",
    "delle", "al", "allo", "alla", "ai", "agli", "alle", "dal", "dallo",
    "dalla", "dai", "dagli", "dalle", "nel", "nello", "nella", "nei", "negli",
    "nelle", "sul", "sullo", "sulla", "sui", "sugli", "sulle", "che", "ed",
    "ma", "se", "non", "si", "cui", "come", "più", "anche", "però", "sono",
    "ha", "hanno", "fu", "stato", "stata", "stati", "state", "essere",
    "avere", "questo", "questa", "questi", "queste", "quello", "quella",
    "suo", "sua", "suoi", "sue", "loro",
})

TEMPLATE_CONCEPT_RE = re.compile(r"^Sistema .+ di .+\(.+\)$")
BANNED_PHRASES = (
    "che formalizza i principi strutturali di",
    "small worlds",
    "antigravity",
    "coalizzarono",
    "annichilevano",
    "caccia e raccolta nomadica",
)


def load_seed_files(target_files=None):
    """Load JSONL seed files in chronological order; return list of (filename, lineno, obj)."""
    all_defs = []
    errors = 0
    files = target_files if target_files is not None else sorted(SEEDS_DIR.glob("*.jsonl"))
    for fpath in files:
        fpath = Path(fpath)
        if not fpath.exists():
            print(f"  ✗ File not found: {fpath}")
            errors += 1
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for i, raw in enumerate(f, 1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    all_defs.append((fpath.name, i, obj))
                except json.JSONDecodeError as exc:
                    print(f"  ✗ {fpath.name}:{i} - invalid JSON: {exc}")
                    errors += 1
    return all_defs, errors


def load_retired_ids():
    if not RETIRED_IDS_PATH.exists():
        return set()
    lines = RETIRED_IDS_PATH.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def normalize_concept(text):
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def validate_record_schema_and_dns(defs):
    """Enforce v1.0 Italian-only Q&A schema, typography rules, and RFC 1035 255-byte TXT limits."""
    errors = 0
    for fname, lineno, obj in defs:
        loc = f"{fname}:{lineno} [{obj.get('id', '???')}]"

        missing = [field for field in REQUIRED_FIELDS if field not in obj]
        extra = [field for field in obj.keys() if field not in ALLOWED_FIELDS]
        if missing:
            print(f"  ✗ {loc} - missing required fields: {', '.join(missing)}")
            errors += 1
        if extra:
            print(f"  ✗ {loc} - forbidden/legacy fields present: {', '.join(sorted(extra))}")
            errors += 1
        if missing:
            continue

        # ID and category match
        id_val = obj["id"]
        if not isinstance(id_val, str) or not ID_RE.match(id_val):
            print(f"  ✗ {loc} - malformed id '{id_val}'")
            errors += 1
        elif id_val.split("-")[0] != obj.get("category"):
            print(f"  ✗ {loc} - id prefix '{id_val}' does not match category '{obj.get('category')}'")
            errors += 1

        # DNS slug label rules
        slug = obj["slug"]
        if not isinstance(slug, str) or not (2 <= len(slug) <= DNS_LABEL_MAX_LEN) or not SLUG_RE.match(slug):
            print(f"  ✗ {loc} - invalid DNS label slug '{slug}' (must match [a-z0-9-], 2..63 chars)")
            errors += 1
        elif ID_LOWER_RE.match(slug):
            print(f"  ✗ {loc} - slug '{slug}' collides with CNAME id namespace")
            errors += 1

        # Era, category, discipline, level
        era = obj["era"]
        if era not in VALID_ERAS:
            print(f"  ✗ {loc} - invalid era '{era}'")
            errors += 1
        if obj["category"] not in VALID_CATEGORIES:
            print(f"  ✗ {loc} - invalid category '{obj['category']}'")
            errors += 1
        if not isinstance(obj["discipline"], str) or not DISC_RE.match(obj["discipline"]):
            print(f"  ✗ {loc} - invalid discipline '{obj['discipline']}'")
            errors += 1
        elif (obj["category"], obj["discipline"]) in DISCIPLINE_ALIASES:
            canonical = DISCIPLINE_ALIASES[(obj["category"], obj["discipline"])]
            print(f"  ✗ {loc} - non-canonical discipline '{obj['category']}/{obj['discipline']}' (use '{canonical}')")
            errors += 1
        if not isinstance(obj["level"], int) or isinstance(obj["level"], bool) or not (1 <= obj["level"] <= 5):
            print(f"  ✗ {loc} - level must be integer 1..5, got {obj['level']!r}")
            errors += 1

        # Year and year_display consistency
        year = obj["year"]
        ydisp = obj["year_display"]
        if not isinstance(year, int) or isinstance(year, bool):
            print(f"  ✗ {loc} - year must be integer, got {year!r}")
            errors += 1
        elif era in ERA_YEAR_RANGES:
            lo, hi = ERA_YEAR_RANGES[era]
            if not (lo <= year <= hi):
                print(f"  ✗ {loc} - year {year} outside era '{era}' range [{lo}, {hi}]")
                errors += 1

        if not isinstance(ydisp, str) or not ydisp.strip():
            print(f"  ✗ {loc} - empty year_display")
            errors += 1
        else:
            if ENGLISH_DECIMAL_RE.search(ydisp):
                print(f"  ✗ {loc} - English decimal point in Italian year_display: '{ydisp}' (use comma)")
                errors += 1
            if isinstance(year, int) and year > 0 and ("a.c." in ydisp.lower() or "anni fa" in ydisp.lower()):
                print(f"  ✗ {loc} - positive year {year} contradicts year_display '{ydisp}'")
                errors += 1
            if isinstance(year, int) and -15000 <= year < 0 and "anni fa" in ydisp.lower():
                # Guard against confusing '10.000 a.C.' with '10.000 anni fa'
                m = re.search(r"(\d[\d.]*)\s*anni fa", ydisp.lower())
                if m:
                    approx_bp = int(m.group(1).replace(".", ""))
                    if abs(abs(year) - approx_bp) < 500:
                        print(f"  ✗ {loc} - year={year} (BCE) written as '{ydisp}' (confuses a.C. with anni fa)")
                        errors += 1

        # Text typography & slop checks across string fields
        for text_field in ("concept", "question", "answer", "year_display", "author", "source_work"):
            val = obj.get(text_field)
            if val is None:
                continue
            if not isinstance(val, str):
                print(f"  ✗ {loc} - field '{text_field}' must be string or null")
                errors += 1
                continue
            if val != val.strip() or "  " in val:
                print(f"  ✗ {loc} - leading/trailing or double spaces in '{text_field}'")
                errors += 1
            if any(d in val for d in DASH_CHARS):
                print(f"  ✗ {loc} - forbidden dash (em/en-dash) in '{text_field}'")
                errors += 1
            low = val.lower()
            for banned in BANNED_PHRASES:
                if banned in low:
                    print(f"  ✗ {loc} - banned phrase/calque '{banned}' in '{text_field}'")
                    errors += 1

        concept = obj["concept"]
        question = obj["question"]
        answer = obj["answer"]

        if isinstance(concept, str) and TEMPLATE_CONCEPT_RE.match(concept):
            print(f"  ✗ {loc} - templated concept '{concept}'")
            errors += 1

        # Question checks
        if isinstance(question, str):
            q_bytes = len(question.encode("utf-8"))
            if not (8 <= len(question) <= 160) or q_bytes > DNS_TXT_MAX_BYTES:
                print(f"  ✗ {loc} - question length invalid ({len(question)} chars, {q_bytes} bytes)")
                errors += 1
            if not question[0].isupper() or not question.endswith("?"):
                print(f"  ✗ {loc} - question must start uppercase and end with '?': '{question}'")
                errors += 1
            if CONTROL_OR_QUOTE_RE.search(question):
                print(f"  ✗ {loc} - control char, quote, or backslash in question")
                errors += 1

        # Answer DNS TXT RFC 1035 single character-string checks
        if isinstance(answer, str):
            a_bytes = len(answer.encode("utf-8"))
            if a_bytes > DNS_TXT_MAX_BYTES:
                print(f"  ✗ {loc} - answer exceeds DNS TXT 255-byte limit: {a_bytes} UTF-8 bytes ({len(answer)} chars)")
                errors += 1
            if a_bytes < DNS_TXT_MIN_BYTES:
                print(f"  ✗ {loc} - answer too short: {a_bytes} UTF-8 bytes (min {DNS_TXT_MIN_BYTES})")
                errors += 1
            if not answer or not answer[0].isupper() or not answer.endswith("."):
                print(f"  ✗ {loc} - answer must start uppercase and end with '.'")
                errors += 1
            if CONTROL_OR_QUOTE_RE.search(answer):
                print(f"  ✗ {loc} - control char, double quote, or backslash in answer")
                errors += 1

        # Tags & anchors
        tags = obj["tags"]
        tag_re = re.compile(r"^[a-z0-9_àèéìòù]+$")
        if not isinstance(tags, list) or not (1 <= len(tags) <= 6) or not all(isinstance(t, str) and tag_re.match(t) for t in tags):
            print(f"  ✗ {loc} - tags must be 1..6 lowercase snake_case strings: {tags!r}")
            errors += 1
        if "anchors" in obj:
            if not isinstance(obj["anchors"], list) or not all(isinstance(a, str) and ANCHOR_RE.match(a) for a in obj["anchors"]):
                print(f"  ✗ {loc} - malformed anchors array")
                errors += 1

    return errors


def validate_uniqueness(defs):
    """Ensure id, slug, and normalized concept are globally unique."""
    errors = 0
    seen_ids = {}
    seen_slugs = {}
    seen_concepts = defaultdict(list)

    for fname, lineno, obj in defs:
        loc = f"{fname}:{lineno}"
        id_val = obj.get("id")
        if id_val:
            if id_val in seen_ids:
                print(f"  ✗ Duplicate id '{id_val}': {loc} vs {seen_ids[id_val]}")
                errors += 1
            else:
                seen_ids[id_val] = loc

        slug = obj.get("slug")
        if slug:
            if slug in seen_slugs:
                print(f"  ✗ Duplicate slug '{slug}': {loc} [{id_val}] vs {seen_slugs[slug]}")
                errors += 1
            else:
                seen_slugs[slug] = f"{loc} [{id_val}]"

        concept_raw = obj.get("concept") or obj.get("concept_it") or ""
        if concept_raw:
            seen_concepts[normalize_concept(concept_raw)].append(id_val or loc)

    for norm_c, ids in sorted(seen_concepts.items()):
        if len(ids) > 1:
            print(f"  ✗ Duplicate concept '{norm_c}': {', '.join(ids)}")
            errors += 1

    return errors


def validate_prerequisites(defs, context_defs=None):
    """Check that all prerequisites exist in global context and precede the dependent item."""
    errors = 0
    universe = context_defs if context_defs is not None else defs
    all_ids = {}
    id_year = {}
    for pos, (_, _, obj) in enumerate(universe):
        did = obj.get("id")
        if did:
            all_ids[did] = pos
            id_year[did] = obj.get("year", 0)

    target_set = {(f, l, o.get("id")) for f, l, o in defs}
    for pos, (fname, lineno, obj) in enumerate(universe):
        did = obj.get("id")
        if (fname, lineno, did) not in target_set:
            continue
        loc = f"{fname}:{lineno} [{did or '???'}]"
        prereqs = obj.get("prerequisites", [])
        if not isinstance(prereqs, list):
            print(f"  ✗ {loc} - prerequisites must be a list")
            errors += 1
            continue
        if len(prereqs) != len(set(prereqs)):
            print(f"  ✗ {loc} - duplicate IDs inside prerequisites: {prereqs}")
            errors += 1
        for prereq in prereqs:
            if prereq not in all_ids:
                print(f"  ✗ {loc} - prerequisite '{prereq}' does not exist")
                errors += 1
            elif all_ids[prereq] >= pos or id_year[prereq] > obj.get("year", 0):
                print(f"  ✗ {loc} - forward prerequisite reference to '{prereq}'")
                errors += 1

    return errors


def validate_chronological_order(defs):
    """Check strict ascending (year, id) order within each seed file."""
    errors = 0
    by_file = defaultdict(list)
    for fname, lineno, obj in defs:
        by_file[fname].append((lineno, obj))

    for fname, entries in by_file.items():
        prev_key = (-float("inf"), "")
        for lineno, obj in entries:
            key = (obj.get("year", 0), obj.get("id", ""))
            if key < prev_key:
                print(f"  ✗ {fname}:{lineno} [{obj.get('id')}] - sort order broken: {key} after {prev_key}")
                errors += 1
            prev_key = key

    return errors


def validate_not_retired(defs, retired_ids=None):
    """Ensure retired IDs never reappear as definitions or prerequisites."""
    errors = 0
    retired = retired_ids if retired_ids is not None else load_retired_ids()
    for fname, lineno, obj in defs:
        did = obj.get("id")
        if did in retired:
            print(f"  ✗ {fname}:{lineno} [{did}] - id is retired (see retired_ids.txt)")
            errors += 1
        for prereq in obj.get("prerequisites", []):
            if prereq in retired:
                print(f"  ✗ {fname}:{lineno} [{did}] - prerequisite '{prereq}' is retired")
                errors += 1
    return errors


def extract_content_tokens(text):
    """Extract normalized Italian content tokens (length >= 3, excluding stopwords)."""
    return {
        tok
        for tok in re.findall(r"[a-zàèéìòù0-9]+", text.lower())
        if len(tok) >= 3 and tok not in ITALIAN_STOPWORDS
    }


def validate_near_duplicates(defs, context_defs=None, threshold=NEAR_DUP_JACCARD_THRESHOLD):
    """Reject near-duplicate Italian answers across records using inverted-index Jaccard similarity."""
    errors = 0
    pool = context_defs if context_defs is not None else defs
    target_ids = {obj.get("id") for _, _, obj in defs}

    tokens_by_idx = []
    inverted = defaultdict(list)
    for idx, (fname, lineno, obj) in enumerate(pool):
        ans = obj.get("answer")
        toks = extract_content_tokens(ans) if isinstance(ans, str) else set()
        tokens_by_idx.append((fname, lineno, obj.get("id", "???"), toks))
        for tok in toks:
            inverted[tok].append(idx)

    reported = set()
    for idx, (fname, lineno, did, toks) in enumerate(tokens_by_idx):
        if did not in target_ids or len(toks) < NEAR_DUP_MIN_SHARED:
            continue
        shared_counts = defaultdict(int)
        for tok in toks:
            for other_idx in inverted[tok]:
                if other_idx != idx:
                    shared_counts[other_idx] += 1
        for other_idx, inter in shared_counts.items():
            if inter < NEAR_DUP_MIN_SHARED:
                continue
            pair = (min(idx, other_idx), max(idx, other_idx))
            if pair in reported:
                continue
            other_toks = tokens_by_idx[other_idx][3]
            union = len(toks) + len(other_toks) - inter
            jaccard = inter / union if union else 0.0
            if jaccard >= threshold:
                reported.add(pair)
                other_id = tokens_by_idx[other_idx][2]
                print(
                    f"  ✗ {fname}:{lineno} [{did}] - near-duplicate answer with '{other_id}' "
                    f"(Jaccard={jaccard:.3f} >= {threshold:.2f}, shared={inter})"
                )
                errors += 1
    return errors


def validate_definitions(defs, context_defs=None, retired_ids=None):
    """Run all validation checks on in-memory records and return error count."""
    errors = 0
    errors += validate_record_schema_and_dns(defs)
    errors += validate_uniqueness(defs)
    errors += validate_near_duplicates(defs, context_defs=context_defs)
    errors += validate_prerequisites(defs, context_defs=context_defs)
    errors += validate_chronological_order(defs)
    errors += validate_not_retired(defs, retired_ids=retired_ids)
    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate Small Worlds Italian Q&A DNS dataset.")
    parser.add_argument(
        "--file",
        action="append",
        dest="files",
        help="Validate specific seed file(s) while using earlier seeds for DAG context.",
    )
    args = parser.parse_args()

    print("=" * 64)
    print("Small Worlds - Validation (v1.0 Italian Q&A + DNS TXT <=255B)")
    print("=" * 64)

    all_defs, json_errors = load_seed_files()
    if args.files:
        target_paths = [Path(p).resolve() for p in args.files]
        target_names = {p.name for p in target_paths}
        defs = [entry for entry in all_defs if entry[0] in target_names]
        if not defs:
            defs, extra_err = load_seed_files(target_paths)
            json_errors += extra_err
            context_defs = defs
        else:
            context_defs = all_defs
    else:
        defs = all_defs
        context_defs = all_defs

    if not defs:
        print("\n✗ No definitions found to validate.")
        sys.exit(1)

    file_count = len({f for f, _, _ in defs})
    print(f"\nLoaded {len(defs)} target definitions across {file_count} file(s)\n")

    total_errors = json_errors
    print("▸ Checking schema, Italian typography & DNS TXT <=255 UTF-8 byte cap...")
    total_errors += validate_record_schema_and_dns(defs)

    print("▸ Checking ID, DNS slug & concept uniqueness...")
    total_errors += validate_uniqueness(defs)

    print("▸ Checking near-duplicate answers (content-token Jaccard)...")
    total_errors += validate_near_duplicates(defs, context_defs=context_defs)

    print("▸ Checking prerequisite DAG...")
    total_errors += validate_prerequisites(defs, context_defs=context_defs)

    print("▸ Checking chronological (year, id) sort order...")
    total_errors += validate_chronological_order(defs)

    print("▸ Checking retired IDs...")
    total_errors += validate_not_retired(defs)

    migrated_answers = [len(o["answer"].encode("utf-8")) for _, _, o in defs if isinstance(o.get("answer"), str)]
    if migrated_answers:
        print(
            f"\n  DNS TXT UTF-8 bytes: min={min(migrated_answers)}B, "
            f"median={sorted(migrated_answers)[len(migrated_answers)//2]}B, "
            f"max={max(migrated_answers)}B (limit {DNS_TXT_MAX_BYTES}B)"
        )

    print()
    if total_errors == 0:
        print(f"✓ All {len(defs)} definitions passed validation with 0 errors.")
        sys.exit(0)
    else:
        print(f"✗ {total_errors} error(s) found across {len(defs)} definitions.")
        sys.exit(1)


if __name__ == "__main__":
    main()
