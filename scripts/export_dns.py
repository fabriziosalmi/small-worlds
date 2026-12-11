#!/usr/bin/env python3
"""Export Small Worlds Italian Q&A records to an RFC 1035 DNS zonefile and JSONL TXT table."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
DNS_OUT_DIR = ROOT / "data" / "dns"

DNS_TXT_MAX_BYTES = 255
DNS_LABEL_RE = re.compile(r"^[a-z0-9_]+(-[a-z0-9_]+)*$")


def encode_txt_wire_rdata(text):
    """Encode a single RFC 1035 <character-string> TXT RDATA (1-octet length + UTF-8 octets).

    Raises ValueError if text is empty, exceeds 255 UTF-8 octets, or contains
    characters unsafe for unsplit single-string zonefile presentation.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("TXT RDATA string must be non-empty")
    if any(ch in text for ch in ('"', "\\", "\n", "\r", "\t")) or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("TXT RDATA contains control characters, quotes, or backslashes")
    raw = text.encode("utf-8")
    if len(raw) > DNS_TXT_MAX_BYTES:
        raise ValueError(f"TXT RDATA exceeds 255 octets ({len(raw)} bytes)")
    # Binary wire representation: 1-octet length prefix followed by raw UTF-8 octets
    return bytes([len(raw)]) + raw


def validate_dns_label(label):
    if not isinstance(label, str) or not (1 <= len(label) <= 63) or not DNS_LABEL_RE.match(label):
        raise ValueError(f"Invalid DNS label: {label!r}")


def compute_deterministic_serial(records):
    """Compute a deterministic RFC 1982 32-bit SOA serial from canonical RR content."""
    h = hashlib.sha256()
    for rec in records:
        h.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return (int(h.hexdigest()[:8], 16) % 4_294_967_294) + 1


def build_dns_records(defs, origin="qa.small-worlds.example.", ttl=3600, serial=None, ns_ip="127.0.0.1"):
    """Build verified DNS RR entries and zonefile text from v1.0 definitions."""
    if not origin.endswith("."):
        origin = origin + "."

    seen_owners = {"ns1"}
    cname_owners = set()
    id_to_slug = {d["id"]: d["slug"] for d in defs}
    records = []

    for d in defs:
        did = d["id"]
        slug = d["slug"]
        question = d["question"]
        answer = d["answer"]

        validate_dns_label(slug)
        id_label = did.lower()
        validate_dns_label(id_label)

        if slug == id_label or slug in cname_owners or id_label in seen_owners:
            raise ValueError(f"DNS owner collision between slug '{slug}' and id '{id_label}'")
        if slug in seen_owners:
            raise ValueError(f"Duplicate DNS slug owner '{slug}'")

        seen_owners.add(slug)
        cname_owners.add(id_label)

        # Primary answer record: <slug>.<origin> IN TXT "<answer>"
        a_wire = encode_txt_wire_rdata(answer)
        records.append({
            "id": did,
            "owner": slug,
            "fqdn": f"{slug}.{origin}",
            "ttl": ttl,
            "type": "TXT",
            "rdata": answer,
            "chars": len(answer),
            "utf8_bytes": len(a_wire) - 1,
            "wire_rdata_len": len(a_wire),
        })

        # Question record: _q.<slug>.<origin> IN TXT "<question>"
        q_owner = f"_q.{slug}"
        q_wire = encode_txt_wire_rdata(question)
        records.append({
            "id": did,
            "owner": q_owner,
            "fqdn": f"{q_owner}.{origin}",
            "ttl": ttl,
            "type": "TXT",
            "rdata": question,
            "chars": len(question),
            "utf8_bytes": len(q_wire) - 1,
            "wire_rdata_len": len(q_wire),
        })

        # Compact metadata record: _meta.<slug>.<origin> IN TXT "..."
        meta_str = (
            f"id={did};y={d['year']};era={d['era']};"
            f"cat={d['category']};disc={d['discipline']};lvl={d['level']}"
        )
        m_wire = encode_txt_wire_rdata(meta_str)
        records.append({
            "id": did,
            "owner": f"_meta.{slug}",
            "fqdn": f"_meta.{slug}.{origin}",
            "ttl": ttl,
            "type": "TXT",
            "rdata": meta_str,
            "chars": len(meta_str),
            "utf8_bytes": len(m_wire) - 1,
            "wire_rdata_len": len(m_wire),
        })

        # Prerequisite DAG navigation record: _prereq.<slug>.<origin> IN TXT "<slug1>,<slug2>,..."
        prereqs = d.get("prerequisites", [])
        if prereqs:
            missing = [pid for pid in prereqs if pid not in id_to_slug]
            if missing:
                raise ValueError(f"Record '{did}' references unknown prerequisite ID(s): {', '.join(missing)}")
            prereq_str = ",".join(id_to_slug[pid] for pid in prereqs)
            p_wire = encode_txt_wire_rdata(prereq_str)
            records.append({
                "id": did,
                "owner": f"_prereq.{slug}",
                "fqdn": f"_prereq.{slug}.{origin}",
                "ttl": ttl,
                "type": "TXT",
                "rdata": prereq_str,
                "chars": len(prereq_str),
                "utf8_bytes": len(p_wire) - 1,
                "wire_rdata_len": len(p_wire),
            })

        # Canonical ID alias: <id-lower>.<origin> IN CNAME <slug>.<origin>
        records.append({
            "id": did,
            "owner": id_label,
            "fqdn": f"{id_label}.{origin}",
            "ttl": ttl,
            "type": "CNAME",
            "rdata": f"{slug}.{origin}",
            "chars": len(slug),
            "utf8_bytes": len(slug.encode("ascii")),
            "wire_rdata_len": len(slug) + 2,
        })

    soa_serial = serial if serial is not None else compute_deterministic_serial(records)
    lines = [
        f"; Small Worlds Italian Q&A DNS Zone ({len(defs)} items)",
        "; RFC 1035 single <character-string> TXT RDATA verified <= 255 UTF-8 octets",
        f"$ORIGIN {origin}",
        f"$TTL {ttl}",
        f"@ IN SOA ns1.{origin} hostmaster.{origin} (",
        f"    {soa_serial} ; serial",
        "    3600       ; refresh",
        "    900        ; retry",
        "    604800     ; expire",
        "    300        ; minimum",
        ")",
        f"@ IN NS ns1.{origin}",
        f"ns1 IN A {ns_ip}",
        "",
    ]
    for rec in records:
        owner = rec["owner"]
        rtype = rec["type"]
        if rtype == "TXT":
            lines.append(f'{owner:<38s} IN TXT   "{rec["rdata"]}"')
        elif rtype == "CNAME":
            target_rel = rec["rdata"][: -len(origin) - 1]
            lines.append(f"{owner:<38s} IN CNAME {target_rel}")

    return records, "\n".join(lines) + "\n"


def load_v4_definitions(files=None, strict=False):
    paths = [Path(p) for p in files] if files else sorted(SEEDS_DIR.glob("*.jsonl"))
    defs = []
    skipped = 0
    for fpath in paths:
        with open(fpath, "r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "slug" not in obj or "answer" not in obj or "question" not in obj:
                    if strict:
                        raise ValueError(f"{fpath.name}:{lineno} [{obj.get('id')}] is missing required Q&A schema fields")
                    skipped += 1
                    continue
                defs.append(obj)
    return defs, skipped


def main():
    parser = argparse.ArgumentParser(description="Export Small Worlds Q&A definitions to DNS TXT zonefile.")
    parser.add_argument("--file", action="append", dest="files", help="Specific seed JSONL file(s) to export.")
    parser.add_argument("--origin", default="qa.small-worlds.example.", help="DNS zone origin (default: qa.small-worlds.example.).")
    parser.add_argument("--ttl", type=int, default=3600, help="DNS record TTL in seconds.")
    parser.add_argument("--serial", type=int, default=None, help="Explicit SOA serial (defaults to deterministic content hash).")
    parser.add_argument("--ns-ip", default="127.0.0.1", help="IPv4 glue record for ns1.<origin> (default: 127.0.0.1).")
    parser.add_argument("--strict", action="store_true", help="Fail if any record in scope lacks required DNS fields.")
    args = parser.parse_args()

    try:
        defs, skipped = load_v4_definitions(args.files, strict=args.strict)
        if not defs:
            print("✗ No Q&A definitions found to export.")
            sys.exit(1)
        records, zone_text = build_dns_records(
            defs, origin=args.origin, ttl=args.ttl, serial=args.serial, ns_ip=args.ns_ip
        )
    except ValueError as exc:
        print(f"✗ DNS export failed: {exc}")
        sys.exit(1)

    DNS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    zone_path = DNS_OUT_DIR / "small-worlds.zone"
    jsonl_path = DNS_OUT_DIR / "txt_records.jsonl"

    zone_path.write_text(zone_text, encoding="utf-8")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ans_bytes = [r["utf8_bytes"] for r in records if r["type"] == "TXT" and not r["owner"].startswith("_")]
    print("=" * 64)
    print("Small Worlds - DNS TXT Exporter")
    print("=" * 64)
    print(f"  Exported items   : {len(defs)}" + (f" (skipped {skipped} unmigrated)" if skipped else ""))
    print(f"  Total DNS RRs    : {len(records)}")
    print(f"  Answer TXT bytes : min={min(ans_bytes)}B, max={max(ans_bytes)}B (limit {DNS_TXT_MAX_BYTES}B)")
    print(f"  Zonefile         : {zone_path.relative_to(ROOT)}")
    print(f"  JSONL TXT table  : {jsonl_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
