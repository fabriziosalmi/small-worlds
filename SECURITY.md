# Security Policy

## Scope

Small Worlds is a static dataset with Python validation/export scripts and a local CoreDNS demonstration configuration. Security reports are welcome for:

- DNS zonefile injection or malformed RFC 1035 wire encoding in `scripts/export_dns.py` or `data/dns/small-worlds.zone`
- Unsafe file handling, command execution, or dependency supply-chain issues in `scripts/` or `.github/workflows/`
- Misconfigurations in `dns/Corefile` or `dns/docker-compose.yml`

Factual errors, typos, or chronological disputes in dataset records are not security vulnerabilities; please report those using the Factual Error issue template.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories:

https://github.com/fabriziosalmi/small-worlds/security/advisories/new

Include reproduction steps, the affected file or commit, and the expected versus observed behavior. You can expect an acknowledgement within 7 days.
