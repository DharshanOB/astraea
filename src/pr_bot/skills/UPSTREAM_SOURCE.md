# Bundled Reviewer Skills

Synced from [https://github.com/frappe/skills](https://github.com/frappe/skills) at commit `d213dce39942c969293e9fe7feb96ab33cbba25c`.

## Included Reviewer Skills

- `code-style/`: General code modularity, readability, function/file sizing, and commenting rules.
- `ship-it-review/`: General `correctness.md`, `taste.md`, and `verdict.md` review checklists from `skills/ship-it/review/`.
- `frappe-code-review/`: Core Frappe engineering review checklist covering correctness, security, performance, concurrency, maintainability, API compatibility, and testing.
- `frappe-app-dev/`: Frappe application rules (`## Code` and `## Tests` sections applied automatically on Frappe reviews).
- `deep-app-audit/`: Static quality rules (`A01`–`A41`, `B01`–`B20`, `checks/`, `mechanisms/`) and security scopes (`A`–`L`, `checks/`, `_framework-guards.md`, `_conventions.md`).
- `ui-design/`: Visual hierarchy, typography, color, layout mechanics, and UI review checklist (activated when UI/frontend files are touched).
- `anti-ai-slop-uiux/`: Anti-slop UI/UX and frontend code-pattern rules (`SKILL.md`, `references/slop-uiux-patterns.md`, `references/slop-code-patterns.md`; activated when UI/frontend files are touched).
- `security-audit/`: Source-first multi-language security review guides (`ATTACK-CLASSES.md`, `WEB-PROTOCOL-AND-AUTH.md`, `MEMORY-SAFETY-AND-BINARY.md`, `CLIENT-SIDE.md`, `CLOUD-AND-DEPLOYMENT.md`, `DATA-ISOLATION-AND-LIFECYCLE.md`, `DESKTOP-MOBILE-AND-LOCAL-IPC.md`, `PROTOCOLS-RPC-AND-MESSAGING.md`, `RESOURCE-EXHAUSTION-AND-AVAILABILITY.md`, `SUPPLY-CHAIN-AND-RELEASE.md`, `AI-AND-LLM.md`, `RECONNAISSANCE.md`, `VALIDATION-AND-REPORTING.md`).
- `technical-writing/`: Simplified Technical English checklist (activated when documentation/Markdown files are touched).

## Excluded Non-Reviewer Skills

- `draft-security-advisory`, `fix-issue`, `guard-review`, `resolve-backport-conflicts`, `review-ui-states`, plus `deep-app-audit/{scripts,prompts,agents.example.json}` and `security-audit/{*.cjs,report-schema.json}` (interactive workflow harnesses, GHSA authoring, external MCP callers, or Playwright capture scripts outside Astraea's static/AI reviewer pipeline).
