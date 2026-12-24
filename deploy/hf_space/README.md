---
title: ZERON — Autonomous AI SRE
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Multi-agent AI SRE war room with chaos injection & self-healing
---

# ZERON — Autonomous Multi-Agent AI SRE

Live demo of [ZERON](https://github.com/raagul-vc/zeron): inject a chaos fault, watch the agents
localise the culprit commit via AST + GraphRAG, pass the adversarial critic, and self-heal after
human approval.

- War-Room UI: `/`
- Swagger API docs: `/docs`
- Health: `/api/health`

Runs in deterministic offline mode ($0, no API keys). State resets when the Space restarts.
