---
name: web-research
description: Structured workflow for researching a topic on the web with citations.
---

# Web research workflow

1. Break the question into 2-4 focused search queries.
2. Call `web_search` for each query (parallel calls are fine when independent).
3. Pick the 1-3 most authoritative results and call `web_fetch` on them.
4. Cross-check claims across sources. Do not state uncertain facts as certain.
5. Write a concise answer that includes the exact URLs you used as citations.
6. If sources conflict, say so explicitly and explain which you trust and why.

Never fabricate URLs, publication dates, or quotes. If a fetch fails, say so.
