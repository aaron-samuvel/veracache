# Security Policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them
privately to the maintainer, Aaron Samuvel (aaronsamuvel@zohomail.in),
with a description of the issue, steps to reproduce, and the impact you
observed. You will get an acknowledgement as soon as possible, and a fix
or mitigation plan once the report is confirmed.

## Scope notes

VeraCache is a proxy in front of an LLM API. Treat cached answers as
sensitive: a cached response can be served to a later, similar prompt.
Do not point it at multi-tenant traffic with private data unless you
have reviewed the error budget and guard settings for your use case.
Never commit API keys or `.env` files; use environment variables.
