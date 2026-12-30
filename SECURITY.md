# Security policy

## Supported versions

The latest released `2.0.x` line receives security fixes. Older releases are
supported on a best-effort basis.

## Reporting a vulnerability

Please report suspected vulnerabilities privately to **hello@empero.org**
(or through a private security advisory on the repository) rather than opening
a public issue. Include the version, a short description, and the smallest
reproduction you can share. We aim to acknowledge within 3 working days and to
ship a fix or mitigation within 14 days for confirmed issues.

## What Brewery touches

- **Credentials**: the guiding-AI API key and Hugging Face token are stored
  locally under the user's config directory (readable only by the user). The
  Hugging Face token is only sent to a remote worker when a job needs it.
- **Remote execution**: SSH commands are parsed with an allow-list; secrets are
  redacted from error output.
- **Model code**: `trust_remote_code` is profile-declared and acknowledged once,
  never implicit.
- **Rented compute**: `brewery rent` enforces a spending cap and is
  confirmation-gated; the cap is settled on `brewery status`, `brewery rent`
  and job launch.

If you find a path where a secret leaks into logs, chat, a model card, or a
remote command, please treat it as a security report.
