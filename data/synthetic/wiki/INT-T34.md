---
doc_id: INT-T34
doc_type: wiki
product: NW-R200
version: n/a
published_date: 2025-02-18
access_tier: internal
topic_key: int-e9000-lockout
status: current
title: E-9000 firmware security lockout runbook
risk: high
---

# E-9000 firmware security lockout runbook

## Symptoms
internal runbook for the E-9000 lockout

## Cause
The device refused firmware after repeated failed signature checks.

## Fix
1. Verify the case in the internal console.
2. Request a service token from Tier 3.
3. Apply the token through the serial console only.

## Notes
Internal use only. Never share tokens with customers.
