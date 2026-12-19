---
doc_id: WIKI-T33
doc_type: wiki
product: NW-CLOUD
version: n/a
published_date: 2025-02-13
access_tier: public
topic_key: cloud-api-rate-limit
status: current
title: Why does the Cloud API return HTTP 429?
risk: low
---

# Why does the Cloud API return HTTP 429?

## Symptoms
my script gets too many requests errors from the cloud service

## Cause
The API rate limit was exceeded.

## Fix
1. Wait for the Retry-After period.
2. Batch requests where possible.
3. Ask for a higher limit on the Business plan.

## Notes
See the product manual for the full procedure.
