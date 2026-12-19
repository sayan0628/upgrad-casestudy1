---
doc_id: TKT-T32
doc_type: ticket
product: NW-CLOUD
version: v5.2
published_date: 2025-08-07
access_tier: public
topic_key: cloud-offline-status
status: resolved
title: Device shows offline
risk: low
---

# Ticket TKT-T32
Product: Northwind Cloud Dashboard | Firmware: v5.2 | Status: Resolved

Customer: dashboard shows my router as offline but it works fine

Root cause: An outbound heartbeat is blocked by a firewall rule.

Resolution: Allowed outbound port 443 for the heartbeat. Status returned to online.
