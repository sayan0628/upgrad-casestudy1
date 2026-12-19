---
doc_id: TKT-T11
doc_type: ticket
product: NW-S50
version: v3.1
published_date: 2025-05-15
access_tier: public
topic_key: s50-e5010-disk
status: resolved
title: Error E-5010: disk degraded
risk: high
---

# Ticket TKT-T11
Product: Northwind S50 NAS | Firmware: v3.1 | Status: Resolved

Customer: nas shows e5010 disk degraded, one drive amber, is my data gone

Root cause: SMART reports that a drive has reallocated sectors above the warning limit.

Resolution: Customer backed up, replaced the flagged drive, and the array rebuilt without loss.
