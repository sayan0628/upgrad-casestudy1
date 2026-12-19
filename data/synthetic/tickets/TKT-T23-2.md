---
doc_id: TKT-T23-2
doc_type: ticket
product: NW-APP
version: v4.2
published_date: 2025-09-01
access_tier: public
topic_key: app-e7100-token
status: resolved
title: Error E-7100: sign-in token expired
risk: low
---

# Ticket TKT-T23-2
Product: Northwind Companion App | Firmware: v4.2 | Status: Resolved

Customer: e7100 on the app every time the phone restarts

Root cause: The stored sign-in token expired, or the device clock is wrong.

Resolution: Phone clock was 3 days off. Enabled automatic time and the token refreshed.
