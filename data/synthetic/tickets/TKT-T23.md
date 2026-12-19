---
doc_id: TKT-T23
doc_type: ticket
product: NW-APP
version: v4.2
published_date: 2025-07-02
access_tier: public
topic_key: app-e7100-token
status: resolved
title: Error E-7100: sign-in token expired
risk: low
---

# Ticket TKT-T23
Product: Northwind Companion App | Firmware: v4.2 | Status: Resolved

Customer: app says 7100 token expired every morning, reinstall didnt help

Root cause: The stored sign-in token expired, or the device clock is wrong.

Resolution: Phone clock was 3 days off. Enabled automatic time and the token refreshed.
