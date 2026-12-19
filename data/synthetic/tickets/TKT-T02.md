---
doc_id: TKT-T02
doc_type: ticket
product: NW-R200
version: v2.3
published_date: 2025-04-09
access_tier: public
topic_key: r200-dhcp-e4022
status: resolved
title: Error E-4022: no DHCP lease
risk: low
---

# Ticket TKT-T02
Product: Northwind R200 Router | Firmware: v2.3 | Status: Resolved

Customer: got code 4022 on the router, cable is plugged in, isp says the line is fine

Root cause: The router did not receive a DHCP lease from the upstream device.

Resolution: Switched WAN mode to DHCP and renewed the lease. Error cleared.
