---
doc_id: MAN-T11
doc_type: manual
product: NW-S50
version: v3.1
published_date: 2024-10-04
access_tier: public
topic_key: s50-e5010-disk
status: current
title: Error E-5010: disk degraded
risk: high
---

# Error E-5010: disk degraded — User Manual

## Overview
SMART reports that a drive has reallocated sectors above the warning limit.

## Procedure
1. Open Storage Manager and confirm which drive is flagged.
2. Back up all volumes to an external device or to the cloud.
3. Replace the flagged drive with the same capacity model (NW-S50-4TB recommended).

## Warnings
Replacing a drive while the array is rebuilding can cause data loss. Back up first.

## Specifications
Model: Northwind S50 NAS · Firmware: v3.1 · Published: 2024-10-04
Error code E-5010: SMART reports that a drive has reallocated sectors above the warning limit.
