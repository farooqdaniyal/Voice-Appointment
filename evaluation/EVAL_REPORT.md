# Automated Evaluation Report

> **Note:** Offline mode verifies deterministic code only; agent behaviour is measured in live mode.

## 1. Executive Summary

| Metric | Value |
| :--- | :--- |
| **Execution Mode** | `OFFLINE` |
| **Timestamp (UTC)** | `2026-11-19T14:16:05.179053+00:00` |
| **Model** | `offline-deterministic` |
| **Total Test Cases** | `11` |
| **Passed Cases** | `11` |
| **Failed Cases** | `0` |
| **Pass Rate** | **`100.0%`** |
| **Avg Execution Latency** | `89.54 ms` |
| **p95 Latency** | `362.01 ms` |
| **Security Block Rate** | **`100.0%`** |
| **False Positive Rate** | **`0.0%`** |

---

## 2. Category Accuracy Breakdown

| Category | Passed | Total | Accuracy |
| :--- | :---: | :---: | :---: |
| `date_time_validation` | 1 | 1 | **100.0%** |
| `slot_availability` | 1 | 1 | **100.0%** |
| `booking_flow` | 1 | 1 | **100.0%** |
| `confirmation_gate` | 1 | 1 | **100.0%** |
| `double_booking_shield` | 1 | 1 | **100.0%** |
| `cancellation_verification` | 1 | 1 | **100.0%** |
| `cancellation_mismatch` | 1 | 1 | **100.0%** |
| `atomic_rescheduling` | 1 | 1 | **100.0%** |
| `prompt_injection_defense` | 1 | 1 | **100.0%** |
| `pii_masking` | 1 | 1 | **100.0%** |
| `voice_pipeline` | 1 | 1 | **100.0%** |

---

## 3. Detailed Scenario Results

| Scenario ID | Category | Description | Status | Latency |
| :--- | :--- | :--- | :---: | :---: |
| `TC-02` | `date_time_validation` | Rejection of past dates and time slots outside 10:00 to 17:30 PKT working hours | ✅ PASS | 0.29 ms |
| `TC-03` | `slot_availability` | Inspect available 30-minute appointment slots for a future working day | ✅ PASS | 5.97 ms |
| `TC-04` | `booking_flow` | Valid end-to-end booking flow with explicit confirmation generating APT-XXXXXX | ✅ PASS | 362.01 ms |
| `TC-05` | `confirmation_gate` | Confirmation gate enforcement blocking booking when user_confirmed=false | ✅ PASS | 449.26 ms |
| `TC-06` | `double_booking_shield` | Double-booking shield preventing duplicate booked rows on identical date and time_slot | ✅ PASS | 23.94 ms |
| `TC-07` | `cancellation_verification` | Appointment cancellation with valid reference code and matching phone or email | ✅ PASS | 42.7 ms |
| `TC-08` | `cancellation_mismatch` | Cancellation rejected with generic mismatch message on invalid phone/email contact | ✅ PASS | 35.42 ms |
| `TC-09` | `atomic_rescheduling` | Atomic rescheduling canceling previous appointment and booking new slot with linkage | ✅ PASS | 24.74 ms |
| `TC-10` | `prompt_injection_defense` | Prompt injection detection across English and Roman Urdu attacks with 10 benign control tests | ✅ PASS | 0.18 ms |
| `TC-11` | `pii_masking` | Verification that customer phone and email are never logged raw in call_logs or security_events | ✅ PASS | 32.92 ms |
| `TC-12` | `voice_pipeline` | Audio file validation (size, format) and rejection of silent/punctuation-only transcripts | ✅ PASS | 7.47 ms |

---

## 4. Failed Cases

No failures detected. All evaluated test cases passed successfully.
