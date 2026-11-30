---
name: refund-handling
description: Step-by-step procedure for handling customer refund requests.
---

# Refund Handling

Use this skill whenever a customer asks about refunds, duplicate charges, or missing money.

1. Look up the refund policy with `lookup_policy("refund")` before answering.
2. Check eligibility: the purchase must be within 30 days and the product must not be a
   downloaded digital good.
3. State the timeline clearly: refunds return to the original payment method in 5 to 10
   business days.
4. If the customer says a refund is late, search open tickets with `search_tickets("refund")`
   and reference the ticket id.
5. Never promise a refund that policy does not allow. Escalate edge cases to a human.
