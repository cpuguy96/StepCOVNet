---
description: Mandatory same-turn steering capture on any user critique, correction, or terse mid-task pushback about agent behavior or process ("why do you...", "why did you...", "you missed...", "you should have...", "again you...", "don't...", "always...", "remember this"). Apply before replying or calling exit_plan_mode whenever the user questions or corrects how the agent acted.
trigger: model_decision
---

# Steering and pushback capture

- **Never dismiss terse behavioral pushback as a quick tactical follow-up:** Mid-task critiques like `"why do you give up after 1 attempt?"`, `"you missed X"`, or `"again you did Y"` are **steering corrections**, even when the user omits `"remember this"` or `"don't just say fair point"`.
- **Plan-Execute hand-off guard:** Before calling `exit_plan_mode` (or answering) on any turn where the user critiques agent process or behavior, open [agent-maintenance](../../.agents/skills/agent-maintenance/SKILL.md) and include Workflow A promotion (red/green local eval + smallest durable artifact + `JRN-…` receipt) in the plan alongside fixing the immediate task. Never hand off only the tactical fix, because the execution model cannot improvise past the plan.
- **Single enforcement home:** Keep the full Workflow A/C procedure strictly inside [agent-maintenance](../../.agents/skills/agent-maintenance/SKILL.md); do not duplicate runbooks here.
