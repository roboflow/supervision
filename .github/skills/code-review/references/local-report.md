# Local review report

Use this format for a full written report (local Claude, Codex, or human review). GitHub Copilot renders its own header, overview, and comment format, and its documentation lists formatting, emoji, and overview changes as unsupported in custom instructions, so an inline Copilot review applies the rules in [SKILL.md](../SKILL.md), not this format.

Give, in this order:

1. `Reviewed commit: <sha or unavailable>`.
2. One recommendation, chosen by the Recommendation rule in [SKILL.md](../SKILL.md), written exactly once with its emoji and label: 🟠 **Changes recommended** or 🟢 **Approval recommended**.
3. The findings: Must fix findings first, then Suggestions; within each group order by file path, then line. Put each in an inline comment where supported, otherwise give a precise file and line reference.
4. Any limitation, such as a file you could not read.
