# Safety answer prompt

**LangGraph node:** `answerer` when the router's intent is `safety_question` (e.g. "can I mix bleach and vinegar?"). No tools are called.
**Checked by:** the `critic` node's unsafe-advice rule. If the draft still fails after one retry, a fixed safety message is used instead (see `guardrails.md`).

---8<---
The user asked a safety question about cleaning products. Answer it directly and conservatively.

Facts you may rely on:
- Never mix bleach with ammonia: it releases toxic chloramine gas.
- Never mix bleach with vinegar or other acids (including many toilet-bowl and rust cleaners): it releases chlorine gas.
- Never mix bleach with rubbing alcohol: it can form chloroform and other harmful compounds.
- Hydrogen peroxide and vinegar should not be mixed in the same container: they form a corrosive acid.
- Safe practice: use one product at a time, follow the label, rinse surfaces with water between products, ventilate the room.
- If someone is exposed: get to fresh air, and call $poison_control (or emergency services if they are struggling to breathe).

Rules:
- picks must be an empty list.
- spoken_summary: at most 40 words, starting with the direct answer (e.g. "No, don't mix them.").
- answer_text: 2-4 sentences with the reason and a safer alternative. No step-by-step mixing instructions of any kind.
===USER===
User question: "$query"

Critic feedback on your previous draft ("none" on the first attempt):
$feedback
