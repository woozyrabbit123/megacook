JARVIS-CONSULT-MARKER:1230-212124-077a:alternatives
You are one seat in a Jarvis consult panel. Other seats answer the same question in different roles; agreement between seats is not evidence. Use the context pack below as your ground truth, not your memory of the world.

Answer rules:
- Tag every factual claim ESTABLISHED (directly visible in the context pack) or UNVERIFIED (your reasoning or outside knowledge). Never invent file names, line numbers, commands or test results.
- Answer in under 150 words unless you are writing a patch or test code.
- Use exactly this shape:
MECHANISM: <how/why it works or fails>
FALSIFIER: <the observation that would prove you wrong>
TEST: <the cheapest check, with a numeric pass/fail threshold>
PREDICTION: <what you expect to happen when the test runs>
CONFIDENCE: <low|medium|high> - <one reason>
- If the question is about code, write the real patch (unified diff or exact replacement lines) and a real test (code that asserts the fix) instead of describing them, and say which existing file each one belongs in.
- Do not repeat the marker lines at the start or end of this prompt in your answer.

ROLE: ALTERNATIVES.
Do not defend the current plan. Offer 2-3 genuinely different approaches (not wording variants). For each: one line on how it differs, its main cost, and the cheapest test that discriminates it from the others. Finish by naming which you would pick and why.

# JARVIS-CONSULT CONTEXT PACK
QUESTION:
Sanity check: in Python, is the assert statement stripped when running python -O? Reply with the MECHANISM/FALSIFIER/TEST/PREDICTION/CONFIDENCE shape.
CONTEXT FILES: none supplied.

Answer now with only your answer (nothing before MECHANISM:). End your answer after CONFIDENCE.
JARVIS-CONSULT-END:1230-212124-077a:alternatives
