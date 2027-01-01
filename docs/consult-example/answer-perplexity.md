MECHANISM: Running python -O sets __debug__ to False, and the compiler omits assert statements entirely, so they do not execute or raise (UNVERIFIED — standard Python behavior, absent from the context pack).
FALSIFIER: If python -O -c "assert False" exits nonzero with an AssertionError, the mechanism is wrong.
TEST: Run python -O -c "assert False; print('ok')" and check the exit code. Pass threshold: exit code 0 and stdout contains ok.
PREDICTION: The command exits 0 and prints ok, because the assert is stripped.
CONFIDENCE: high - this is long-documented CPython behavior tied to the -O optimization flag.
Run the test and check the result
Propose a falsifier for an edge case
Challenge the confidence score
Check behavior with custom exception classes
