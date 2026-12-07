"""A deterministic stand-in for a model, for running the whole harness offline."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from fakes import ScriptedCaller, outcome

from judge.callers import Caller


def scripted_factory(
    *, error_every: int | None = 11, salt: str = ""
) -> Callable[[str, str], Caller]:
    """Factory(model, transport) -> a Caller whose answers depend only on its input.

    The same prompt always gets the same outcome, including latency and token counts, so a
    recorded run and its replay can be compared byte for byte. `error_every=None` removes the
    occasional unparseable reply.
    """

    def make(model: str, transport: str) -> Caller:
        def answer(version: str, text: str):
            d = int(hashlib.sha256(f"{salt}|{model}|{version}|{text}".encode()).hexdigest(), 16)
            usage = {
                "latency_s": 0.2 + (d % 17) / 10,
                "input_tokens": 300 + d % 41,
                "output_tokens": 12 + d % 9,
            }
            if error_every and d % error_every == 0:
                return outcome(None, None, **usage)
            return outcome(d % 5 < 2, 0.5 + (d // 7 % 50) / 100, **usage)

        return ScriptedCaller(fn=answer, model=model, transport=transport)

    return make
