# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `util/log.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from contextlib import contextmanager
from typing import Literal

logger = logging.getLogger(__name__)










@contextmanager
def add_exception_context_msg(
    prefix: str = "",
    postfix: str = "",
    unparseable_exception_throw: Literal["throw", "warn", "ignore"] = "throw",
):
    try:
        yield
    except Exception as e:
        is_arg_msg = (
            isinstance(e.args, tuple) and len(e.args) > 0 and isinstance(e.args[0], str)
        )

        orig_msg = e.args[0] if is_arg_msg else f"{type(e).__name__}: {str(e)}"

        msg = orig_msg
        if prefix:
            msg = f"{prefix} {msg}"
        if postfix and not msg.endswith(postfix):
            msg = f"{msg} {postfix}"

        if is_arg_msg:
            e.args = (msg, *e.args[1:])
            raise e from e
        else:
            raise ValueError(msg) from e
