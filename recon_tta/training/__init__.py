from .state import load_peft_state, save_peft_state


def __getattr__(name: str):
    if name == "adapt_sequence":
        from .optimize import adapt_sequence as _adapt_sequence

        return _adapt_sequence
    if name == "run_tta":
        from .trainer import run_tta as _run_tta

        return _run_tta
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["adapt_sequence", "load_peft_state", "run_tta", "save_peft_state"]
