"""Dutch proverb lexicon and proverb rewriting."""
import logging as _logging

# torch logs "triton not found; flop counting will not work for triton kernels" on import when
# triton is missing (always on Windows). Flop counting is not used here, so only errors are shown.
_logging.getLogger("torch.utils.flop_counter").setLevel(_logging.ERROR)
