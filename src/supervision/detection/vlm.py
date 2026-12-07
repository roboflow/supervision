"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.inference.vlm import (
    ALLOWED_ARGUMENTS,
    REQUIRED_ARGUMENTS,
    RESULT_TYPES,
    SUPPORTED_TASKS_FLORENCE_2,
    VLM,
    from_deepseek_vl_2,
    from_florence_2,
    from_google_gemini_2_0,
    from_google_gemini_2_5,
    from_google_gemini_3_5,
    from_google_gemini_3_6,
    from_google_gemini_3_7,
    from_kosmos_2,
    from_moondream,
    from_paligemma,
    from_qwen_2_5_vl,
    from_qwen_3_vl,
    recover_truncated_qwen_2_5_vl_response,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "ALLOWED_ARGUMENTS",
    "REQUIRED_ARGUMENTS",
    "RESULT_TYPES",
    "SUPPORTED_TASKS_FLORENCE_2",
    "VLM",
    "from_deepseek_vl_2",
    "from_florence_2",
    "from_google_gemini_2_0",
    "from_google_gemini_2_5",
    "from_google_gemini_3_5",
    "from_google_gemini_3_6",
    "from_google_gemini_3_7",
    "from_kosmos_2",
    "from_moondream",
    "from_paligemma",
    "from_qwen_2_5_vl",
    "from_qwen_3_vl",
    "recover_truncated_qwen_2_5_vl_response",
]

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from "
        "`supervision.detection.inference.vlm` instead."
    ),
)
