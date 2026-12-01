"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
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

moved_module(
    __name__,
    {"supervision.detection.inference.vlm": __all__},
)
