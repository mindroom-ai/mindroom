"""Size budgets shared by inline worker media and files."""

__all__ = ["MAX_MEDIA_BYTES", "MAX_MEDIA_COUNT", "MAX_TOTAL_MEDIA_BYTES"]

MAX_MEDIA_COUNT = 8
MAX_MEDIA_BYTES = 10 * 1024 * 1024
MAX_TOTAL_MEDIA_BYTES = 20 * 1024 * 1024
