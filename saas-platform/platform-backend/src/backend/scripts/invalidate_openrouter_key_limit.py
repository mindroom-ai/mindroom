"""Invalidate one cached OpenRouter limit after a confirmed out-of-band change."""

import argparse

from backend.deps import ensure_supabase
from backend.services.instances_data import update_instance

__all__ = ["main"]


def main(argv: list[str] | None = None) -> None:
    """Forget the cached limit and reset schedule without changing the key or its usage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id", type=int, help="Instance ID of the key with stale metadata")
    parser.add_argument("key_hash", help="Expected hash of the manually changed key")
    args = parser.parse_args(argv)
    updated = update_instance(
        ensure_supabase(),
        args.instance_id,
        {"openrouter_key_limit_usd": None, "openrouter_key_limit_reset": None},
        expected_openrouter_key_hash=args.key_hash,
    )
    if not updated:
        raise SystemExit("No instance matches both the instance ID and key hash; nothing was changed.")
    print("Invalidated the cached OpenRouter limit; the next reconciliation will apply the subscription policy.")


if __name__ == "__main__":
    main()
