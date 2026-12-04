"""Ensure the team's Lightning AI training Studio exists.

Credentials are read from environment variables and must not be committed.
"""

import os
import sys


def main() -> int:
    required = ("LIGHTNING_USER_ID", "LIGHTNING_API_KEY")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        print(
            "Missing environment variable(s): "
            + ", ".join(missing)
            + ". Add them as GitHub Codespaces secrets, then rebuild the Codespace.",
            file=sys.stderr,
        )
        return 2

    try:
        from lightning_sdk import CloudProvider, Studio

        Studio(
            name="teammate-2-training-devbox",
            org="uperplexity-org",
            teamspace="vision-model",
            cloud_provider=CloudProvider.AWS,
            create_ok=True,
        )
    except Exception as exc:
        print(
            f"Lightning SDK setup failed ({type(exc).__name__}). "
            "Check the Codespaces secrets and Lightning account access.",
            file=sys.stderr,
        )
        return 1

    print(
        "Lightning Studio teammate-2-training-devbox is ready "
        "(the script does not start or wake the machine)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
