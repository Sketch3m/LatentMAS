# GitHub Codespaces: Lightning AI

This repository's `.devcontainer/devcontainer.json` installs the Lightning AI SDK when a Codespace is created.

## Configure credentials

Add these as GitHub **Codespaces secrets** for this repository or your account:

- `LIGHTNING_USER_ID`
- `LIGHTNING_API_KEY`

Get both values from Lightning AI Global Settings. Do not put either value in this repository, a checked-in `.env` file, or a command saved in shell history.

If you add secrets after creating a Codespace, rebuild the Codespace so the environment receives them.

## Ensure the training Studio exists

From the Codespaces terminal, run:

```bash
python codespaces/ensure_lightning_studio.py
```

The script uses the Lightning SDK to ensure the AWS Studio `teammate-2-training-devbox` exists in the `uperplexity-org/vision-model` Teamspace. It does not start or wake the Studio.
