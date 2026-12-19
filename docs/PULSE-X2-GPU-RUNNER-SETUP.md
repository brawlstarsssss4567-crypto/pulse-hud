# PULSE x2 — full GPU training runner setup

Part 4 is **not complete** until the full PULSE x2 run passes the quality gate, the model is signed with the owner-held key, and the internal Android package verifies the pinned key and model assets.

## 1. GPU runner requirements

Use either an eligible GitHub larger runner with an NVIDIA T4-class GPU (16 GB VRAM) or a self-hosted Linux x64 runner with a CUDA-capable NVIDIA GPU.

The runner must have:
- NVIDIA driver and CUDA device visible to `nvidia-smi` and PyTorch.
- At least 60 GB free disk on the root filesystem after runner setup.
- Internet access to GitHub, Hugging Face, PyPI and the PyTorch CUDA wheel index.
- A GitHub Actions runner label that can be used in `runs-on`.

The full workflow installs the CUDA-enabled PyTorch 2.8.0 cu128 wheel itself and stops before dataset download unless CUDA is visible and disk reserve is sufficient. A CPU-only machine is deliberately rejected.

## 2. Register a self-hosted runner (if not using a GitHub larger runner)

In the repository, open **Settings → Actions → Runners → New self-hosted runner**, select Linux and x64, then follow GitHub's displayed installation commands on the GPU host.

When running the GitHub-generated configuration command, append a dedicated label, for example:

    ./config.sh --url https://github.com/OWNER/REPOSITORY --token <TOKEN_FROM_GITHUB_UI> --labels pulse-x2-gpu

Use the real URL and short-lived token displayed by GitHub on the runner registration page. Do not paste the token into chat, commit it, or store it in repository variables. Install and start the runner as a service using the commands GitHub displays. Keep the runner online only while training is needed. The runner must be registered to this repository or an authorized runner group available to it.

**Public-repository security:** GitHub warns against self-hosted runners on public repositories when workflows can run untrusted pull-request code. This repository's current training/build workflows are triggered by trusted branch pushes, manual dispatch and reusable workflow calls, not by pull requests. Keep that restriction in place; do not add `pull_request` or `pull_request_target` jobs that target this self-hosted runner. Use a disposable/dedicated GPU machine and remove the runner after training.

For a GitHub larger runner, use the exact label/name GitHub assigns after the runner is provisioned. Larger runners require an eligible organization plan and billing; they are not the standard free CPU runner.

## 3. Create and pin the owner signing key

Generate a P-256 key on a trusted local machine. Do not generate or store the private key in the repository:

    openssl ecparam -name prime256v1 -genkey -noout -out pulse-x2-signing-key.pem
    base64 -w 0 pulse-x2-signing-key.pem

Store the base64 output as the repository Actions **secret**:

    PULSE_MODEL_SIGNING_KEY_B64

Derive the public-key SHA-256 fingerprint:

    openssl pkey -in pulse-x2-signing-key.pem -pubout -outform DER | sha256sum

Copy only the 64-character hexadecimal digest and store it as the repository Actions **variable**:

    PULSE_MODEL_PUBLIC_KEY_SHA256

Keep the PEM private key securely outside GitHub. Never commit it, upload it as an artifact, or paste it into a chat. The build compares the fingerprint with the public key in the model package, pins that fingerprint into the Android code, and verifies it again from the internal APK.

## 4. Set the GPU runner label

Create a repository Actions **variable** with the exact runner label configured above:

    PULSE_GPU_RUNNER_LABEL=pulse-x2-gpu

For a larger runner, use its exact configured label instead. If this variable is empty, a manual workflow run performs source-only verification and does not attempt model training.

## 5. Start full training

Open **Actions → PULSE Black Hole — Internal Four-Part Update Verification**. Select branch:

    pulse-black-hole-foundation

Choose **Run workflow**. When `PULSE_GPU_RUNNER_LABEL` is configured, the workflow automatically calls the reusable full-GPU training workflow. No merge to `main` is required.

The full profile:
- Downloads all 146 pinned CC0 LUCID training shards.
- Stores one deterministic 128×128 crop per 256×256 LUCID tile and removes each processed archive from its explicit download cache.
- Uses 20 target epochs by default, batch size 32, four data-loader workers, CUDA AMP and resumable epoch checkpoints.
- The target epoch count is controlled by the repository Actions variable `PULSE_X2_TARGET_EPOCHS` (valid range 20–100). Start at the default 20. If the unique-tile/epoch gates pass but PSNR is still below +0.05 dB, set this variable to 40 or 60 and rerun the same manual workflow. The last completed epoch checkpoint is restored; the optimizer state is preserved and the cosine learning-rate schedule extends with a conservative restart. Training does not restart from epoch 1.
- The training workflow refuses a target lower than the saved checkpoint plan and never signs just because the epoch target was reached.
- Evaluates against the paired 136-scene CC0 LUCID validation set.
- Requires at least 1,000,000 **unique audited LUCID tiles**, 20 epochs, at least 100 unique held-out scenes, PSNR improvement of at least 0.05 dB and no SSIM regression.
- Exports ONNX, checks CPU runtime parity, signs the manifest and uploads only the model/training artifacts (never the raw dataset or an APK).
- Automatically triggers an internal Android verification build that embeds the signed model only after every gate passes.

A failed quality gate blocks signing and APK integration. The threshold is not lowered to force a pass.

## 6. What remains after the x2 gate

Even after a signed model is embedded, Part 4 still needs physical-device inference measurements (latency, memory, thermal behavior and image quality) and actual renderer integration before making claims about real game rendering, frame generation or hardware ray queries. Natural-image LUCID training is not a game-specific benchmark and does not prove universal third-party game support.

The latest CPU smoke-run results and exact CI state are recorded in `docs/PULSE-BLACK-HOLE-IMPLEMENTATION-STATUS.md`.
