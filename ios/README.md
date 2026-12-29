# Anima for iOS

Native SwiftUI app (iOS 18.0+, iPhone & iPad) that runs picture, video, and chat models completely offline using Apple Metal (with Metal 4 Neural Accelerators on supported chips) and optional Apple Neural Engine (`w8`) acceleration.

## Features
- **9 on-device models:** Anima Turbo, FLUX.2 [klein] 4B, Krea 2 Turbo, Qwen-Image 2.1, Fibo 2.0 edit, MOSS-Image, Wan 2.2 clips (49-frame H.264 MP4), Qwen3.5 0.8B chat, and Ling-3.0-tiny chat.
- **Apple Neural Engine (`w8`) add-ons:** Optional Core ML bundles for Anima (`512×512`) and FLUX.2 [klein] 4B (`768×768` text-to-image), downloadable from **Settings → Models**. Base Metal files remain intact for `768px` Anima, LoRA jobs, and Klein editing.
- **Native UI:** Default Liquid Glass design plus Paper and Holo themes (Phone / Light / Black), 4 alternate app icons (`Silver`, `Pink`, `Black`, `Blonde`), floating bottom tab bar (**Create**, **Chat**, **Gallery**, **Queue**, **Settings**), and a live drawing status pill.
- **Workflow tools:** `.safetensors` LoRA import and stacking (`<= 4` LoRAs, `1.5 GB` budget), serial background queue with pause/requeue and notifications, on-device chat with `draw_picture` tool calling, day-grouped gallery with Photos export, and collapsible usage bar.

## Install from Unsigned IPA

**`Anima-iOS-unsigned.ipa`** is strictly unsigned and contains no certificates, Team IDs, provisioning profiles, or device identifiers. Background downloads automatically adapt to whatever Bundle ID you sign with (`<bundle-id>.downloads`).

### Option 1 — Free Apple ID / Sideloading (`~3.35 GB` RAM cap)
Install `Anima-iOS-unsigned.ipa` with **AltStore**, **SideStore**, **Sideloadly**, **Feather**, or **TrollStore**. All 9 models run within the default iOS Jetsam limit using automatic `pread()` weight streaming. The **Anima ANE `w8`** add-on also works under the default limit.

### Option 2 — Paid Apple Developer (Unlock `~6.0 GiB` RAM cap)
Signing with your own paid Apple Developer account enables `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing`. On 12 GB iPhones this raises available RAM from `~3.35 GB` to **`6.0 GiB`**, allowing more GPU block pinning and unlocking **FLUX.2 [klein] 4B ANE `w8`**.

1. In [Apple Developer Portal](https://developer.apple.com/account/resources/identifiers/list), create an **explicit App ID** (e.g. `com.yourname.anima`; wildcard `*` profiles cannot carry memory entitlements).
2. Under **Capabilities**, enable **both**:
   - **Increased Memory Limit**
   - **Extended Virtual Addressing**
3. Generate and download an **iOS App Development** (or **Ad Hoc**) `.mobileprovision` profile for that App ID and your device UDID, then re-sign on macOS:
   ```bash
   security find-identity -v -p codesigning

   ./resign-ipa.sh Anima-iOS-unsigned.ipa \
     --profile ~/Downloads/MyAnima.mobileprovision \
     --identity "Apple Development: Your Name (TEAMID)" \
     --increased-memory \
     --output Anima-iOS-signed.ipa
   ```
   Add `--install <DEVICE_UDID>` to install directly via `xcrun devicectl` (`xcrun devicectl list devices` lists connected devices). The script verifies both memory entitlements are present in the profile and applied to the app bundle.

### Option 3 — Build & Sign from Source
- **CLI (paid team, automatic provisioning + device registration):**
  ```bash
  TEAM_ID=<YOUR_TEAM_ID> BID=com.<yourname>.anima [DEVICE_ID=<UDID>] ./build-ios.sh paid-install
  ```
- **Xcode GUI:** Open `Anima.xcodeproj`, select your Team and unique Bundle Identifier, and keep `Anima/AnimaRelease.entitlements` (paid teams) or `Anima/Anima.entitlements` (default limits).

## Models & Hugging Face Downloads

Base models download directly from Hugging Face on first launch or from **Settings → Models** with background `URLSession` and streaming SHA-256 verification.

| Model | Purpose | Size | Hugging Face Repo |
| --- | --- | ---: | --- |
| Anima Turbo | Anime pictures (6 sizes, LoRA) | 3.8 GB | [`sebekblessing/anima-gpu`](https://huggingface.co/sebekblessing/anima-gpu) |
| FLUX.2 [klein] 4B | 768px pictures & editing | 8.4 GB | [`sebekblessing/klein-4b-gpu`](https://huggingface.co/sebekblessing/klein-4b-gpu) |
| Krea 2 Turbo | 768px text-to-image (8 steps) | 11.9 GB | [`sebekblessing/krea-2-turbo-gpu`](https://huggingface.co/sebekblessing/krea-2-turbo-gpu) |
| Qwen-Image 2.1 | 768px text-to-image (8 steps) | 9.1 GB | [`sebekblessing/qwen-image-2.1-gpu`](https://huggingface.co/sebekblessing/qwen-image-2.1-gpu) |
| Fibo 2.0 edit | Vision-guided image editing (768px) | 9.9 GB | [`sebekblessing/fibo-gpu`](https://huggingface.co/sebekblessing/fibo-gpu) |
| MOSS-Image | 768px text-to-image (8 steps) | 10.0 GB | [`sebekblessing/moss-gpu`](https://huggingface.co/sebekblessing/moss-gpu) |
| Wan 2.2 clips | Image-to-video (49 frames, MP4) | 8.9 GB | [`sebekblessing/wan22-gpu`](https://huggingface.co/sebekblessing/wan22-gpu) |
| Qwen3.5 0.8B | Metal chat + tool calling | 0.8 GB | [`sebekblessing/anima-chat-models`](https://huggingface.co/sebekblessing/anima-chat-models) |
| Ling-3.0-tiny | Larger chat + tool calling (CPU mmap) | 4.5 GB | [`sebekblessing/anima-chat-models`](https://huggingface.co/sebekblessing/anima-chat-models) |

Optional **Apple Neural Engine (`w8`)** add-ons (install the matching base model first; updating a base model preserves the add-on):

| Add-on | Use | Size | RAM Requirement | Hugging Face Repo |
| --- | --- | ---: | --- | --- |
| Anima ANE `w8` | Faster `512×512` draws | 1.96 GB | Default (`~3.35 GB`) or Paid (`6.0 GiB`) | [`sebekblessing/anima-ane`](https://huggingface.co/sebekblessing/anima-ane) |
| FLUX.2 [klein] 4B ANE `w8` | `768×768` T2I, zero thermal throttle | 3.88 GB | Paid (`~6.0 GiB` entitlement) | [`sebekblessing/klein-4b-ane`](https://huggingface.co/sebekblessing/klein-4b-ane) |

## Performance (iPhone 18 Pro Max, Apple A20 Pro)

Measured on iOS 27.3.1 (`11588 MB` RAM) with Metal 4 Neural Accelerators (`q8` `4.6–8.1 TFLOPS`, `q4` `4.7–5.3 TFLOPS`). End-to-end times include prompt reading, drawing/inference, and decoding:

| Model / Case | Standard (`~3.35 GB`) | Paid (`6.0 GiB`) | Backend / Notes |
| --- | ---: | ---: | --- |
| Anima `512×512, 4s` | **`3.84 s`** / `5.77 s` | **`4.25 s`** | ANE `w8` (`2341 MB` FP) / Metal 4 GPU |
| Anima `512×512, 8s` | **`4.79 s`** / `5.33 s` | **`5.09 s`** | ANE `w8` (`2454 MB` FP) / Metal 4 GPU |
| Anima `512×512, 4s + LoRA` | **`4.34 s`** | **`4.34 s`** | Metal 4 GPU (auto-routed for LoRA) |
| Anima `768×768, 4s` | **`7.02 s`** | **`8.03 s`** (ANE `8.34 s`) | Metal 4 GPU default (`2712 MB` vs `3463 MB` ANE) |
| FLUX.2 klein `768×768, 8s` T2I | **`17.90 s`** | **`22.10 s`** (ANE **`22.74 s`**) | Metal 4 GPU (`27.22 s` Serious) / ANE `w8` (`5381 MB` FP) |
| FLUX.2 klein `768×768, 8s` Edit | **`44.70 s`** | `49.03–53.72 s` | Metal 4 GPU (resident `4133 MB`) |
| MOSS-Image `768×768, 8s` | **`28.70 s`** | `32.34 s`* | Metal 4 GPU (`pin 32/42` paid vs `9/42` std) |
| Qwen-Image 2.1 `768×768, 8s` | **`60.93 s`** | `61.31 s`* | Metal 4 GPU (`pin 32/32` paid vs `10/32` std) |
| Wan 2.2 `768×768, 4s, 49f` | `67.95 s` | **`67.72 s`*** | Metal 4 GPU (`pin 20/30` paid, `3.01 MB` MP4) |
| Fibo 2.0 `768×768, 4s` Edit | `98.50–121.10 s` | **`82.12 s`** | Metal 4 GPU (`pin 37/46` paid vs `8/46` std) |
| Krea 2 Turbo `768×768, 8s` | `112.90–122.30 s` | **`113.25 s`** | Metal 4 GPU (`pin 12/28` paid vs `0/28` std) |
| Qwen3.5 0.8B (chat + tool) | **`91.9 tok/s`** | **`91.4 tok/s`** | Metal GPU (`244–261 MB`, TTFT `36–37 ms`) |
| Ling-3.0-tiny (chat + tool) | **`48.6 tok/s`** | **`48.6 tok/s`** | CPU mmap (`202 MB`, TTFT `1319 ms`) |

`*` Includes `5.0 s` foreground wait while the device screen was asleep during automated testing.

- **Thermal behavior:** Under sustained `Serious` load, the 32-core ANE holds steady (`2.14–2.19 s/step` on Klein T2I), whereas Metal 4 GPU throttles `+31%` (`1.96–2.01 s/step` Fair → `27.22 s` total Serious).
- **Why only Anima and Klein T2I run in ANE `w8`:** Core ML + ANE runtime/activations at `768×768` add `~1.6–1.8 GB` above compiled weights (`anima 768`: `3.46 GB`; `klein T2I`: `5.38 GB`), leaving a `~4.0 GB` W8 weight budget under `6.0 GiB`. Klein Edit (`NT=4736`, gated behind `KLEIN_ANE_ALLOW_EDIT=1`) and `5B–14B` models stay on Metal 4 GPU with block pinning.
- **Idle power:** Stationary screens settle to `0.000%` CPU (`0.000%–0.033%` across all runs) with `isIdleTimerDisabled = false`.

## Build, Test & Project Layout

Requires macOS with Xcode 27+ (iOS SDK 27+). Regenerate `Anima.xcodeproj`, `Info.plist`, and icon assets with `python3 gen_xcodeproj.py`.

| Command | Purpose |
| --- | --- |
| `./build-ios.sh test` | Run XCTests (7/7 passing, including 35-prompt golden tokenizer parity & ANE manifest tests) |
| `./build-ios.sh sim` | Debug build for iOS Simulator |
| `./build-ios.sh device` | Unsigned Release device build |
| `./build-ios.sh ipa` | Strictly unsigned `build/Anima-iOS-unsigned.ipa` (+ `.sha256`) |
| `./build-ios.sh archive` | Unsigned `build/Anima.xcarchive` |
| `PROFILE=... ./build-ios.sh install` | Re-sign archive with a `.mobileprovision` profile and install |
| `TEAM_ID=... BID=... ./build-ios.sh paid-install` | Paid-team auto-sign with memory entitlements and install |

- `Anima/Core/` — Metal & ANE drawers, tokenizers, sampling, download manager, LoRA store, chat controller, queue, and gallery.
- `Anima/UI/` — SwiftUI views and Liquid Glass / Paper / Holo theming.
- `Frameworks/` — `AnimaMetal.xcframework` (diffusion/TAE Metal engine) and `AnimaReaders.xcframework` (`llama.cpp` + `ggml-metal` readers/chat/vision).
- `tools/anima_ane/`, `tools/klein_ane/` — Core ML ANE `w8` exporters and parity scripts.
- `resign-ipa.sh` — Re-sign the unsigned `.ipa` with your own Apple Developer profile (and `--increased-memory`).
- `AnimaTests/` — Unit tests and golden tokenizer fixtures.
