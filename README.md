# Anima

An offline **Android** and **iOS** app that draws pictures and short clips, and chats, entirely on the phone.
The internet is only used to download models and (on Android) app updates.

- **Android:** Runs on the **Snapdragon 8 Elite** (HTP v79) and **Snapdragon 8 Elite Gen 5** (HTP v81) neural unit
  (Qualcomm QNN / HTP), with graphics-chip fallbacks for Snapdragon 8 Gen 2/3 and any other 64-bit Arm phone running
  Android 9+.
- **iOS:** Native SwiftUI app (iOS 18+, iPhone & iPad) powered by **Apple Metal** (with Metal 4 Neural Accelerators on
  supported chips) plus optional **Apple Neural Engine (`w8`)** add-ons for Anima and FLUX.2 [klein] 4B.

## What it can do

| Model | What it does | Android (8 Elite)* | iPhone (A20 Pro)† |
| --- | --- | ---: | ---: |
| **Anima Turbo** | Anime pictures in six sizes, with optional guide picture, LoRAs, and 4× upscaler | ~6–17 s | ~3.8–5.1 s (512) / ~7–8 s (768) |
| **FLUX.2 [klein] 4B** | Pictures from plain sentences, and picture editing | ~8 s; edits ~20 s | ~18–23 s; edits ~45–54 s |
| **Krea 2 Turbo** (8 steps) | 768×768 pictures from text | — | ~113 s |
| **Qwen-Image 2.1 Turbo** (8 steps) | 768×768 pictures (and editing on Android) | ~2½ min; edits ~5 min | ~61 s |
| **Fibo 2.0** | Picture editing only | ~75 s | ~82–99 s |
| **MOSS-Image** (8 steps) | 768×768 pictures | ~1¾ min | ~29–32 s |
| **MOSS Base** | 768×768 pictures in 30 steps (Android only) | ~12 min‡ | — |
| **Ideogram 4.6 dev** | 768×768 pictures with text rendering and editing (Android only) | ~4 min; edits ~4½ min‡ | — |
| **Wan 2.2 5B** | Turns a picture into a short MP4 clip (768×768) | ~2½ min (96 frames) | ~68 s (49 frames) |

\* Measured on iQOO 13 / Samsung S25 Edge (Snapdragon 8 Elite NPU).
† Measured on iPhone 18 Pro Max (Apple A20 Pro, Metal 4 + ANE `w8`). See [`ios/README.md`](ios/README.md) for details.
‡ Measured on Snapdragon 8 Elite Gen 5 NPU; other Android phones draw these on the graphics chip.

- **Queue.** Jobs run sequentially in the background with progress and completion notifications.
- **Chat.** Talks locally to [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) or Qwen3.5 0.8B
  (Hexagon on 8 Elite Android, CPU otherwise; Metal GPU / CPU mmap on iOS). Ask it to draw and it picks a model,
  writes the prompt, queues the job, and displays the result inline.
- **Guidance & negative prompt.** Available for every Android picture model (default off / `1` on fast models, `3` on MOSS Base).
- **Android updates.** Android checks this repo's releases and offers updates in-app.

## iOS

The native SwiftUI app lives in [`ios/`](ios/README.md) with Liquid Glass (default), Paper, and Holo themes, LoRA
stacking, a background queue, on-device Metal chat with tool calling, and a day-grouped gallery with MP4/Photos export.

Releases include **`Anima-iOS-unsigned.ipa`** (plus `.sha256`), strictly unsigned with no certificates, Team IDs,
provisioning profiles, or device identifiers:

- **Free Apple ID / sideloading (`~3.35 GB` RAM cap):** Install with AltStore, SideStore, Sideloadly, Feather, or
  TrollStore. All 9 models run using automatic `pread()` weight streaming; **Anima ANE `w8`** also works.
- **Paid Apple Developer (unlock `~6.0 GiB` RAM cap):** Enable **Increased Memory Limit** and **Extended Virtual
  Addressing** on your own explicit App ID, then re-sign with `ios/resign-ipa.sh --increased-memory` (or build from
  source using `Anima/AnimaRelease.entitlements`). This pins more model blocks on GPU and unlocks **FLUX.2 [klein] 4B
  on ANE `w8`**.

Full setup instructions, signing commands, and benchmarks are in [`ios/README.md`](ios/README.md).

## Samples

Made on Snapdragon 8 Elite Gen 5 phones (shown scaled down):

| | | |
|---|---|---|
| ![Anima](samples/anima.jpg) | ![FLUX.2 klein](samples/klein.jpg) | ![Krea 2 Turbo](samples/krea.jpg) |
| **Anima Turbo:** masterpiece, best quality, safe, 1girl, solo, silver hair, long hair, blue eyes, smile, school uniform, cherry blossoms, falling petals, outdoors, spring, soft light | **FLUX.2 klein:** a cozy coffee shop interior with plants, warm light, people chatting, film photography | **Krea 2 Turbo:** a red fox sitting in fresh snow, morning light, photo |
| ![Qwen-Image](samples/qwen.jpg) | ![MOSS-Image](samples/moss.jpg) | ![Fibo edit](samples/fibo-edit.jpg) |
| **Qwen-Image 2.1:** A digital painting of a knight in silver armor holding a glowing sword in a dark forest, dramatic lighting. | **MOSS-Image:** A lighthouse on a rocky cliff at sunset, waves crashing below, warm golden light. | **Fibo 2.0**, editing the Krea fox: Make it night with a starry sky and green northern lights |
| ![MOSS Base](samples/moss-base.jpg) | ![Ideogram 4.6](samples/ideogram.jpg) | ![Ideogram edit](samples/ideogram-edit.jpg) |
| **MOSS Base:** A watercolor painting of a quiet Japanese village street in the rain, glowing paper lanterns, soft reflections on wet stones | **Ideogram 4.6:** A cozy bakery storefront on a cobblestone street, a hand-painted wooden sign above the door reading "FRESH SOURDOUGH BREAD", warm morning light, photograph | **Ideogram 4.6**, editing the bakery: Make it a snowy winter evening, snow on the street and warm light glowing from the windows |
| ![Wan 2.2](samples/wan.gif) | | |
| **Wan 2.2**, a 3-second clip from the Anima picture above: She smiles and turns her head slowly toward the camera, her hair and the petals moving in a light breeze. | | |

## Downloads

On first launch the app lets you choose which models to download. Android picks the matching compiled neural-unit
repo for your chip (or graphics-chip builds). **iOS downloads all 9 base models from the Graphics chip repos below**,
plus optional **Apple Neural Engine (`w8`)** add-ons directly from **Settings → Models**.

| Model | Snapdragon 8 Elite | Snapdragon 8 Elite Gen 5 | Graphics chip (Android & iOS) | Apple Neural Engine (iOS add-on) |
| --- | --- | --- | --- | --- |
| Anima Turbo | [anima-qnn-8elite](https://huggingface.co/sebekblessing/anima-qnn-8elite) | [anima-qnn-8elite-gen5](https://huggingface.co/sebekblessing/anima-qnn-8elite-gen5) | [anima-gpu](https://huggingface.co/sebekblessing/anima-gpu) | [anima-ane](https://huggingface.co/sebekblessing/anima-ane) (1.96 GB) |
| FLUX.2 [klein] 4B | [klein-4b-qnn-8elite](https://huggingface.co/sebekblessing/klein-4b-qnn-8elite) | [klein-4b-qnn-8elite-gen5](https://huggingface.co/sebekblessing/klein-4b-qnn-8elite-gen5) (768×768 square) | [klein-4b-gpu](https://huggingface.co/sebekblessing/klein-4b-gpu) | [klein-4b-ane](https://huggingface.co/sebekblessing/klein-4b-ane) (3.88 GB, ~6 GB cap) |
| Krea 2 Turbo | [krea-2-turbo-qnn-8elite](https://huggingface.co/sebekblessing/krea-2-turbo-qnn-8elite) (untested) | [krea-2-turbo-qnn-8elite-gen5](https://huggingface.co/sebekblessing/krea-2-turbo-qnn-8elite-gen5) | [krea-2-turbo-gpu](https://huggingface.co/sebekblessing/krea-2-turbo-gpu) | — |
| Qwen-Image 2.1 | [qwen-image-2.1-qnn-8elite](https://huggingface.co/sebekblessing/qwen-image-2.1-qnn-8elite) | [qwen-image-2.1-qnn-8elite-gen5](https://huggingface.co/sebekblessing/qwen-image-2.1-qnn-8elite-gen5) | [qwen-image-2.1-gpu](https://huggingface.co/sebekblessing/qwen-image-2.1-gpu) (text-to-image) | — |
| Fibo 2.0 | [fibo-qnn-8elite](https://huggingface.co/sebekblessing/fibo-qnn-8elite) | [fibo-qnn-8elite-gen5](https://huggingface.co/sebekblessing/fibo-qnn-8elite-gen5) | [fibo-gpu](https://huggingface.co/sebekblessing/fibo-gpu) | — |
| MOSS-Image | [moss-qnn-8elite](https://huggingface.co/sebekblessing/moss-qnn-8elite) | [moss-qnn-8elite-gen5](https://huggingface.co/sebekblessing/moss-qnn-8elite-gen5) | [moss-gpu](https://huggingface.co/sebekblessing/moss-gpu) | — |
| MOSS Base | [moss-base-qnn-8elite](https://huggingface.co/sebekblessing/moss-base-qnn-8elite) | [moss-base-qnn-8elite-gen5](https://huggingface.co/sebekblessing/moss-base-qnn-8elite-gen5) | [moss-base-gpu](https://huggingface.co/sebekblessing/moss-base-gpu) | — |
| Ideogram 4.6 dev | [ideogram-4.6-qnn-8elite](https://huggingface.co/sebekblessing/ideogram-4.6-qnn-8elite) (untested) | [ideogram-4.6-qnn-8elite-gen5](https://huggingface.co/sebekblessing/ideogram-4.6-qnn-8elite-gen5) | [ideogram-4.6-gpu](https://huggingface.co/sebekblessing/ideogram-4.6-gpu) | — |
| Wan 2.2 5B | [wan22-qnn-8elite](https://huggingface.co/sebekblessing/wan22-qnn-8elite) | [wan22-qnn-8elite-gen5](https://huggingface.co/sebekblessing/wan22-qnn-8elite-gen5) | [wan22-gpu](https://huggingface.co/sebekblessing/wan22-gpu) | — |

Chat models (shared across Android and iOS): [`anima-chat-models`](https://huggingface.co/sebekblessing/anima-chat-models).
Each model repo includes licence files and build scripts in `build/`.

## Licences

- **Anima, Qwen-Image, Fibo, Ideogram 4.6:** Non-commercial use only.
- **FLUX.2 [klein] 4B, MOSS-Image, MOSS Base, Wan 2.2:** Apache 2.0 (see model repo for Wan Turbo details).
- **Krea 2 Turbo:** Krea 2 Community License.
- **Ling-3.0-tiny:** MIT (inclusionAI).

## Disclaimer

Code in this repository was written with AI coding assistance and is provided as-is without warranty; use at your own
risk. Model files carry their own licences on Hugging Face.

## Building

### Android
Requires the Android SDK, NDK r28, and Qualcomm QAIRT 2.50.40 (`qnn.sdk.dir=<QAIRT>` in `local.properties` or
`QNN_SDK_ROOT`). QNN runtime libraries are bundled in `app/src/main/jniLibs/arm64-v8a`.

```bash
./gradlew assembleDebug
LLAMA_BUILD=<llama.cpp-build> tools/pack-llama.sh   # optional: Hexagon chat server (-DGGML_HEXAGON=ON)
tools/publish-app.sh "what changed"                 # build & publish Android release (requires gh auth)
```

### iOS
Requires macOS with Xcode 27+ (iOS SDK 27+). See [`ios/README.md`](ios/README.md) for signing and testing details.

```bash
cd ios
./build-ios.sh test                                 # Simulator unit tests
./build-ios.sh ipa                                  # Unsigned Anima-iOS-unsigned.ipa
./resign-ipa.sh build/Anima-iOS-unsigned.ipa ...    # Re-sign with Free or Paid Apple Developer profile
```

## Project Layout

- `app/src/main/cpp/` — Android QNN neural-unit engine (`qnn_runner`, model pipelines, `jni_bridge`).
- `app/src/main/java/com/anima/npu/` — Android Compose UI, tokenizers, downloads, gallery, queue, chat (`LocalLing`, `ChatController`), `NpuGate`, and `AppUpdate`.
- `tools/` — Android CLI test binaries and release scripts.
- `ios/` — Native SwiftUI iOS app, Metal & ANE `xcframework`s, Core ML exporters, `build-ios.sh`, and `resign-ipa.sh`.
