# Anima for iOS

Native SwiftUI (iOS 18.0+, iPhone & iPad, iOS 27 `UIScene` compliant) port of **Anima**, powered by the in-process Apple Metal backend (`AnimaMetal.xcframework` + `AnimaReaders.xcframework`) and optional Core ML Apple Neural Engine bundles.

## Install from Unsigned IPA (Free or Paid Apple Developer)

The published **`Anima-iOS-unsigned.ipa`** is completely unsigned and contains no developer certificates, Team IDs, provisioning profiles, or device identifiers. Pick either option below to install it on your device. Background downloads automatically adapt to whatever Bundle ID you sign with (`Bundle.main.bundleIdentifier`).

### Option 1 — Free Apple ID / Standard Sideloading (`~3.35 GB` RAM cap)
Install `Anima-iOS-unsigned.ipa` with **AltStore**, **SideStore**, **Sideloadly**, **Feather**, or **TrollStore**. No entitlement changes are required; all 9 models run within the default Jetsam limit using automatic `pread()` weight streaming.

### Option 2 — Paid Apple Developer Account (Unlock `~6.0 GiB` RAM cap)
Signing with your own paid Apple Developer account enables `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing` (raises `os_proc_available_memory()` from `~3.35 GB` to **`6.0 GiB`** on 12 GB iPhones, pinning far more model blocks on GPU and unlocking Klein 4B on ANE `w8`).

1. **Create an explicit App ID & provisioning profile** in [Apple Developer Portal](https://developer.apple.com/account/resources/identifiers/list):
   - Register an explicit App ID (for example `com.yourname.anima` — wildcard `*` profiles cannot carry memory entitlements).
   - Under **Capabilities**, enable **both**:
     - **Increased Memory Limit**
     - **Extended Virtual Addressing**
   - Under **Profiles**, generate an **iOS App Development** (or **Ad Hoc**) provisioning profile for that App ID and your iPhone's UDID, then download the `.mobileprovision` file.
2. **Find your signing identity on macOS:**
   ```bash
   security find-identity -v -p codesigning
   ```
3. **Re-sign (and optionally install) with `resign-ipa.sh`:**
   ```bash
   ./resign-ipa.sh Anima-iOS-unsigned.ipa \
     --profile ~/Downloads/MyAnima.mobileprovision \
     --identity "Apple Development: Your Name (XXXXXXXXXX)" \
     --increased-memory \
     --output Anima-iOS-signed.ipa
   ```
   Add `--install <DEVICE_UDID>` to install straight over USB via `devicectl` (list devices with `xcrun devicectl list devices`). The script verifies that both memory entitlements are present in the profile and applied to the signed app bundle.

### Option 3 — Build & Sign from Source (Xcode or CLI)
- **CLI (paid team, automatic provisioning + device registration):**
  ```bash
  TEAM_ID=<YOUR_TEAM_ID> BID=com.<yourname>.anima [DEVICE_ID=<UDID>] ./build-ios.sh paid-install
  ```
- **Xcode GUI:** Open `Anima.xcodeproj`, pick your own Team and unique Bundle Identifier, and keep `Anima/AnimaRelease.entitlements` (for paid teams) or `Anima/Anima.entitlements` (default limits).

---

## Architecture

- **`Package.swift` / `Packages/AnimaMetal/`**: Local Swift Package wrapping `Frameworks/AnimaMetal.xcframework` (diffusion & TAE Metal compute engine + LoRA inspection/stacking) and `Frameworks/AnimaReaders.xcframework` (in-process `llama.cpp` + `ggml-metal` prompt readers, `mtmd` vision encoder for Fibo, and streaming chat with tool calling).
- **`Anima/Core/`**:
  - `MetalDrawer.swift`: Runs all 7 GPU drawing pipelines (`anima`, `klein`, `krea`, `qwen`, `fibo`, `moss`, `wan`) with automatic `pread()` streaming on large models and `os_proc_available_memory()` gating.
  - `AnimaANEDrawer.swift`: Runs Tier 0 Anima `512` (`s1024`, `s1008`, no LoRA) on the Apple Neural Engine via Core ML multi-function `anima_ane_w8_p0/p1.mlmodelc` (`1.87 GB`, `3763/3763` ops on ANE).
  - `KleinANEDrawer.swift`: Runs FLUX.2 klein 4B T2I (`768×768`, `Lt <= 128`, no LoRA) on the Apple Neural Engine via `klein_ane_w8_prep.mlmodelc` (`.cpuOnly` Accelerate/BNNS, unloaded before ANE load) + `klein_ane_w8_p0..p3.mlmodelc` (`3.52 GB` resident, `3420/3420` `t2i` ops on ANE); routes Edit (`KLEIN_ANE_ALLOW_EDIT=1` override) and LoRA jobs to Metal 4 v2 GPU.
  - `Tokenizers.swift`: Pure-Swift `QwenTokenizer` (NFC + added tokens + ICU regex + byte-level BPE) and `T5Tokenizer` (SentencePiece Darts double-array `Precompiled` trie + `Metaspace` + Unigram Viterbi DP).
  - `JavaRandom.swift`, `Sampling.swift`, `DrawSettings.swift`: Seed/Gaussian RNG, ComfyUI-compatible samplers/schedulers/sigma curves, and job/LoRA settings matching Android.
  - `ModelCatalog.swift`, `ModelDownloader.swift`: All 9 live Hugging Face manifests, background `URLSession` (`<bundle-id>.downloads`), `.utility` QoS streaming SHA-256 verification, atomic `.part` installs, and `isExcludedFromBackup = true` storage under `Application Support/Anima/models`.
  - `LoRAStore.swift`: `.safetensors` import, inspection, rename/remove, and multi-LoRA stacking (`<= 4` LoRAs, `1.5 GB` GPU budget) via `AnimaEngine.packLoRAs`.
  - `ChatStore.swift`, `ChatTools.swift`, `ChatController.swift`: On-device Metal chat (`Qwen3.5 0.8B` / `Ling-3.0-tiny`) with streaming thinking/text, `draw_picture` XML/JSON tool calling (`temperature: 0.2`), UTF-8-safe chunk streaming, `ChoiceCard` options, and `forgotToDraw` fallback.
  - `QueueStore.swift`, `QueueRunner.swift`, `ComputeGate.swift`, `ForegroundMonitor.swift`: Serial queue actor preventing concurrent GPU use, cold-launch `inactive` gating, clean background pause/requeue, memory-warning unloading, `isIdleTimerDisabled = true` strictly while drawing, and local notifications.
  - `GalleryStore.swift`, `VideoExporter.swift`: Day-grouped `Documents/Gallery/`, bounded `48 MB` `NSCache` thumbnails on `.utility` QoS, H.264 MP4 export for Wan 2.2 clips, and Photos library export.
- **`Anima/UI/`**: Default **iOS 26/27 Liquid Glass** theme (`glassEffect`, `.glassProminent`, native segmented picker, subtle ambient gradient canvas) plus Paper and Holo styles (Phone / Light / Black), 4 selectable app icons (`Silver`, `Pink`, `Black`, `Blonde`), native **`TabView` floating bottom navbar** (`.sidebarAdaptable` on iPad, `.tabBarMinimizeBehavior(.onScrollDown)`, `.tabViewBottomAccessory` live drawing pill on iOS 26.1+) with 5 tabs (**Create**, **Chat**, **Gallery**, **Queue**, **Settings**), native `NavigationStack` push/swipe-back (with **Models** and **LoRAs** inside Settings), and a collapsible usage bar that cancels its 1 Hz timer when hidden or backgrounded.
- **Smoothness / Zero Main-Thread Disk I/O**: `ModelDownloader.installedVariants`, `ChatStore`, `LoRAStore` index, and directory URLs are cached in memory; images/thumbnails decode off the main thread via `AsyncLocalImage` and the bounded `48 MB` `NSCache`.

## Supported Models

| Model | Purpose | Manifest |
| --- | --- | --- |
| Anima | Anime text-to-image (6 sizes, LoRA) | `anima-gpu/resolve/main/manifest2.json` (3.8 GB) |
| FLUX.2 klein 4B | Text-to-image & editing (768px) | `klein-4b-gpu/resolve/main/manifest2.json` (8.4 GB) |
| Krea 2 Turbo | 8-step streamed text-to-image (768px) | `krea-2-turbo-gpu/resolve/main/manifest.json` (11.9 GB) |
| Qwen-Image 2.1 | 8-step text-to-image (768px) | `qwen-image-2.1-gpu/resolve/main/manifest2.json` (9.1 GB) |
| Fibo 2.0 edit | Vision-guided image editing (768px) | `fibo-gpu/resolve/main/manifest2.json` (9.9 GB) |
| MOSS-Image | 8-step text-to-image (768px) | `moss-gpu/resolve/main/manifest2.json` (10.0 GB) |
| Wan 2.2 clips | Image-to-video (49 frames MP4) | `wan22-gpu/resolve/main/manifest2.json` (8.9 GB) |
| Qwen3.5 0.8B | On-device Metal chat + tool calls | `anima-chat-models/resolve/main/smallchat/manifest.json` (0.8 GB) |
| Ling-3.0-tiny | Larger on-device Metal chat + tool calls | `anima-chat-models/resolve/main/ling/manifest.json` (4.5 GB) |

## Build, Test & Release

Regenerate assets (`1024×1024` opaque RGB icons, previews, font, licence), `Info.plist`, entitlements, and `Anima.xcodeproj`:

```bash
python3 gen_xcodeproj.py
```

Run on macOS (Xcode 27+, iOS SDK 27+) via `build-ios.sh`:

```bash
./build-ios.sh test          # XCTest unit + 35-prompt golden tokenizer parity tests on iOS Simulator
./build-ios.sh sim           # Debug build for iOS Simulator
./build-ios.sh device        # Release unsigned device build (generic/platform=iOS)
./build-ios.sh ipa           # Release strictly unsigned IPA -> build/Anima-iOS-unsigned.ipa (+ .sha256)
./build-ios.sh archive       # Release unsigned .xcarchive -> build/Anima.xcarchive
./build-ios.sh install       # Re-sign archive with PROFILE=/path/to/profile.mobileprovision & install
TEAM_ID=<TEAM> BID=com.<you>.anima ./build-ios.sh paid-install  # Paid team auto-sign with memory entitlements & install
```

`./build-ios.sh paid-install` signs with `Anima/AnimaRelease.entitlements` (`com.apple.developer.kernel.increased-memory-limit` + `com.apple.developer.kernel.extended-virtual-addressing`), raising verified `os_proc_available_memory()` on iPhone 18 Pro Max (`iOS 27.3.1`, `11588 MB` RAM) from `~3.35 GB` (`3348–3358 MB`) to **`6.0 GiB` (`6074–6076 MB`, `~6143 MB` total)**. Standard sideloading / `install` remains within the default Jetsam limit using automatic `pread()` weight streaming.

### Live Automated Verification Hook

Launch with `ANIMA_RELEASE_VERIFY=1` (or `--release-verify`) to run the built-in end-to-end verifier and write `Documents/release_verify.log`, `verify_anima_base.png`, and `verify_anima_lora.png`:

```bash
xcrun devicectl device process launch \
  --device <UDID> --terminate-existing \
  --environment-variables '{"ANIMA_RELEASE_VERIFY":"1"}' <YOUR_BUNDLE_ID>
```

## Verified Results

### iOS Simulator (`iPhone 18 Pro`)
- `AnimaCoreTests`: **6/6 passed, 0 failures** (`0.547 s`), including exact bit-for-bit parity against Hugging Face `tokenizers 0.22.2` across all 35 golden prompts (20 Anima Qwen + T5 + weights, 5 Klein, 5 Krea, 5 Qwen-Image).

### Release `.xcarchive`
- `xcodebuild archive -configuration Release -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO`: **`ARCHIVE SUCCEEDED`**.
- Output `Anima.app`: `arm64` binary `8.8 MB`, compiled `Assets.car` `5.4 MB`, `plus_jakarta_sans.ttf`, `PlusJakartaSans-OFL.txt`, explicit `UIApplicationSceneManifest`, and `CFBundleAlternateIcons` (`IconPink`, `IconBlack`, `IconBlonde`).

### Physical Device — All 9 Models Verified (`iPhone 18 Pro Max`, `iPhone19,7`, `iOS 27.3.1`, `Apple A20 Pro GPU`, `11588 MB` RAM)
- Default `os_proc_available_memory()`: `3348–3358 MB` (`workingSetMB=8192`, `neuralAccel=true`).
- Live Hugging Face manifests: **`9/9`** HTTP 200 & decoded.
- Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`) active (`usedM4=1`): `q8` **`4.57–7.09 TFLOPS`** (vs `2.27T` M3), `q4` **`4.71–5.28 TFLOPS`** (vs `2.39T` M3), `hc` **`4.36–5.30 TFLOPS`** (vs `2.48T` M3).
- End-to-end M3 → M4 speedups: `anima 512×512 8s` **`14.49 s → 7.02 s` (`2.06×`)**, `anima 768×768 4s` **`17.41 s → 7.43 s` (`2.34×`)**, `anima 512×512 4s + LoRA` **`9.03 s → 4.89 s` (`1.85×`)**, `klein 768×768 8s` T2I **`60.28 s → 18.88 s` (`3.19×`)**, `klein 768×768 8s` Edit **`140.93 s → 53.94 s` (`2.61×`)**.

| Model | Case / Size | Reader / Enc | DiT (avg/step) | Decode / MP4 | Total / Chat Speed | Peak FP | Thermal | Idle CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Anima | `512×512, 4s` | `1109 ms` | `4588 ms` (`1141.1 ms`) | `381 ms` | **`6.08 s`** | `2595 MB` | Nominal | `0.000%` |
| Anima | `512×512, 8s` | `793 ms` | `5884 ms` (`732.4 ms`) | `345 ms` | **`7.02 s`** | `2569 MB` | Nominal | `0.000%` |
| Anima | `768×768, 4s` | `643 ms` | `6011 ms` (`1493.0 ms`) | `770 ms` | **`7.43 s`** | `2710 MB` | Nominal | `0.000%` |
| Anima | `512×512, 4s + LoRA` | `870 ms` | `3685 ms` (`914.2 ms`) | `338 ms` | **`4.89 s`** | `2805 MB` | Nominal | `0.000%` |
| FLUX.2 klein (`8.4 GB`) | `768×768, 8s` T2I | `1213 ms` | `17224 ms` (`2151.3 ms`) | `444 ms` | **`18.88 s`** | `1639 MB` | Fair | `0.000%` |
| FLUX.2 klein (`8.4 GB`) | `768×768, 8s` Edit | `5218 ms` | `48120 ms` (`6010.4 ms`) | `600 ms` | **`53.94 s`** | `1829 MB` | Serious | `0.000%` |
| Krea 2 Turbo (`11.9 GB`) | `768×768, 8s` | `2114 ms` | `109815 ms` (`13720.6 ms`) | `965 ms` | **`112.90 s`** | `2503 MB` | Serious | `0.000%` |
| Qwen-Image 2.1 (`9.1 GB`) | `768×768, 8s` | `4633 ms` | `57057 ms` (`7129.7 ms`) | `221 ms` | **`61.91 s`** | `1058 MB` | Fair | `0.000%` |
| Fibo 2.0 (`9.9 GB`) | `768×768, 4s` Edit | `17206 ms` | `80672 ms` (`20162.0 ms`) | `626 ms` | **`98.50 s`** | `1830 MB` | Fair | `0.000%` |
| MOSS-Image (`10.0 GB`) | `768×768, 8s` | `2437 ms` | `27281 ms` (`3408.7 ms`) | `457 ms` | **`30.18 s`** | `863 MB` | Fair | `0.000%` |
| Wan 2.2 (`8.9 GB`) | `768×768, 4s, 49f` | `2846 ms` | `69512 ms` (`17371.9 ms`) | `5448 ms` | **`77.81 s`** (`3.02 MB`, `3.06 s`) | `2153 MB` | Serious | `0.000%` |
| Qwen3.5 0.8B (`0.8 GB`) | Metal chat + tool | load `572 ms` | TTFT `36 ms` | gen `1419 ms` | **`91.86 tok/s`** | `261 MB` | Nominal | `0.000%` |
| Ling-3.0-tiny (`4.5 GB`) | CPU mmap + tool | load `1960 ms` | TTFT `1319 ms` | gen `3832 ms` | **`48.55 tok/s`** | `202 MB` | Nominal | `0.000%` |

### Anima on 32-Core Apple Neural Engine (`AnimaANEDrawer.swift`, `w8`)
- Exporter: `ios/tools/anima_ane/export_anima_ane.py` converts Anima DiT to 4D channels-first (`[1, C, 1, S]`) Multi-Function Core ML `.mlmodelc` bundles (`s1024`, `s1008`, `s2304`, weight sharing ratio `1.0014`, **`3763/3763` ops on ANE**, `0 GPU / 0 CPU`, `1.87 GB` total INT8 per-channel W8A16).
- **Production routing policy:** Tier 0 `512` shapes (`s1024`, `s1008`, no LoRAs) run on ANE `w8` (`MLComputeUnits.cpuAndNeuralEngine`). Tier 1 `768` shapes (`s2304`, `peakFpMB=3457 MB` on default entitlements vs `2711 MB` / `7.02 s` on Metal 4 v2) and LoRA jobs automatically route to Metal 4 v2 GPU (`ANIMA_ANE_ALLOW_768=1` overrides; `ANIMA_FORCE_GPU=1` forces GPU). Hybrid LUT4 `w4` (`1.09 GB`) was rejected after live visual inspection showed severe painterly degradation.
- **Warm A20 Pro ANE `w8` performance:** `512×512, 4s` **`3.84 s` total** (`2.69 s` DiT incl. load → **`~299 ms/step`** steady, `2339 MB` FP, `Nominal`); `512×512, 8s` **`4.79 s` total** (`3.89 s` DiT, `485.2 ms/step` avg incl. load, `2420 MB` FP, `Nominal`). First-time cold ANE compilation per bucket takes `~20 s`.

### Metal 4 v2 vs Metal 4 v1 & Metal 3 (iPhone 18 Pro Max, A20 Pro)
Upgraded `AnimaMetal.xcframework` (`MTLM4=0`: **80/80 PASS**, `MTLM4=1`: **93/93 PASS**): `128×64` `GS`-contiguous `gemm_q8_fast` (`q8` up to **`7.97 TFLOPS`**), `BK=64` `gemm_q4_fast` (`5.23 TFLOPS`), `8.75 KB` TG fused `flash_attn` (**`1.49–1.51 ms` / `5.68–5.77 TFLOPS` warm**), and hybrid resident-pinned streaming (`1600 MB` default reserve) + 4-worker parallel `fillBlock()`.

| Model / Case | Metal 3 | Metal 4 v1 | Metal 4 v2 / ANE `w8` | Notes |
| --- | ---: | ---: | ---: | --- |
| Anima `512×512, 4s` | `8.68 s` | `6.08 s` | **`3.84 s`** (ANE `w8`) / `5.77 s` (GPU) | `~299 ms/step` ANE steady, `2339 MB`, `Nominal` |
| Anima `512×512, 8s` | `14.49 s` | `7.02 s` | **`4.79 s`** (ANE `w8`) / `5.33 s` (GPU) | `480 ms` GPU steady, `Nominal` |
| Anima `768×768, 4s` | `17.41 s` | `7.43 s` | **`7.02 s`** (Metal 4 v2 GPU) | Auto-routed GPU (`2711 MB` vs `3457 MB` ANE) |
| Anima `512×512, 4s + LoRA` | `9.03 s` | `4.89 s` | **`4.34 s`** (Metal 4 v2 GPU) | **`2.08×` vs M3**, auto-routed GPU |
| FLUX.2 klein `768×768, 8s` T2I | `60.28 s` | `18.88 s` | **`17.90 s`** | `pin 3/25`, `5.5 s` fill, `Nominal` |
| FLUX.2 klein `768×768, 8s` Edit | `140.93 s` | `53.94 s` | **`44.70 s`** | **`3.15×` vs M3**, `0` stalls, `Fair` |
| Qwen-Image 2.1 `768×768, 8s` | — | `61.91 s` | **`60.93 s`** | reader `1.91 s`, fill `8.1 s`, `pin 10/32`, `Serious` |
| MOSS-Image `768×768, 8s` | — | `30.18 s` | **`28.70 s`** | `pin 9/42`, `0` stalls, `Fair` |
| Wan 2.2 `768×768, 4s, 49f` | — | `77.81 s` | **`67.95 s`** | **`-9.86 s`**, `pin 0/30` (`res=1600`), `0` stalls, `3.01 MB` MP4 |
| Krea 2 Turbo `768×768, 8s` | — | `112.90 s` | `122.30 s` | `pin 0/28`, `0` stalls, started `Serious` thermal |
| Fibo 2.0 `768×768, 4s` Edit | — | `98.50 s` | `121.10 s` | `pin 8/46`, `0` stalls, started `Serious` thermal |

- Mid-draw cancel (8-step run): **`CANCEL_TEST OK status=6`** (`step 1 of 8`).
- Both chat models emitted valid `draw_picture` tool calls (`count=1`) and reclaimed memory cleanly on unload.
- Every model's `IDLE_AUDIT` measured **`cpu=0.000%`** (`0.012%` on `anima` auto-route), `idleTimerDisabled=false`, and `0%` battery delta; all generated PNGs and Wan MP4 keyframes (`f0`, `f24`, `f48`) were visually verified.
- Normal launch stayed running cleanly (PID `1625`) with **zero `Anima.app` crash logs**.

### Paid-Entitlement (`6.0 GiB` Cap) & Klein ANE `w8` Verified Results
- Both `increased-memory-limit` and `extended-virtual-addressing` verified in binary (`codesign -d --entitlements :-`) and `embedded.mobileprovision` (`6074–6076 MB` available RAM, `1.82×` default cap).
- **Klein 4B ANE `w8` (`ios/tools/klein_ane/export_klein_ane.py`):** Split into single-function `klein_ane_w8_prep.mlmodelc` (`186 MB`, `time_in + mod_* + txt_in`, unloaded before ANE load) + multi-function `klein_ane_w8_p0..p3.mlmodelc` (`3.52 GB` resident, `3.62 GiB` total, weight sharing ratios `1.0004–1.0005`). `MLComputePlan` audit: **`3420/3420` `t2i` ops** and **`4470/4470` `edit` ops** on ANE (`0 GPU / 0 CPU`).
- **Prep `.cpuOnly` fix:** Micro-benchmarking `klein_ane_w8_prep.mlmodelc` showed `.cpuAndGPU` paid `~5–9 s` uncached MPSGraph JIT compilation on first call, while `.cpuAndNeuralEngine` failed parity on `S=1` (`[1, C, 1, 1]`) modulation Conv2d outputs (`relL2 = 1.00`). Switching `prep` to `.cpuOnly` (Accelerate/BNNS, `relL2 = 0.0005` vs GPU) cut warm `prep` from **`5.28 s` → `309.9 ms` (`17×` faster)**.
- **Thermal behavior:** Under sustained `Serious` thermal load, A20 Pro's 32-core ANE did not throttle (`2.14–2.19 s/step` steady at both `Fair` and `Serious`), whereas Metal 4 v2 GPU throttled `+31%` on Klein T2I (`1.96–2.01 s/step` `Fair` → `27.22 s` total `Serious`).
- **Empirical `6.0 GiB` ANE `w8` memory ceiling:** Core ML + ANE runtime/activations at `768×768` (`NT=2304–2432`) add **`~1.6–1.8 GB`** above compiled weights (`anima 768`: `1.87 + 1.6 = 3.46 GB`; `klein T2I`: `3.52 + 1.84 = 5.38 GB`), leaving a `~4.0 GB` W8 weight budget under `6.14 GB`. Thus **`anima` (`1.94B`)** and **`klein` T2I (`3.88B`)** run in W8 on ANE; `klein` Edit (`NT=4736`, gated behind `KLEIN_ANE_ALLOW_EDIT=1`) and `5B–14B` models (`moss` `~4.9 GB`, `wan`, `qwen`, `fibo`, `krea`) stay on Metal 4 v2 GPU with high block pinning.

| Model / Case (`6.0 GiB` cap) | Backend / Pinning | Reader / Enc | DiT | Total | Peak FP / Min Avail | Thermal | Idle CPU |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Anima `512×512, 4s` | ANE `w8` (warm) | `1157 ms` | `2722 ms` | **`4.25 s`** | `2341 / 3802 MB` | Serious | `0.033%` |
| Anima `512×512, 8s` | ANE `w8` (warm) | `542 ms` | `4165 ms` | **`5.09 s`** | `2454 / 3689 MB` | Serious | `0.033%` |
| Anima `768×768, 4s` | ANE `w8` (`ALLOW_768=1`) | `543 ms` | `6713 ms` | `8.34 s` | `3463 / 2680 MB` | Serious | `0.033%` |
| Anima `768×768, 4s` | Metal 4 v2 GPU | `539 ms` | `6459 ms` | **`8.03 s`** | `2712 / 3431 MB` | Serious | `0.033%` |
| FLUX.2 klein `768×768, 8s` T2I | ANE `w8` (`.cpuOnly` prep `310 ms`, load `1.30 s`) | `2855 ms` | `19411 ms` | **`22.74 s`** | `5381 / 762 MB` | Fair | `0.000%` |
| FLUX.2 klein `768×768, 8s` T2I | Metal 4 v2 GPU (resident `4130 MB`) | `2622 ms` | `19025 ms` | **`22.10 s`** (`27.22 s` Serious) | `4310 / 1833 MB` | Fair | `0.000%` |
| FLUX.2 klein `768×768, 8s` Edit | Metal 4 v2 GPU (resident `4133 MB`) | `2553 ms` | `50586 ms` | `53.72 s` (`49.03 s` Fair) | `4548 / 1595 MB` | Serious | `0.000%` |
| MOSS-Image `768×768, 8s` | Metal 4 v2 (`pin 32/42`, `3510 MB`) | `6006 ms`* | `25869 ms` | `32.34 s` | `4209 / 1934 MB` | Nominal | `0.000%` |
| Qwen-Image 2.1 `768×768, 8s` | Metal 4 v2 (`pin 32/32`, `3640 MB`) | `5756 ms`* | `55360 ms` | `61.31 s` | `4314 / 1829 MB` | Fair | `0.000%` |
| Wan 2.2 `768×768, 4s, 49f` | Metal 4 v2 (`pin 20/30`, `2803 MB`) | `6575 ms`* | `55784 ms` | `67.72 s` (`3.01 MB` MP4) | `4519 / 1624 MB` | Serious | `0.000%` |
| Fibo 2.0 `768×768, 4s` Edit | Metal 4 v2 (`pin 37/46`, `3063 MB`) | `3085 ms` | `78471 ms` | **`82.12 s`** (`-16.4 s` vs M4 v1) | `4247 / 1896 MB` | Serious | `0.000%` |
| Krea 2 Turbo `768×768, 8s` | Metal 4 v2 (`pin 12/28`, `2717 MB`) | `576 ms` | `111712 ms` | **`113.25 s`** (`-9.05 s` vs M4 v2) | `4278 / 1865 MB` | Serious | `0.000%` |

`*` Includes `5.0 s` `ForegroundMonitor.waitUntilActive` wait while the screen was asleep during `devicectl` launch (actual Metal readers ran in `0.5–0.9 s` for `moss`/`qwen`, `1.4 s` for `wan`). All outputs visually inspected; every wave passed `IDLE_AUDIT` (`cpu=0.000%–0.033%`, `idleTimerDisabled=false`, `0%` battery delta).

### Key Fixes Verified Live
- `ModelDownloader.sha256Hex()`: Streaming POSIX `Darwin.open`/`F_NOCACHE`/`Darwin.read` 1 MB SHA-256 verification.
- `AnimaMetalError`: Conformed to `LocalizedError` so native engine messages surface cleanly in UI and logs.
- Fibo (`mtl_readers.mm`): Set `mtmd_input_text.text_len = prompt.size()` to fix `mtmd_tokenize` error `1`.
- Qwen (`mtl_readers.mm`): Added `abort_callback` early stop once all tapped rows are captured (preventing BLAS `ggml_backend_blas_mul_mat` from allocating `2.49 GB` FP32 for unused `output.weight`) plus `n_ubatch = 31` for large non-tapped CPU readers.
