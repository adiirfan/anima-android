#!/usr/bin/env bash
# build-ios.sh [test|sim|device|ipa|archive|install [app_path]|paid-install]
# Builds, tests, archives, packages an unsigned IPA, or signs & installs Anima for iOS on macOS.
set -euo pipefail

CMD="${1:-archive}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

BID="${BID:-app.anima.ios}"
SIGN_HOME="${SIGN_HOME:-$ROOT/build/sign}"
ARCHIVE_PATH="${ARCHIVE_PATH:-$ROOT/build/Anima.xcarchive}"
IPA_OUT="${IPA_OUT:-$ROOT/build/Anima-iOS-unsigned.ipa}"
DD="${DD:-$ROOT/build/dd}"

detect_sim_id() {
  if [ -n "${SIM_ID:-}" ]; then
    echo "$SIM_ID"
    return
  fi
  python3 - <<'PY'
import json, subprocess, sys
data = json.loads(subprocess.check_output(["xcrun", "simctl", "list", "devices", "available", "-j"]))
for runtime, devs in sorted(data.get("devices", {}).items(), reverse=True):
    if "iOS" not in runtime:
        continue
    for d in devs:
        if "iPhone" in d.get("name", "") and d.get("isAvailable"):
            print(d["udid"])
            sys.exit(0)
sys.exit("No available iPhone Simulator found; set SIM_ID=<UDID>.")
PY
}

detect_device_id() {
  if [ -n "${DEVICE_ID:-}" ]; then
    echo "$DEVICE_ID"
    return
  fi
  python3 - <<'PY'
import json, os, subprocess, sys, tempfile
with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
    path = f.name
try:
    subprocess.check_call(
        ["xcrun", "devicectl", "list", "devices", "--json-output", path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    data = json.load(open(path))
    for d in data.get("result", {}).get("devices", []):
        props = d.get("deviceProperties", {})
        hw = d.get("hardwareProperties", {})
        conn = d.get("connectionProperties", {})
        if hw.get("platform") == "iOS" and hw.get("reality") == "physical":
            if conn.get("tunnelState") in ("connected", "available", None):
                udid = hw.get("udid") or d.get("identifier")
                if udid:
                    print(udid)
                    sys.exit(0)
    sys.exit("No connected physical iPhone found; set DEVICE_ID=<UDID>.")
finally:
    if os.path.exists(path):
        os.unlink(path)
PY
}

run_in_gui_or_direct() {
  local label_prefix="$1"
  local script_body="$2"
  local timeout_sec="${3:-600}"

  if [ -n "${SSH_CONNECTION:-}" ] || [ -n "${SSH_CLIENT:-}" ]; then
    local uidn
    uidn="$(id -u)"
    local label="${label_prefix}.$$"
    mkdir -p "$SIGN_HOME/agent"
    local script="$SIGN_HOME/agent/$label.sh"
    local plist="$SIGN_HOME/agent/$label.plist"
    local logf="$SIGN_HOME/agent/$label.log"
    printf '%s\n' "$script_body" > "$script"
    chmod +x "$script"
    cat > "$plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array><string>/bin/bash</string><string>-c</string><string>/bin/bash $script > $logf 2>&amp;1; echo \$? > $logf.rc</string></array>
<key>RunAtLoad</key><true/>
<key>LimitLoadToSessionType</key><string>Aqua</string>
</dict></plist>
PL
    launchctl bootstrap "gui/$uidn" "$plist"
    local t=0
    while [ ! -f "$logf.rc" ] && [ "$t" -lt "$timeout_sec" ]; do sleep 2; t=$((t+2)); done
    launchctl bootout "gui/$uidn/$label" 2>/dev/null || true
    rm -f "$plist" "$script"
    cat "$logf" 2>/dev/null || true
    local rc
    rc="$(cat "$logf.rc" 2>/dev/null || echo 99)"
    rm -f "$logf" "$logf.rc"
    [ "$rc" = "0" ] || return "$rc"
  else
    bash -euo pipefail -c "$script_body"
  fi
}

case "$CMD" in
  test)
    SID="$(detect_sim_id)"
    xcodebuild test \
      -project "$ROOT/Anima.xcodeproj" \
      -scheme Anima \
      -destination "platform=iOS Simulator,id=$SID" \
      -derivedDataPath "$DD"
    ;;
  sim)
    SID="$(detect_sim_id)"
    xcodebuild build \
      -project "$ROOT/Anima.xcodeproj" \
      -scheme Anima \
      -configuration Debug \
      -destination "platform=iOS Simulator,id=$SID" \
      -derivedDataPath "$DD"
    ;;
  device)
    xcodebuild build \
      -project "$ROOT/Anima.xcodeproj" \
      -scheme Anima \
      -configuration Release \
      -destination "generic/platform=iOS" \
      -derivedDataPath "$DD" \
      CODE_SIGNING_ALLOWED=NO \
      CODE_SIGNING_REQUIRED=NO \
      CODE_SIGN_IDENTITY="" \
      CODE_SIGN_ENTITLEMENTS="" \
      DEVELOPMENT_TEAM=""
    ;;
  ipa)
    rm -rf "$ROOT/build/ipa_stage" "$IPA_OUT" "$IPA_OUT.sha256"
    xcodebuild build \
      -project "$ROOT/Anima.xcodeproj" \
      -scheme Anima \
      -configuration Release \
      -destination "generic/platform=iOS" \
      -derivedDataPath "$DD" \
      CODE_SIGNING_ALLOWED=NO \
      CODE_SIGNING_REQUIRED=NO \
      CODE_SIGN_IDENTITY="" \
      CODE_SIGN_ENTITLEMENTS="" \
      DEVELOPMENT_TEAM="" \
      PRODUCT_BUNDLE_IDENTIFIER="$BID" \
      STRIP_INSTALLED_PRODUCT=YES \
      DEPLOYMENT_POSTPROCESSING=YES

    APP_SRC="$DD/Build/Products/Release-iphoneos/Anima.app"
    test -d "$APP_SRC" || { echo "App bundle not found: $APP_SRC" >&2; exit 1; }

    STAGE="$ROOT/build/ipa_stage"
    mkdir -p "$STAGE/Payload" "$(dirname "$IPA_OUT")"
    cp -R "$APP_SRC" "$STAGE/Payload/Anima.app"

    # Strip any signature, provisioning, or metadata leftovers so the IPA is strictly unsigned.
    rm -rf "$STAGE/Payload/Anima.app/_CodeSignature" \
           "$STAGE/Payload/Anima.app/embedded.mobileprovision" \
           "$STAGE/Payload/Anima.app/SC_Info"
    find "$STAGE/Payload/Anima.app" -name ".DS_Store" -delete

    if codesign -dv "$STAGE/Payload/Anima.app" >/dev/null 2>&1; then
      echo "ERROR: Payload/Anima.app is unexpectedly signed!" >&2
      exit 2
    fi
    if find "$STAGE/Payload/Anima.app" \( -name "_CodeSignature" -o -name "*.mobileprovision" \) | grep -q .; then
      echo "ERROR: Found residual signing artifact inside Payload/Anima.app!" >&2
      exit 3
    fi

    (cd "$STAGE" && ditto -c -k --sequesterRsrc --keepParent Payload "$IPA_OUT")
    rm -rf "$STAGE"
    (cd "$(dirname "$IPA_OUT")" && shasum -a 256 "$(basename "$IPA_OUT")" > "$(basename "$IPA_OUT").sha256")
    echo "Unsigned IPA created: $IPA_OUT"
    cat "$IPA_OUT.sha256"
    ls -lh "$IPA_OUT"
    ;;
  archive)
    rm -rf "$ARCHIVE_PATH"
    xcodebuild archive \
      -project "$ROOT/Anima.xcodeproj" \
      -scheme Anima \
      -configuration Release \
      -destination "generic/platform=iOS" \
      -archivePath "$ARCHIVE_PATH" \
      -derivedDataPath "$DD" \
      CODE_SIGNING_ALLOWED=NO \
      CODE_SIGNING_REQUIRED=NO \
      CODE_SIGN_IDENTITY="" \
      CODE_SIGN_ENTITLEMENTS="" \
      DEVELOPMENT_TEAM=""
    echo "Archive created: $ARCHIVE_PATH"
    ;;
  install)
    DID="$(detect_device_id)"
    APP_SRC="${2:-$ARCHIVE_PATH/Products/Applications/Anima.app}"
    test -d "$APP_SRC" || { echo "App bundle not found: $APP_SRC" >&2; exit 1; }
    PROF="${PROFILE:-$SIGN_HOME/current.mobileprovision}"
    test -f "$PROF" || { echo "Profile missing: $PROF (set PROFILE=/path/to/profile.mobileprovision)" >&2; exit 1; }
    OUT_DIR="$ROOT/build/signed"
    mkdir -p "$OUT_DIR"
    rm -rf "$OUT_DIR/Anima.app"
    cp -R "$APP_SRC" "$OUT_DIR/Anima.app"

    BODY="$(cat <<SG
#!/bin/bash
set -euo pipefail
security cms -D -i "$PROF" > "$OUT_DIR/profile.plist"
/usr/libexec/PlistBuddy -x -c "Print :Entitlements" "$OUT_DIR/profile.plist" > "$OUT_DIR/ent.plist"
HASH="\$(security find-identity -v -p codesigning | awk '/Apple Development/ {print \$2; exit}')"
[ -n "\$HASH" ] || { echo "No Apple Development cert in login keychain"; exit 3; }
TEAM_ID="\$(/usr/libexec/PlistBuddy -c "Print :com.apple.developer.team-identifier" "$OUT_DIR/ent.plist")"
/usr/libexec/PlistBuddy -c "Set :application-identifier \$TEAM_ID.$BID" "$OUT_DIR/ent.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $BID" "$OUT_DIR/Anima.app/Info.plist"
rm -rf "$OUT_DIR/Anima.app/_CodeSignature"
cp "$PROF" "$OUT_DIR/Anima.app/embedded.mobileprovision"
perl -e 'alarm 60; exec @ARGV' codesign --force --sign "\$HASH" --entitlements "$OUT_DIR/ent.plist" --timestamp=none "$OUT_DIR/Anima.app"
codesign --verify --strict "$OUT_DIR/Anima.app"
echo "SIGNED OK"
SG
)"
    run_in_gui_or_direct "app.anima.sign" "$BODY" 90
    xcrun devicectl device install app --device "$DID" "$OUT_DIR/Anima.app"
    echo "Installed $BID on $DID"
    ;;
  paid-install)
    TEAM_ID="${TEAM_ID:-$(defaults read com.apple.dt.Xcode IDEProvisioningTeamByIdentifier 2>/dev/null | awk -F'[=;" ]+' '/teamID/ {print $3; exit}' || true)}"
    if [ -z "$TEAM_ID" ]; then
      echo "TEAM_ID not set and not found in Xcode defaults." >&2
      echo "Usage: TEAM_ID=<YOUR_TEAM_ID> BID=<com.yourname.anima> [DEVICE_ID=<UDID>] ./build-ios.sh paid-install" >&2
      exit 1
    fi
    if [ "$BID" = "app.anima.ios" ]; then
      echo "Please set a unique Bundle ID with your Apple Developer account:" >&2
      echo "  TEAM_ID=$TEAM_ID BID=com.<yourname>.anima [DEVICE_ID=<UDID>] ./build-ios.sh paid-install" >&2
      exit 1
    fi
    DID="$(detect_device_id)"
    mkdir -p "$ROOT/build"
    APP="$DD/Build/Products/Release-iphoneos/Anima.app"

    BODY="$(cat <<SG
#!/bin/bash
set -euo pipefail
xcodebuild \
  -project "$ROOT/Anima.xcodeproj" \
  -scheme Anima \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -derivedDataPath "$DD" \
  DEVELOPMENT_TEAM="$TEAM_ID" \
  PRODUCT_BUNDLE_IDENTIFIER="$BID" \
  CODE_SIGN_STYLE=Automatic \
  CODE_SIGN_ENTITLEMENTS="Anima/AnimaRelease.entitlements" \
  -allowProvisioningUpdates \
  -allowProvisioningDeviceRegistration \
  build
echo "=== CODESIGN VERIFY ==="
codesign --verify --deep --strict "$APP"
echo "=== ENTITLEMENTS ==="
ENT_OUT="\$(codesign -d --entitlements :- "$APP" 2>/dev/null)"
echo "\$ENT_OUT"
echo "\$ENT_OUT" | grep -q "<key>com.apple.developer.kernel.increased-memory-limit</key>" || { echo "MISSING increased-memory-limit in codesign entitlements" >&2; exit 11; }
echo "\$ENT_OUT" | grep -q "<key>com.apple.developer.kernel.extended-virtual-addressing</key>" || { echo "MISSING extended-virtual-addressing in codesign entitlements" >&2; exit 12; }
python3 - "$APP" "$TEAM_ID.$BID" "$DID" <<'PY'
import plistlib, subprocess, sys
app, expected_appid, device_id = sys.argv[1], sys.argv[2], sys.argv[3]
ent_xml = subprocess.check_output(["codesign", "-d", "--entitlements", ":-", app], stderr=subprocess.DEVNULL)
ent = plistlib.loads(ent_xml)
assert ent.get("com.apple.developer.kernel.increased-memory-limit") is True, f"increased-memory-limit not True: {ent}"
assert ent.get("com.apple.developer.kernel.extended-virtual-addressing") is True, f"extended-virtual-addressing not True: {ent}"
assert ent.get("application-identifier") == expected_appid, f"application-identifier mismatch: {ent.get('application-identifier')} != {expected_appid}"
prof_xml = subprocess.check_output(["security", "cms", "-D", "-i", f"{app}/embedded.mobileprovision"], stderr=subprocess.DEVNULL)
prof = plistlib.loads(prof_xml)
pent = prof.get("Entitlements", {})
assert pent.get("com.apple.developer.kernel.increased-memory-limit") is True, f"profile missing increased-memory-limit: {pent}"
assert pent.get("com.apple.developer.kernel.extended-virtual-addressing") is True, f"profile missing extended-virtual-addressing: {pent}"
devs = prof.get("ProvisionedDevices", [])
assert device_id in devs, f"device {device_id} not in ProvisionedDevices: {devs}"
print(f"PROFILE VERIFIED: name={prof.get('Name')} appid={pent.get('application-identifier')} devices={len(devs)} exp={prof.get('ExpirationDate')}")
PY
echo "PAID BUILD VERIFIED OK"
SG
)"
    run_in_gui_or_direct "app.anima.paidbuild" "$BODY" 600
    xcrun devicectl device install app --device "$DID" "$APP"
    echo "Installed paid-entitlement $BID ($TEAM_ID) on $DID"
    ;;
  *)
    echo "Usage: $0 [test|sim|device|ipa|archive|install [app_path]|paid-install]" >&2
    exit 1
    ;;
esac
