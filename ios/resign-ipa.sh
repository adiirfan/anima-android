#!/usr/bin/env bash
# resign-ipa.sh — Re-sign an unsigned Anima iOS IPA on macOS with your own Apple Developer profile.
#
# Usage:
#   ./resign-ipa.sh <unsigned.ipa> \
#     --profile <path.mobileprovision> \
#     --identity "<codesign identity or SHA-1>" \
#     [--bundle-id <com.yourname.anima>] \
#     [--increased-memory] \
#     [--output <signed.ipa>] \
#     [--install <DEVICE_UDID>]
#
# Pass --increased-memory when using a paid Apple Developer provisioning profile that has
# BOTH "Increased Memory Limit" and "Extended Virtual Addressing" enabled on an explicit App ID.
# That raises the iOS Jetsam RAM cap (~3.35 GB -> ~6.0 GiB on 12 GB iPhones).
set -euo pipefail

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  usage
fi

IPA_IN="$1"
shift

PROFILE=""
IDENTITY=""
OVERRIDE_BID=""
INCREASED_MEM=0
IPA_OUT=""
INSTALL_UDID=""

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"; shift 2 ;;
    --identity)
      IDENTITY="${2:-}"; shift 2 ;;
    --bundle-id)
      OVERRIDE_BID="${2:-}"; shift 2 ;;
    --increased-memory)
      INCREASED_MEM=1; shift ;;
    --output)
      IPA_OUT="${2:-}"; shift 2 ;;
    --install)
      INSTALL_UDID="${2:-}"; shift 2 ;;
    -h|--help)
      usage ;;
    *)
      echo "Unknown option: $1" >&2
      usage ;;
  esac
done

[ -f "$IPA_IN" ] || { echo "Input IPA not found: $IPA_IN" >&2; exit 1; }
[ -f "$PROFILE" ] || { echo "Provisioning profile not found: $PROFILE" >&2; exit 1; }
[ -n "$IDENTITY" ] || { echo "Missing --identity (check: security find-identity -v -p codesigning)" >&2; exit 1; }

if [ -z "$IPA_OUT" ]; then
  stem="${IPA_IN%.ipa}"
  IPA_OUT="${stem}-signed.ipa"
fi

# Resolve absolute paths before working inside temp dir.
IPA_IN="$(cd "$(dirname "$IPA_IN")" && pwd)/$(basename "$IPA_IN")"
PROFILE="$(cd "$(dirname "$PROFILE")" && pwd)/$(basename "$PROFILE")"
mkdir -p "$(dirname "$IPA_OUT")"
IPA_OUT="$(cd "$(dirname "$IPA_OUT")" && pwd)/$(basename "$IPA_OUT")"

WORK="$(mktemp -d -t anima-resign.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

echo "Unpacking $IPA_IN ..."
ditto -x -k "$IPA_IN" "$WORK/unpack"
APP="$WORK/unpack/Payload/Anima.app"
[ -d "$APP" ] || { echo "Invalid IPA: Payload/Anima.app not found." >&2; exit 1; }

PROF_PLIST="$WORK/profile.plist"
ENT_PLIST="$WORK/entitlements.plist"
security cms -D -i "$PROFILE" > "$PROF_PLIST"

BUNDLE_ID="$(python3 - "$PROF_PLIST" "$ENT_PLIST" "$OVERRIDE_BID" "$INCREASED_MEM" <<'PY'
import plistlib, sys

prof_path, ent_path, override_bid, inc_mem_str = sys.argv[1:5]
inc_mem = inc_mem_str == "1"

with open(prof_path, "rb") as f:
    prof = plistlib.load(f)

ent = dict(prof.get("Entitlements", {}))
app_id = ent.get("application-identifier", "")
if "." not in app_id:
    sys.exit(f"ERROR: Invalid application-identifier in profile: {app_id!r}")
team_prefix, prof_bid = app_id.split(".", 1)

if prof_bid == "*" or "*" in prof_bid:
    if inc_mem:
        sys.exit(
            "ERROR: --increased-memory requires an explicit App ID (not a wildcard profile).\n"
            "In Apple Developer Portal:\n"
            "  1. Certificates, Identifiers & Profiles -> Identifiers -> create an explicit App ID (e.g. com.yourname.anima)\n"
            "  2. Under Capabilities, enable BOTH:\n"
            "       - Increased Memory Limit\n"
            "       - Extended Virtual Addressing\n"
            "  3. Profiles -> generate an iOS App Development (or Ad Hoc) provisioning profile for that App ID + your device UDID.\n"
            "  4. Re-run resign-ipa.sh with that .mobileprovision file."
        )
    if not override_bid:
        sys.exit(f"ERROR: Profile is wildcard ({app_id}); pass --bundle-id com.yourname.anima.")
    final_bid = override_bid
    ent["application-identifier"] = f"{team_prefix}.{final_bid}"
else:
    if override_bid and override_bid != prof_bid:
        sys.exit(f"ERROR: --bundle-id ({override_bid}) does not match explicit profile App ID ({prof_bid}).")
    final_bid = prof_bid

if inc_mem:
    has_inc = ent.get("com.apple.developer.kernel.increased-memory-limit") is True
    has_eva = ent.get("com.apple.developer.kernel.extended-virtual-addressing") is True
    if not (has_inc and has_eva):
        missing = []
        if not has_inc:
            missing.append("Increased Memory Limit (com.apple.developer.kernel.increased-memory-limit)")
        if not has_eva:
            missing.append("Extended Virtual Addressing (com.apple.developer.kernel.extended-virtual-addressing)")
        sys.exit(
            "ERROR: Provisioning profile is missing required capability(ies) for --increased-memory:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + "\n\nEnable both on your App ID in Apple Developer Portal, regenerate the .mobileprovision, and try again."
        )

with open(ent_path, "wb") as f:
    plistlib.dump(ent, f, fmt=plistlib.FMT_XML)

print(final_bid)
PY
)"

echo "Resolved Bundle ID: $BUNDLE_ID"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $BUNDLE_ID" "$APP/Info.plist"

# Remove any old signature and embed the user's provisioning profile.
rm -rf "$APP/_CodeSignature" "$APP/embedded.mobileprovision" "$APP/SC_Info"
cp "$PROFILE" "$APP/embedded.mobileprovision"

# Re-sign any embedded dynamic frameworks or dylibs inside out.
if [ -d "$APP/Frameworks" ]; then
  while IFS= read -r -d '' item; do
    echo "Signing nested binary: $(basename "$item")"
    codesign --force --sign "$IDENTITY" --timestamp=none "$item"
  done < <(find "$APP/Frameworks" -maxdepth 2 \( -name "*.framework" -o -name "*.dylib" \) -print0)
fi

echo "Signing Payload/Anima.app ..."
codesign --force --sign "$IDENTITY" \
  --entitlements "$ENT_PLIST" \
  --timestamp=none \
  --generate-entitlement-der \
  "$APP"

echo "Verifying signature ..."
codesign --verify --deep --strict "$APP"

echo "=== Applied Entitlements ==="
codesign -d --entitlements :- "$APP" 2>/dev/null || true
echo "============================"

echo "Repacking $IPA_OUT ..."
(cd "$WORK/unpack" && ditto -c -k --sequesterRsrc --keepParent Payload "$IPA_OUT")
ls -lh "$IPA_OUT"
echo "Signed IPA written to: $IPA_OUT"

if [ -n "$INSTALL_UDID" ]; then
  echo "Installing on device $INSTALL_UDID ..."
  xcrun devicectl device install app --device "$INSTALL_UDID" "$APP"
  echo "Installed $BUNDLE_ID on $INSTALL_UDID"
fi
