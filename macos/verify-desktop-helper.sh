#!/usr/bin/env bash

set -euo pipefail

HELPER_APP=${1:?Usage: macos/verify-desktop-helper.sh HELPER_APP}
EXPECTED_ID="chat.mindroom.desktophelper"
EXECUTABLE="$HELPER_APP/Contents/MacOS/MindRoom Desktop Helper"

if [[ ! -x "$EXECUTABLE" ]]; then
    echo "Desktop helper executable is missing: $EXECUTABLE" >&2
    exit 1
fi
IDENTIFIER=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$HELPER_APP/Contents/Info.plist")
if [[ "$IDENTIFIER" != "$EXPECTED_ID" ]]; then
    echo "Desktop helper bundle identifier is $IDENTIFIER; expected $EXPECTED_ID." >&2
    exit 1
fi
if [[ -d "$HELPER_APP/Contents/Library/LaunchServices" ]]; then
    echo "Desktop helper unexpectedly contains a registered launch service." >&2
    exit 1
fi
PROFILE="$HELPER_APP/Contents/embedded.provisionprofile"
if [[ -e "$PROFILE" || -L "$PROFILE" ]]; then
    echo "Desktop helper must not embed a provisioning profile." >&2
    exit 1
fi
codesign --verify --deep --strict "$HELPER_APP"
codesign -d --entitlements - --xml "$HELPER_APP" | python3 -c '
import plistlib
import sys

data = sys.stdin.buffer.read()
entitlements = plistlib.loads(data) if data.strip() else {}
for key in ("keychain-access-groups", "com.apple.application-identifier", "com.apple.developer.team-identifier"):
    if key in entitlements:
        sys.exit(f"Desktop helper must not have the {key} entitlement.")
'

while IFS= read -r -d '' binary; do
    if file "$binary" | grep -q "Mach-O"; then
        lipo "$binary" -verify_arch arm64
    fi
done < <(find "$HELPER_APP/Contents" -type f -print0)

echo "Verified fixed desktop helper identity: $EXPECTED_ID"
