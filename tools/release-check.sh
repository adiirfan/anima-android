#!/bin/bash
# The release check. tools/publish-app.sh refuses to publish a commit that has not passed it.
#   tools/release-check.sh [phone serial ...]      (no serials: every phone on the cable)
# 1. the quick checks (no phone): unit tests, including "every downloadable model is on the Create menu"
# 2. every model download link answers, with the right files and sizes (tools/check-downloads.py)
# 3. on each phone: installs this build and runs androidTest/ReleaseCheck, which taps through the app: every page,
#    every model in the menu, a picture from each downloaded model, picture edits and Wan, Anima's guide and 4x,
#    chat answering and drawing from its card, the gallery, and the theme. It removes everything it added.
# A pass is written to build/release-check/<commit>.pass, which names the phones it ran on.
set -e
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Commit your changes first: the check must cover exactly the code that gets published."; exit 1
fi
HEAD=$(git rev-parse HEAD)
OUT=build/release-check; mkdir -p $OUT
LOG=$OUT/$HEAD.log; : > $LOG

echo "== 1. quick checks and build"
# stamped with a build number: a plain build is versionCode 1, and install -r silently keeps any newer test build
# already on the phone, so the check would run the wrong app
./gradlew testDebugUnitTest assembleDebug assembleDebugAndroidTest -PappBuild=$(date +%s) -q 2>&1 | tee -a $LOG | grep -E "^e:|FAILED|tests completed" || true
[ "${PIPESTATUS[0]}" = 0 ] || { echo "FAILED: the quick checks or the build (see $LOG)"; exit 1; }

echo "== 2. download links"
python3 -I tools/check-downloads.py | tee -a $LOG | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || { echo "FAILED: a model download is broken"; exit 1; }

echo "== 3. on the phone"
PHONES=("$@"); [ ${#PHONES[@]} = 0 ] && mapfile -t PHONES < <(adb devices | awk 'NR>1 && $2=="device" {print $1}')
[ ${#PHONES[@]} = 0 ] && { echo "FAILED: no phone on the cable. The on-phone check is part of every release."; exit 1; }
APP=app/build/outputs/apk/debug/app-debug.apk
TEST=app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
for P in "${PHONES[@]}"; do
  NAME=$(adb -s $P shell getprop ro.product.model | tr -d '\r')
  echo "-- $NAME ($P)"
  # never cut into a picture being drawn
  if adb -s $P shell dumpsys activity services com.anima.npu | grep -q QueueService; then
    echo "FAILED: Anima is drawing on $NAME; try again when its queue is empty"; exit 1
  fi
  adb -s $P install -r $APP | grep -q Success || { echo "FAILED: could not install the app on $NAME"; exit 1; }   # -r keeps the downloaded models
  adb -s $P install -r $TEST | grep -q Success || { echo "FAILED: could not install the check on $NAME"; exit 1; }
  # One check at a time, the phone resting before each until its skin is back under REST_C (default 37 C, below its
  # first throttling step at 38): one long run took the Fold to 63 C and its device protection killed the app.
  # Checks that passed are listed in $OUT/$HEAD.$P.done, so a run that stopped picks up at the first one not passed.
  # CARRY=<commit> starts from that commit's list (say why in the commit that changes things since; it is noted in
  # the pass file).
  DONE=$OUT/$HEAD.$P.done; touch $DONE
  if [ -n "${CARRY:-}" ] && [ -f $OUT/$CARRY.$P.done ]; then
    sort -u $OUT/$CARRY.$P.done $DONE -o $DONE; echo "carried $(wc -l < $OUT/$CARRY.$P.done) passed checks from $CARRY"
  fi
  : > $OUT/$HEAD.$P.txt
  for T in $(grep -oE "@Test fun [a-z0-9_]+[A-Za-z0-9_]*" app/src/androidTest/java/com/anima/npu/ReleaseCheck.kt | awk '{print $3}' | LC_ALL=C sort); do
    if grep -qx "$T" $DONE; then echo "   $T: passed before"; continue; fi
    t0=$(date +%s)
    while :; do
      C=$(adb -s $P shell dumpsys thermalservice | sed -n '/Current temperatures from HAL/,/Current cooling/p' \
          | grep -oE "mValue=[0-9.]+, mType=3" | grep -oE "[0-9.]+" | head -1)
      [ -z "$C" ] && break
      awk -v c=$C -v r=${REST_C:-37} 'BEGIN{exit !(c <= r)}' && break
      [ $(( $(date +%s) - t0 )) -gt ${REST_MAX:-2400} ] && { echo "FAILED: $NAME still at $C C after $(( ${REST_MAX:-2400} / 60 )) min of rest"; exit 1; }
      sleep 30
    done
    echo "   $T: starting at ${C:-?} C after $(( $(date +%s) - t0 )) s of rest"
    adb -s $P logcat -c
    adb -s $P shell am instrument -w -e class com.anima.npu.ReleaseCheck#$T \
      com.anima.npu.test/androidx.test.runner.AndroidJUnitRunner 2>&1 | tee -a $OUT/$HEAD.$P.txt > $OUT/$HEAD.$P.last.txt
    adb -s $P logcat -d -s ReleaseCheck:I | tee -a $LOG | grep -E "done in|no |nothing" || true
    if ! grep -q "^OK (" $OUT/$HEAD.$P.last.txt; then tail -15 $OUT/$HEAD.$P.last.txt; echo "FAILED on $NAME: $T (see $OUT/$HEAD.$P.txt)"; exit 1; fi
    echo $T >> $DONE
  done
  echo "$NAME $P $(date -Is)${CARRY:+ (checks carried from $CARRY)}" >> $OUT/$HEAD.pass.tmp
done
mv $OUT/$HEAD.pass.tmp $OUT/$HEAD.pass
echo "PASSED: $(git log --oneline -1) on ${#PHONES[@]} phone(s)"
