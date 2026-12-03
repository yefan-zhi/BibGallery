#!/bin/bash
# Run the BibGallery service at login (launchd). Re-run to update; `--uninstall` to remove.
set -e
LABEL=com.bibgallery.service
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${BIBGALLERY_PYTHON:-$HOME/miniconda3/envs/bibgallery/bin/python}"
LOG="$HOME/Library/Logs/bibgallery.log"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
# the job's name before it was com.bibgallery.service
launchctl bootout "gui/$(id -u)/com.yefan.bibgallery" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/com.yefan.bibgallery.plist"
if [ "$1" == "--uninstall" ]; then rm -f "$PLIST"; echo "removed"; exit 0; fi
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>$PY</string><string>$ROOT/server/run.py</string></array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>20</integer>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict></plist>
PL
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed: $PLIST (log: $LOG)"
