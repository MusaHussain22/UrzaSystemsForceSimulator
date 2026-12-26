#!/bin/bash
# Helmet Electrode Pusher - launcher for macOS and Linux.
#
# Double-click it in Finder (macOS) or run it from a terminal:
#     ./Start-Helmet-Pusher.command [--port 8765] [--no-browser]
#     ./Start-Helmet-Pusher.command --check      set everything up, do not start the app
#
# What it does:
#   1. finds a Python that the CAD library (cadquery) has ready-made wheels for,
#   2. creates a private environment in .venv next to this file (first run only),
#   3. runs "pip install -r requirements.txt" - only on the first run or after
#      requirements.txt changed,
#   4. starts the app:  python -m pusher.server   (opens your browser).
#
# Python versions (checked on PyPI, December 2026): cadquery 2.8 needs Python >= 3.11 and
# cadquery-ocp 7.9.3.1.1 has wheels for CPython 3.10 - 3.14 on macOS 11+ (Intel and Apple
# silicon) and Linux (x86_64 / aarch64, glibc 2.31+).  So 3.11 - 3.14 work; 3.13 is the
# version the app was tested with and is tried first, 3.14 last.
# Works with bash 3.2 (the one macOS ships).

PREFERRED_MINORS="13 12 11 14"
VENV_DIR=".venv"
STAMP="$VENV_DIR/requirements.installed.txt"

# Exit code 0 when the interpreter can run the app, otherwise 1 (prints the reason).
PY_CHECK='
import platform, struct, sys
v = sys.version_info[:2]
why = ""
if not ((3, 11) <= v <= (3, 14)):
    why = "Python %d.%d (need 3.11 - 3.14)" % v
elif struct.calcsize("P") != 8:
    why = "32-bit Python (need 64-bit)"
elif sys.platform == "darwin":
    rel = platform.mac_ver()[0] or "0"
    if int(rel.split(".")[0]) < 11:
        why = "macOS %s (the CAD library needs macOS 11 or newer)" % rel
elif sys.platform.startswith("linux"):
    if platform.machine().lower() not in ("x86_64", "amd64", "aarch64", "arm64"):
        why = "CPU %s (wheels exist for x86_64 and aarch64 only)" % platform.machine()
if why:
    print(why)
    sys.exit(1)
print("%d.%d.%d" % sys.version_info[:3])
'

CHECK_ONLY=0
ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--check" ]; then
        CHECK_ONLY=1
    else
        ARGS+=("$arg")
    fi
done

pause_if_window() {
    # Keep a double-clicked Terminal window readable.
    if [ -t 0 ] && [ -t 1 ]; then
        printf '\nPress Return to close this window. '
        read -r _ || true
    fi
}

fail() {
    printf '\n%s\n' "----------------------------------------------------------------"
    printf '%s\n' "$@"
    printf '%s\n' "----------------------------------------------------------------"
    pause_if_window
    exit 1
}

say() { printf '%s\n' "$*"; }

# --- 0. work in the folder this file is in (it may contain spaces) -----------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
if [ -z "$SCRIPT_DIR" ] || ! cd "$SCRIPT_DIR"; then
    fail "Could not open the folder this launcher is in."
fi
if [ ! -f "requirements.txt" ] || [ ! -d "pusher" ]; then
    fail "This launcher must stay in the Helmet Pusher folder" \
         "(next to requirements.txt and the 'pusher' folder)." \
         "Current folder: $SCRIPT_DIR"
fi

# A stray PYTHONHOME / PYTHONPATH would leak another installation into the private one.
unset PYTHONHOME PYTHONPATH

OS_NAME="$(uname -s 2>/dev/null || echo unknown)"

# --- 1. find a suitable Python ------------------------------------------------------------
REJECTED=""

py_ok() {
    # $1 = interpreter path; sets PY_VERSION on success, appends to REJECTED otherwise.
    local out
    out="$("$1" -c "$PY_CHECK" 2>/dev/null)"
    if [ $? -eq 0 ] && [ -n "$out" ]; then
        PY_VERSION="$out"
        return 0
    fi
    if [ -n "$out" ]; then
        REJECTED="${REJECTED}    $1: ${out}
"
    fi
    return 1
}

usable_path() {
    # Skip Apple's /usr/bin/python3 stub when the developer tools are missing: running it
    # only pops up an "install the command line developer tools" dialog.
    if [ "$OS_NAME" = "Darwin" ] && [ "$1" = "/usr/bin/python3" ]; then
        xcode-select -p >/dev/null 2>&1 || return 1
    fi
    [ -x "$1" ]
}

find_python() {
    local minor dir cand name
    # Finder starts scripts with a short PATH; add the usual install locations.
    local extra_dirs="/opt/homebrew/bin /usr/local/bin $HOME/.local/bin"
    for minor in $PREFERRED_MINORS; do
        cand="$(command -v "python3.$minor" 2>/dev/null)"
        if [ -n "$cand" ] && usable_path "$cand" && py_ok "$cand"; then PYTHON="$cand"; return 0; fi
        for dir in "/Library/Frameworks/Python.framework/Versions/3.$minor/bin" $extra_dirs; do
            cand="$dir/python3.$minor"
            if usable_path "$cand" && py_ok "$cand"; then PYTHON="$cand"; return 0; fi
        done
    done
    for name in python3 python; do
        cand="$(command -v "$name" 2>/dev/null)"
        if [ -n "$cand" ] && usable_path "$cand" && py_ok "$cand"; then PYTHON="$cand"; return 0; fi
    done
    return 1
}

VENV_PY="$VENV_DIR/bin/python"
NEED_VENV=1
if [ -x "$VENV_PY" ]; then
    if py_ok "$VENV_PY"; then
        NEED_VENV=0
    else
        say "The existing $VENV_DIR no longer works (Python removed or updated?). Rebuilding it."
        REJECTED=""
    fi
fi

if [ "$NEED_VENV" -eq 1 ]; then
    PYTHON=""
    if ! find_python; then
        if [ "$OS_NAME" = "Darwin" ]; then
            HOWTO="Install Python 3.13 from https://www.python.org/downloads/macos/
  (the 'macOS 64-bit universal2 installer' works on Intel and Apple-silicon Macs),
  then double-click this file again."
        else
            HOWTO="Install Python 3.13 (3.11 - 3.14 all work), for example
  Debian/Ubuntu:  sudo apt install python3 python3-venv
  or from https://www.python.org/downloads/ , then run this file again."
        fi
        if [ -n "$REJECTED" ]; then
            FOUND="Python found on this computer but not usable:
$REJECTED"
        else
            FOUND="No Python 3 was found on this computer."
        fi
        fail "Helmet Pusher needs 64-bit Python 3.11, 3.12, 3.13 or 3.14." \
             "(Those are the versions the CAD library 'cadquery' provides ready-made" \
             " packages for; 3.13 is recommended.)" \
             "" \
             "$FOUND" \
             "$HOWTO"
    fi
    say "Using Python $PY_VERSION ($PYTHON)"
    say "Creating the private environment in $VENV_DIR (first run only) ..."
    if ! "$PYTHON" -m venv --clear "$VENV_DIR"; then
        fail "Could not create the Python environment in $VENV_DIR." \
             "On Debian/Ubuntu install the venv module first:  sudo apt install python3-venv" \
             "Also check that you may write to this folder: $SCRIPT_DIR"
    fi
    rm -f "$STAMP"
    if ! py_ok "$VENV_PY"; then
        fail "The new environment in $VENV_DIR does not start. Delete the $VENV_DIR folder and try again."
    fi
else
    say "Using Python $PY_VERSION ($VENV_DIR)"
fi

# --- 2. install the libraries when requirements.txt changed --------------------------------
if [ -f "$STAMP" ] && cmp -s "requirements.txt" "$STAMP"; then
    say "Libraries are up to date."
else
    say "Installing the libraries (numpy, scipy, shapely, cadquery)."
    say "This downloads about 1 GB the first time and can take several minutes ..."
    "$VENV_PY" -m pip install --disable-pip-version-check --upgrade pip >/dev/null 2>&1 \
        || say "(could not update pip itself; continuing with the bundled one)"
    if ! "$VENV_PY" -m pip install --disable-pip-version-check -r "requirements.txt"; then
        fail "Installing the libraries failed (see the messages above)." \
             "Usual causes: no internet connection, a proxy / firewall blocking pypi.org," \
             "or a full disk. Fix that and start this file again; it continues where it stopped."
    fi
    if ! cp "requirements.txt" "$STAMP"; then
        say "(could not write $STAMP; the libraries will be checked again next time)"
    fi
    say "Libraries installed."
fi

# --- 3. start the app ----------------------------------------------------------------------
if [ "$CHECK_ONLY" -eq 1 ]; then
    say "Check finished: everything is set up. Start without --check to run the app:"
    say "    \"$VENV_PY\" -m pusher.server"
    exit 0
fi

say ""
say "Starting Helmet Pusher. Leave this window open while you use the app;"
say "press Ctrl+C here (or close the window) to stop it."
say ""
"$VENV_PY" -m pusher.server ${ARGS[@]+"${ARGS[@]}"}
STATUS=$?
# 130 = stopped with Ctrl+C, which is the normal way to quit.
if [ "$STATUS" -ne 0 ] && [ "$STATUS" -ne 130 ]; then
    fail "Helmet Pusher stopped with an error (code $STATUS). The messages above say why." \
         "If it says the port is in use, the app may already be running in another window."
fi
exit 0
