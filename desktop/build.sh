#!/bin/bash
# Builds the double-click programs for Windows and Linux. Runs on Linux; needs uv, gcc, mingw-w64 and curl.
#   BUILD=/folder/with/8/GB ./build.sh [windows] [linux]      default: both. Result: $BUILD/out/linux and $BUILD/out/windows
# Each folder = a portable Python (python-build-standalone) + the packages of this environment at the same versions
# (PyTorch for the CPU) + the app. The Windows packages are the official Windows wheels, only unpacked here.
set -euo pipefail
export PATH=/usr/bin:/bin:$HOME/.local/bin      # the system compiler, not a cross-compiler that may come first
HERE=$(cd "$(dirname "$0")" && pwd); APP=$HERE/..; BUILD=${BUILD:-$HERE/../../standalone}; WORK=$BUILD/work; OUT=$BUILD/out
VENV=${VENV:-$HERE/../.venv}; CURL=/usr/bin/curl
PYTHON=3.14.11; RELEASE=20261215
SOURCE=https://github.com/astral-sh/python-build-standalone/releases/download/$RELEASE
mkdir -p "$WORK" "$OUT"; cd "$WORK"
export UV_CACHE_DIR=$WORK/uv-cache TMPDIR=$WORK/tmp UV_LINK_MODE=copy; mkdir -p "$TMPDIR"

version() { "$VENV/bin/python" -c "from importlib.metadata import version as v; print(v('$1'))"; }
# same versions as the environment the app was tested in, except what is replaced or left out below
"$VENV/bin/pip" freeze 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' | grep -viE '^(torch|torchvision|opencv)' > constraints.txt
cat > overrides.txt <<END
opencv-python ; python_version < "3"
polars ; python_version < "3"
matplotlib ; python_version < "3"
ultralytics-platform ; python_version < "3"
nvidia-ml-py ; python_version < "3"
END
cat > wanted.txt <<END
torch==$(version torch)
torchvision==$(version torchvision)
opencv-python-headless==$(version opencv-python)
$(grep -vE '^(torch|#)' "$APP/requirements.txt")
END

[ -f SHA256SUMS ] || $CURL -fsSL -o SHA256SUMS "$SOURCE/SHA256SUMS"
portable_python() {   # $1 = platform, $2 = target folder
    local file=cpython-$PYTHON+$RELEASE-$1-install_only_stripped.tar.gz
    [ -f "$file" ] || $CURL -fSL --retry 5 -o "$file" "$SOURCE/${file/+/%2B}"
    grep -F " $file" SHA256SUMS | sha256sum -c -
    rm -rf unpacked; mkdir unpacked; tar -xzf "$file" -C unpacked
    mv unpacked/python "$2"
}

slim() {   # $1 = site-packages: headers, import libraries and test suites are not needed to run the app
    rm -rf "$1"/torch/{include,share,test,bin/protoc*} "$1"/{bin,Scripts,pip,pip-*,uv,uv-*}
    find "$1" -name '*.lib' -delete
    rm -rf "$1"/torch/testing/_internal/distributed "$1"/torch/ao/pruning/_experimental \
           "$1"/torch/_inductor/kernel/vendored_templates "$1"/torch/_inductor/codegen/cutlass/lib_extensions
    # PyTorch's licences lie in very deep folders, which Windows may refuse to unpack: the same texts in one file
    local licenses; for licenses in "$1"/torch-*.dist-info/licenses; do
        (cd "$licenses" && find . -type f | sort | while read -r f; do printf '\n===== %s =====\n' "$f"; cat "$f"; done) > "$1/torch_licenses.txt"
        rm -rf "$licenses"
    done
    for package in numpy scipy sklearn pandas sympy networkx joblib mpmath; do
        find "$1/$package" -type d -name tests -prune -exec rm -rf {} + 2>/dev/null || true
    done
}

app_files() {   # $1 = target folder
    mkdir -p "$1/app/models" "$1/app/web"
    cp "$APP"/{tooth_pipeline,side_view,treatment_rules,train_photo_model}.py "$APP"/{photo_model.pt,recommender.pkl} "$1/app/"
    cp "$APP"/models/* "$1/app/models/"; cp -r "$APP"/web/{engine.py,server.py,static} "$1/app/web/"
    cp "$HERE"/{launcher.py,icon.png,window_logo.png,university_logo.png} "$1/app/"
}

compile_all() {   # ready-made .pyc files, valid whatever the unpacked files' dates are: a much faster first start
    "$LINUX_PYTHON" -m compileall -q -j 0 --invalidation-mode unchecked-hash "$@" >/dev/null 2>&1 || true
    # Windows allows 260 characters for a whole path: leave room for the folder the user puts this in
    (cd "$OUT/$target" && find . -name '*.pyc' | awk 'length > 142' | tr '\n' '\0' | xargs -0r rm)
}

targets=${*:-linux windows}
rm -rf host; portable_python x86_64-unknown-linux-gnu host; LINUX_PYTHON=$WORK/host/bin/python3

for target in $targets; do
    if [ "$target" = linux ]; then
        folder=$OUT/linux/OralInsight_app; rm -rf "$folder"; mkdir -p "$folder"
        portable_python x86_64-unknown-linux-gnu "$folder/runtime"
        site=$folder/runtime/lib/python3.14/site-packages
        uv pip install --quiet --python "$folder/runtime/bin/python3" --break-system-packages --only-binary :all: --target "$site" \
            --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
            --constraint constraints.txt --override overrides.txt -r <(sed -E 's/^(torch(vision)?==.*)/\1+cpu/' wanted.txt)
        rm -rf "$folder"/runtime/{include,share}
        /usr/bin/gcc -O2 -static -no-pie -s -o "$folder/OralInsight" "$HERE/start_linux.c"
        lib=$folder/runtime/lib/python3.14
    else
        folder=$OUT/windows/OralInsight_app; rm -rf "$folder"; mkdir -p "$folder"
        portable_python x86_64-pc-windows-msvc "$folder/runtime"
        site=$folder/runtime/Lib/site-packages
        uv pip install --quiet --python "$LINUX_PYTHON" --python-platform x86_64-pc-windows-msvc --python-version 3.14 --only-binary :all: \
            --target "$site" --constraint constraints.txt --override overrides.txt -r wanted.txt
        # Microsoft's C++ runtime, so that the "Visual C++ Redistributable" need not be installed
        rm -rf msvc; uv pip install --quiet --python "$LINUX_PYTHON" --python-platform x86_64-pc-windows-msvc --python-version 3.14 \
            --only-binary :all: --target msvc msvc-runtime
        find msvc -iname '*.dll' -exec cp -n {} "$folder/runtime/" \;
        rm -rf "$folder"/runtime/{include,libs}
        (cd "$HERE" && x86_64-w64-mingw32-windres start_windows.rc -O coff -o "$WORK/res.o")
        x86_64-w64-mingw32-gcc -O2 -s -municode -mwindows -o "$folder/OralInsight.exe" "$HERE/start_windows.c" "$WORK/res.o"
        lib=$folder/runtime/Lib
    fi
    slim "$site"
    rm -rf "$lib"/{test,idlelib,ensurepip,turtledemo}
    app_files "$folder"
    cp "$HERE/README_standalone.txt" "$folder/README.txt"
    compile_all "$lib" "$folder/app"
    if [ "$target" = windows ]; then sed -i 's/$/\r/' "$folder/README.txt"; fi
    echo "$target: $(du -sm "$folder" | cut -f1) MB, $(find "$folder" -type f | wc -l) files, longest path $(cd "$OUT/$target" && find OralInsight_app -type f | awk '{ if (length > n) n = length } END { print n }')"
done
