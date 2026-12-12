#!/bin/sh
# Prepare pinned native build tools and model data inside this checkout.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
MANIFEST="$ROOT/scripts/model-manifest.json"
REPOSITORY=SteelmanLabs/Dexter-1-0.8B
REVISION=96ffac45378292ec2ec1eb1964e5667a7edd8b10
BASE="$ROOT/models/Dexter-1-0.8B-$REVISION"

fail() { echo "Setup stopped: $*" >&2; exit 1; }
field() { plutil -extract "$1" raw -o - "$MANIFEST"; }
bytes() { wc -c < "$1" | tr -d '[:space:]'; }

verify() {
    [ ! -L "$1" ] && [ -f "$1" ] || fail "Not a regular file: $1"
    [ "$(bytes "$1")" = "$size" ] || fail "Wrong size: $name; file retained"
    case "$algorithm" in
        sha256) actual=$(shasum -a 256 "$1") ;;
        git-blob-sha1)
            actual=$({ printf 'blob %s\000' "$size"; cat "$1"; } | shasum -a 1) ;;
    esac
    [ "${actual%% *}" = "$digest" ] || fail "Hash mismatch: $name; file retained"
}

# Subshell keeps per-download variables separate from the manifest loops.
fetch() (
    url=$1 target=$2 size=$3 algorithm=$4 digest=$5
    name=${target##*/}
    parent=${target%/*}
    while [ "$parent" != "$ROOT" ]; do
        [ ! -L "$parent" ] || fail "Symlink directory: $parent"
        parent=${parent%/*}
    done
    mkdir -p "${target%/*}"
    if [ -e "$target" ] || [ -L "$target" ]; then
        verify "$target"
    else
        partial="$target.part"
        [ ! -L "$partial" ] || fail "Symlink partial: $name"
        if [ ! -e "$partial" ]; then
            (set -C; : > "$partial") || fail "Cannot create partial: $name"
        fi
        [ -f "$partial" ] || fail "Not a regular partial: $name"
        offset=$(bytes "$partial")
        [ "$offset" -le "$size" ] || fail "Oversized partial: $name; file retained"
        if [ "$offset" -lt "$size" ]; then
            echo "Downloading: $name ($offset/$size bytes)"
            # Ignore .curlrc and never discover credentials. Hide signed CDN URLs.
            curl --disable --fail --location --proto '=https' --proto-redir '=https' \
                --continue-at - --max-filesize "$size" --connect-timeout 30 \
                --speed-limit 1024 --speed-time 90 --header 'Accept-Encoding: identity' \
                --output "$partial" "$url" \
                2>/dev/null || fail "Transfer failed: $name; rerun to resume"
        fi
        verify "$partial"
        # Hard-link publication refuses to overwrite an existing file.
        ln "$partial" "$target" || fail "Cannot publish: $name; partial retained"
        rm "$partial"
    fi
    echo "Verified: $name"
)

[ "$(uname -sm)" = 'Darwin arm64' ] || fail 'Requires Apple Silicon macOS'
[ "$(field repository)" = "$REPOSITORY" ] || fail 'Unexpected repository'
[ "$(field revision)" = "$REVISION" ] || fail 'Unexpected revision'
[ "$(field files)" = 15 ] || fail 'Expected 15 pinned files'

# Native build dependencies. Wheels are ZIP containers, not Python installations.
# MLX's macOS 26+ wheel includes the M5 Neural Accelerator kernels.
while read -r folder size digest url; do
    archive="$ROOT/.native/downloads/${url##*/}"
    fetch "$url" "$archive" "$size" sha256 "$digest"
    destination="$ROOT/.native/$folder"
    marker="$destination/.verified-sha256"
    [ ! -L "$destination" ] && [ ! -L "$marker" ] || fail "Symlink installation: $folder"
    if [ -f "$marker" ]; then
        [ "$(cat "$marker")" = "$digest" ] || fail "Unexpected installation: $folder"
    else
        [ ! -e "$destination" ] || fail "Incomplete installation: $folder; retained"
        # Reject traversal, symlinks and oversized archives before extraction.
        entries=$(unzip -Z -1 "$archive") || fail "Invalid archive: $folder"
        printf '%s\n' "$entries" | awk '
            /^\// || /(^|\/)\.\.(\/|$)/ || /\\/ { bad = 1 }
            END { exit bad }
        ' || fail "Unsafe archive paths: $folder"
        listing=$(unzip -Z -l "$archive") || fail "Invalid archive: $folder"
        printf '%s\n' "$listing" | awk '
            $1 ~ /^l/ { bad = 1 }
            $1 ~ /^[-dl]/ { total += $4 }
            END { exit (bad || total > 1073741824) }
        ' || fail "Unsafe archive contents: $folder"
        mkdir "$destination"
        unzip -q "$archive" -d "$destination"
        printf '%s\n' "$digest" > "$marker"
    fi
    echo "Prepared: $folder"
done <<'NATIVE'
cmake 56761098 0186dbbe478778bf84be5285ae3ed7efdf16cd7956aa10b150b52d3d3846c853 https://files.pythonhosted.org/packages/f2/d5/aff5921cd3d6aaedac40498690de967c324445c031084f4f0f3bd7acfc77/cmake-4.5.1-py3-none-macosx_10_10_universal2.whl
mlx 78106861 514df92d41a286895d2564b4b18f4da45096bd7a4a0c47e1042f345ad5a7f936 https://files.pythonhosted.org/packages/2a/d6/4340ed6e184f71693d7f531c9ae55d677451351245760d71f8dd714dcbe5/mlx_metal-0.32.4-py3-none-macosx_26_0_arm64.whl
NATIVE

seen=
i=0
while [ "$i" -lt 15 ]; do
    name=$(field "files.$i.path")
    size=$(field "files.$i.size")
    algorithm=$(field "files.$i.algorithm")
    digest=$(field "files.$i.digest")
    case "$name" in ''|/*|*[!a-zA-Z0-9._/-]*) fail 'Unsafe manifest path' ;; esac
    case "/$name/" in */../*|*/./*|*//*) fail 'Unsafe manifest path' ;; esac
    case " $seen " in *" $name "*) fail 'Duplicate manifest path' ;; esac
    seen="$seen $name"
    case "$size" in ''|*[!0-9]*) fail 'Invalid size' ;; esac
    [ "$size" -gt 0 ] && [ "$size" -le 4433456944 ] || fail 'Invalid size'
    case "$digest" in ''|*[!0-9a-f]*) fail 'Invalid digest' ;; esac
    case "$algorithm:${#digest}" in
        sha256:64|git-blob-sha1:40) ;;
        *) fail 'Invalid hash algorithm/digest' ;;
    esac
    url="https://huggingface.co/$REPOSITORY/resolve/$REVISION/$name?download=true&request=$(date +%s)-$$-$i"
    fetch "$url" "$BASE/$name" "$size" "$algorithm" "$digest"
    i=$((i + 1))
done
printf 'Setup complete. Model: %s\nBuild: sh scripts/cargo-mlx.sh build --release --features mlx --locked\n' "$BASE"
