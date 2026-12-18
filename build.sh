#!/bin/sh
# Build the checked-in source. No model files or service restarts are required.
set -eu
cd "$(dirname "$0")"
root=$PWD
/usr/bin/shasum -a 256 -c vendor/SHA256SUMS
cd "$root/llama.cpp"
mkdir -p ui/apps/chat/dist
/usr/bin/tar -xzf "$root/vendor/llama-ui.tar.gz" -C ui/apps/chat/dist
test -s ui/apps/chat/dist/index.html
cmake -S . -B build -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_NUMBER=12886 \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_APP=OFF \
    -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_ACCELERATE=ON -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_UI_GZIP=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel "${JOBS:-6}" --target llama-server test-backend-ops llama-bench llama-perplexity test-sampling
build/bin/llama-server --version
build/bin/test-sampling >build/test-sampling.log 2>&1 || { tail -30 build/test-sampling.log; exit 1; }
for backend in CPU MTL0; do
    log="build/tq1-$backend.log"
    build/bin/test-backend-ops test -b "$backend" -p tq1_0 >"$log" 2>&1 || { tail -30 "$log"; exit 1; }
    grep 'tests passed' "$log"
done
"$root/validation/validate-metal.sh" "$PWD"
printf 'Built %s\n' "$PWD/build/bin/llama-server"
