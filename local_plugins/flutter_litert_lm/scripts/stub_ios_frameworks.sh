#!/usr/bin/env bash
# Device-only stand-ins for the LiteRT-LM xcframeworks.
#
# The real frameworks are produced by scripts/build_ios_frameworks.sh and a
# Bazel build that does not fit the free GitHub macOS runner (3 cores, 7 GB).
# Phone-cluster RPC uses llama.cpp, not LiteRT-LM, so the iPhone worker IPA
# links these stubs. Calling LiteRT from the app returns an error.
#
# Output:
#   ios/Frameworks/LiteRTLM.xcframework
#   ios/Frameworks/GemmaModelConstraintProvider.xcframework

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST="$PLUGIN_ROOT/ios/Frameworks"
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
CC="$(xcrun --sdk iphoneos --find clang)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

write_plist() {
  local fw_name="$1"
  local plist_path="$2"
  cat > "$plist_path" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleExecutable</key><string>${fw_name}</string>
  <key>CFBundleIdentifier</key><string>com.privatelm.stub.${fw_name}</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>${fw_name}</string>
  <key>CFBundlePackageType</key><string>FMWK</string>
  <key>CFBundleShortVersionString</key><string>0.0.0</string>
  <key>CFBundleVersion</key><string>0</string>
  <key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
  <key>MinimumOSVersion</key><string>16.2</string>
</dict>
</plist>
PLIST
}

echo "==> Writing LiteRT-LM stub sources"
cat > "$WORK/engine.h" <<'EOF'
#pragma once
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct LiteRtLmEngineSettings LiteRtLmEngineSettings;
typedef struct LiteRtLmEngine LiteRtLmEngine;
typedef struct LiteRtLmSessionConfig LiteRtLmSessionConfig;
typedef struct LiteRtLmConversationConfig LiteRtLmConversationConfig;
typedef struct LiteRtLmConversation LiteRtLmConversation;
typedef struct LiteRtLmJsonResponse LiteRtLmJsonResponse;

typedef void (*litert_lm_stream_callback)(
    void *callback_data, const char *chunk, bool is_final, const char *error_msg);

void litert_lm_set_min_log_level(int level);
LiteRtLmEngineSettings *litert_lm_engine_settings_create(
    const char *model_path, const char *backend,
    const char *vision_backend, const char *audio_backend);
void litert_lm_engine_settings_set_cache_dir(
    LiteRtLmEngineSettings *settings, const char *cache_dir);
void litert_lm_engine_settings_delete(LiteRtLmEngineSettings *settings);
LiteRtLmEngine *litert_lm_engine_create(LiteRtLmEngineSettings *settings);
void litert_lm_engine_delete(LiteRtLmEngine *engine);
LiteRtLmConversationConfig *litert_lm_conversation_config_create(
    LiteRtLmEngine *engine, LiteRtLmSessionConfig *session_config,
    const char *system_instruction_json, const char *tools_json,
    const char *messages_json, bool enable_constrained_decoding);
void litert_lm_conversation_config_delete(LiteRtLmConversationConfig *config);
void litert_lm_session_config_delete(LiteRtLmSessionConfig *config);
LiteRtLmConversation *litert_lm_conversation_create(
    LiteRtLmEngine *engine, LiteRtLmConversationConfig *config);
void litert_lm_conversation_delete(LiteRtLmConversation *conversation);
LiteRtLmJsonResponse *litert_lm_conversation_send_message(
    LiteRtLmConversation *conversation, const char *message_json,
    const char *extra_context);
const char *litert_lm_json_response_get_string(LiteRtLmJsonResponse *response);
void litert_lm_json_response_delete(LiteRtLmJsonResponse *response);
int litert_lm_conversation_send_message_stream(
    LiteRtLmConversation *conversation, const char *message_json,
    const char *extra_context, litert_lm_stream_callback callback,
    void *callback_data);

#ifdef __cplusplus
}
#endif
EOF

cat > "$WORK/litert_stub.c" <<'EOF'
#include "engine.h"
void litert_lm_set_min_log_level(int level) { (void)level; }
LiteRtLmEngineSettings *litert_lm_engine_settings_create(
    const char *model_path, const char *backend,
    const char *vision_backend, const char *audio_backend) {
  (void)model_path; (void)backend; (void)vision_backend; (void)audio_backend;
  return 0;
}
void litert_lm_engine_settings_set_cache_dir(
    LiteRtLmEngineSettings *settings, const char *cache_dir) {
  (void)settings; (void)cache_dir;
}
void litert_lm_engine_settings_delete(LiteRtLmEngineSettings *settings) { (void)settings; }
LiteRtLmEngine *litert_lm_engine_create(LiteRtLmEngineSettings *settings) {
  (void)settings;
  return 0;
}
void litert_lm_engine_delete(LiteRtLmEngine *engine) { (void)engine; }
LiteRtLmConversationConfig *litert_lm_conversation_config_create(
    LiteRtLmEngine *engine, LiteRtLmSessionConfig *session_config,
    const char *system_instruction_json, const char *tools_json,
    const char *messages_json, bool enable_constrained_decoding) {
  (void)engine; (void)session_config; (void)system_instruction_json;
  (void)tools_json; (void)messages_json; (void)enable_constrained_decoding;
  return 0;
}
void litert_lm_conversation_config_delete(LiteRtLmConversationConfig *config) { (void)config; }
void litert_lm_session_config_delete(LiteRtLmSessionConfig *config) { (void)config; }
LiteRtLmConversation *litert_lm_conversation_create(
    LiteRtLmEngine *engine, LiteRtLmConversationConfig *config) {
  (void)engine; (void)config;
  return 0;
}
void litert_lm_conversation_delete(LiteRtLmConversation *conversation) { (void)conversation; }
LiteRtLmJsonResponse *litert_lm_conversation_send_message(
    LiteRtLmConversation *conversation, const char *message_json,
    const char *extra_context) {
  (void)conversation; (void)message_json; (void)extra_context;
  return 0;
}
const char *litert_lm_json_response_get_string(LiteRtLmJsonResponse *response) {
  (void)response;
  return "";
}
void litert_lm_json_response_delete(LiteRtLmJsonResponse *response) { (void)response; }
int litert_lm_conversation_send_message_stream(
    LiteRtLmConversation *conversation, const char *message_json,
    const char *extra_context, litert_lm_stream_callback callback,
    void *callback_data) {
  (void)conversation; (void)message_json; (void)extra_context;
  (void)callback; (void)callback_data;
  return -1;
}
EOF

cat > "$WORK/gemma_stub.c" <<'EOF'
void GemmaModelConstraintProviderStub(void) {}
EOF

echo "==> Compiling device slices"
"$CC" -c -arch arm64 -isysroot "$SDK" -miphoneos-version-min=16.2 -O2 \
  -I "$WORK" -o "$WORK/litert_stub.o" "$WORK/litert_stub.c"

LITERT_FW="$WORK/LiteRTLM.framework"
mkdir -p "$LITERT_FW/Headers"
libtool -static -o "$LITERT_FW/LiteRTLM" "$WORK/litert_stub.o"
cp "$WORK/engine.h" "$LITERT_FW/Headers/engine.h"
cat > "$LITERT_FW/Headers/module.modulemap" <<'EOF'
framework module LiteRTLM {
  umbrella header "engine.h"
  export *
  module * { export * }
}
EOF
write_plist LiteRTLM "$LITERT_FW/Info.plist"

"$CC" -c -arch arm64 -isysroot "$SDK" -miphoneos-version-min=16.2 -O2 \
  -o "$WORK/gemma_stub.o" "$WORK/gemma_stub.c"
GEMMA_FW="$WORK/GemmaModelConstraintProvider.framework"
mkdir -p "$GEMMA_FW"
# Static, like LiteRTLM: nothing has to be embedded or signed inside the IPA.
# AltStore re-signs the app, and a nested unsigned dylib would make that fail.
libtool -static -o "$GEMMA_FW/GemmaModelConstraintProvider" "$WORK/gemma_stub.o"
write_plist GemmaModelConstraintProvider "$GEMMA_FW/Info.plist"

echo "==> Packaging xcframeworks"
rm -rf "$DEST/LiteRTLM.xcframework" "$DEST/GemmaModelConstraintProvider.xcframework"
mkdir -p "$DEST"
xcodebuild -create-xcframework \
  -framework "$LITERT_FW" \
  -output "$DEST/LiteRTLM.xcframework"
xcodebuild -create-xcframework \
  -framework "$GEMMA_FW" \
  -output "$DEST/GemmaModelConstraintProvider.xcframework"

echo "==> Stub frameworks ready"
du -sh "$DEST"/*.xcframework
