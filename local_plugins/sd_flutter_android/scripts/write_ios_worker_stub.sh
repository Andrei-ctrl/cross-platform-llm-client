#!/usr/bin/env bash
# Writes a tiny Stable Diffusion stand-in into ios/sd_cpp_src.
# Used when PRIVATELM_IOS_WORKER_STUB=1 so the iPhone worker IPA does not
# compile stable-diffusion.cpp. Image generation reports that it is absent.

set -euo pipefail

IOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../ios" && pwd)"
DST="$IOS_DIR/sd_cpp_src"
rm -rf "$DST"
mkdir -p "$DST/include" "$DST/src"

cat > "$DST/include/stable-diffusion.h" <<'EOF'
#pragma once
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct sd_ctx_t sd_ctx_t;

typedef enum {
    SD_LOG_DEBUG = 0,
    SD_LOG_INFO = 1,
    SD_LOG_WARN = 2,
    SD_LOG_ERROR = 3
} sd_log_level_t;

typedef struct {
    const char *model_path;
    int n_threads;
    bool free_params_immediately;
} sd_ctx_params_t;

typedef enum {
    EULER_A_SAMPLE_METHOD = 0
} sd_sample_method_t;

typedef struct {
    int sample_steps;
    sd_sample_method_t sample_method;
} sd_sample_params_t;

typedef struct {
    const char *prompt;
    int width;
    int height;
    sd_sample_params_t sample_params;
} sd_img_gen_params_t;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t channel;
    uint8_t *data;
} sd_image_t;

typedef void (*sd_log_cb_t)(sd_log_level_t level, const char *text, void *data);
typedef void (*sd_progress_cb_t)(int step, int steps, float time, void *data);

void sd_set_log_callback(sd_log_cb_t cb, void *data);
void sd_set_progress_callback(sd_progress_cb_t cb, void *data);
void sd_ctx_params_init(sd_ctx_params_t *params);
void sd_img_gen_params_init(sd_img_gen_params_t *params);
int sd_get_num_physical_cores(void);
sd_ctx_t *new_sd_ctx(const sd_ctx_params_t *params);
void free_sd_ctx(sd_ctx_t *ctx);
sd_image_t *generate_image(sd_ctx_t *ctx, const sd_img_gen_params_t *params);

#ifdef __cplusplus
}
#endif
EOF

cat > "$DST/src/sd_stub.cpp" <<'EOF'
#include "stable-diffusion.h"
#include <cstring>

static sd_log_cb_t g_log = nullptr;
static void *g_log_data = nullptr;

void sd_set_log_callback(sd_log_cb_t cb, void *data) {
    g_log = cb;
    g_log_data = data;
}

void sd_set_progress_callback(sd_progress_cb_t, void *) {}

void sd_ctx_params_init(sd_ctx_params_t *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
}

void sd_img_gen_params_init(sd_img_gen_params_t *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
}

int sd_get_num_physical_cores(void) { return 1; }

sd_ctx_t *new_sd_ctx(const sd_ctx_params_t *) {
    if (g_log) {
        g_log(SD_LOG_ERROR,
              "Stable Diffusion is not included in this iPhone worker build.",
              g_log_data);
    }
    return nullptr;
}

void free_sd_ctx(sd_ctx_t *) {}

sd_image_t *generate_image(sd_ctx_t *, const sd_img_gen_params_t *) {
    return nullptr;
}
EOF

echo "Wrote Stable Diffusion worker stub in $DST"
