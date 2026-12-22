// abi MODEL.zfr SOUND.f32: two threads share one engine, and must give the same text, as must one from zfr_open.
#include "../src/zfr.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static zfr_engine *engine;
static float *sound;
static size_t count;
static uint8_t *slurp(const char *path, size_t *size, int model) {
    FILE *f = fopen(path, "rb");
    if (!f) exit(2);
    fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f);
    uint8_t *at = model ? zfr_alloc(*size) : malloc(*size);
    if (fread(at, 1, *size, f) != *size) exit(2);
    fclose(f);
    return at;
}
static void *run(void *_) {
    zfr_handle *s = zfr_stream(engine, 4, 2, false);
    size_t tail = zfr_tail(engine, false) * 16000;
    float *silence = calloc(tail, 4);
    zfr_push(engine, s, sound, count);
    zfr_push(engine, s, silence, tail);
    zfr_finish(engine, s);
    char *text = strdup(zfr_text(engine, s));
    zfr_end(s); free(silence);
    return text;
}
int main(int c, char **a) {
    size_t size;
    uint8_t *junk = zfr_alloc(8);
    if (zfr_load(junk, 8, 1)) return 3;
    uint8_t *model = slurp(a[1], &size, 1);
    if (!(engine = zfr_load(model, size, 2))) return 4;
    sound = (float *)slurp(a[2], &size, 0); count = size / 4;
    pthread_t t; void *x, *y;
    pthread_create(&t, 0, run, 0); x = run(0); pthread_join(t, &y);
    puts(x); zfr_unload(engine);
    if (zfr_open("/nowhere", 1) || !(engine = zfr_open(a[1], 1))) return 6;
    void *z = run(0); zfr_unload(engine);
    return strcmp(x, y) || strcmp(x, z) ? 5 : 0;
}
