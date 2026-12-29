// abi MODEL.zfr SOUND.f32: two threads share one engine, and must give the same text, as must one from zfr_open in small pieces,
// which also gives its paths and lends its parts. tests/detail.py checks what those say.
#include "../src/zfr.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static zfr_engine *engine;
static float *sound;
static size_t count, piece = -1; // of the sound, and of what one zfr_push takes
static uint8_t *slurp(const char *path, size_t *size, int model) {
    FILE *f = fopen(path, "rb");
    if (!f) exit(2);
    fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f);
    uint8_t *at = model ? zfr_alloc(*size) : malloc(*size);
    if (fread(at, 1, *size, f) != *size) exit(2);
    fclose(f);
    return at;
}
static int seen(const zfr_paths_t *p, zfr_handle *s) { // path 0's own score is part of what all its alignments add up to
    if (!p->finals || p->count <= p->finals || p->score[0] != p->best[0] || !p->start[1]) return 7;
    for (size_t i = 0; i < p->start[p->count]; i++)
        if (p->at[i] >= p->steps || p->sure[i] > 0.01) return 8;
    int32_t *text = malloc(p->start[1] * 4);
    for (size_t i = 0; i < p->start[1]; i++) text[i] = p->token[i];
    size_t counts[2] = {p->start[1], 0};
    float score[2];
    zfr_score(engine, s, 0, p->steps, -1, 0, text, counts, 2, score);
    free(text);
    return score[0] < p->score[0] - 0.3 || score[0] > 0 || score[1] > score[0] ? 9 : 0;
}
static int parts(void) {
    size_t k, vocab, n;
    zfr_dims(engine, &k, &vocab);
    zfr_parts_t *p = zfr_parts(2);
    const float *rows = zfr_encode(engine, p, sound, count, &n);
    float *decoder = malloc(k * 4), *logits = malloc(vocab * 4);
    zfr_twice(engine, rows);
    zfr_decoder(engine, p, -1, 0, decoder);
    zfr_joiner(engine, p, rows, decoder, 1, false, logits);
    int blank = 1; // a sound starts with nothing said
    for (size_t i = 1; i < vocab; i++) blank &= logits[i] < logits[0];
    free(decoder); free(logits); zfr_parts_end(p);
    return n && blank ? 0 : 10;
}
static int wrong, distinct, phrases;
static void *run(void *detail) {
    zfr_handle *s = zfr_stream(engine, 4, 2, false);
    if (detail) zfr_detail(s, 6);
    if (detail == &distinct) zfr_distinct(s);
    if (detail == &phrases) {
        zfr_phrases_end(zfr_phrases("", malloc(0)));
        const zfr_phrases_t *p = zfr_phrases("AFTER\nEARLY NIGHTFALL\n", (float[]){1, 0.5});
        zfr_prefer(s, p);
        zfr_phrases_end(p);
    }
    size_t n, tail = zfr_tail(engine, false) * 16000;
    float *silence = calloc(tail, 4);
    for (size_t i = 0; i < count; i += n) zfr_push(engine, s, sound + i, n = count - i < piece ? count - i : piece);
    zfr_push(engine, s, silence, tail);
    zfr_finish(engine, s);
    char *text = strdup(zfr_text(engine, s));
    if (detail) wrong = seen(zfr_paths(s), s);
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
    piece = 1600;
    void *z = run(&wrong);
    if (!wrong) free(run(&distinct)); // whose text may differ
    if (!wrong) free(run(&phrases));  // also of these
    if (!wrong) wrong = parts();
    zfr_unload(engine);
    return strcmp(x, y) || strcmp(x, z) ? 5 : wrong;
}
