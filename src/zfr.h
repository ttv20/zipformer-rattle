// The C interface of src/lib.rs. Sound is mono at 16 kHz, in [-1, 1].
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct zfr_engine zfr_engine; // threads may share it, one stream to a thread
typedef struct zfr_handle zfr_handle;
uint8_t *zfr_alloc(size_t size);
void zfr_free(uint8_t *at, size_t size);
zfr_engine *zfr_open(const char *path, size_t threads); // runs from the file, which has to stay as it is; NULL if it isn't a model, or a damaged one
bool zfr_unpack(const char *small, const char *path); // writes the file to open, out of a small one
bool zfr_unpack_over(const char *small, const char *base, const char *path); // for a small file that was made over another model
zfr_engine *zfr_load(uint8_t *model, size_t size, size_t threads); // the same from memory: takes back what zfr_alloc gave
zfr_engine *zfr_load_over(uint8_t *base, size_t length, uint8_t *small, size_t size, size_t threads); // a small file that was made over `base`: takes back both
float zfr_tail(const zfr_engine *, bool live);     // the silence, in seconds, to push before zfr_finish
zfr_handle *zfr_stream(const zfr_engine *, size_t beam, size_t threads, bool live); // threads share this stream's work
void zfr_push(const zfr_engine *, zfr_handle *, const float *samples, size_t count); // also runs the model over what is complete, so not on a thread that records
void zfr_finish(const zfr_engine *, zfr_handle *);
const char *zfr_text(const zfr_engine *, zfr_handle *); // lives until the stream's next call
void zfr_end(zfr_handle *);
void zfr_unload(zfr_engine *);

// Phrases to prefer, such as names of contacts: UTF-8 text with one on a line, spelled as the model writes, also its signs,
// but for the case of letters, hyphens and Hebrew's points. They match whole words, after up to two of the letters that
// Hebrew puts before a name, so give those without them. A sign ends a word, also an apostrophe. `weights` has one for each
// line, or is NULL for 1 each: 0.5 is gentler, for words that sound like common ones, 0 leaves a line out, and more than 10
// counts as 10. Streams on any threads may share them. Without phrases the text is what it was.
typedef struct zfr_phrases_t zfr_phrases_t;
const zfr_phrases_t *zfr_phrases(const char *text, const float *weights);
void zfr_prefer(zfr_handle *, const zfr_phrases_t *); // call before the first zfr_push
void zfr_phrases_end(const zfr_phrases_t *);          // any time: streams that have them keep them

// What the search saw besides the text. Tokens are numbers in the model's vocabulary. A step of the search is
// a row of 40 ms, and an adaptive model takes a second step over some rows.
typedef struct zfr_paths_t {
    size_t count;          // paths: those that the search ended with, best first, so that path 0 is the text,
    size_t finals;         //     which are `finals` (up to 2 x beam with phrases), and then those that left the beam on the way, in order of time.
                           //     Each text comes once, from where its score was highest
    const uint32_t *start; // [count + 1] path i has the tokens start[i] to start[i + 1] of the arrays below
    const float *score;    // [count] the log probability of the path, without what phrases add, so that path 0 may not have the highest,
    const uint32_t *step;  // [count]     after this step, at which it left the beam (the last one for the final paths),
    const float *best;     // [count]     and that of the most probable path after the same step (of path 0 for the final paths)
    const uint32_t *token;
    const uint32_t *at;    // the step that emitted the token
    const float *sure;     // log p(token) - log(1 - p(blank)) there: which token it was, given that there was one
    size_t steps;
    const uint32_t *row;   // [steps] the row of each step, twice for a row with two steps
} zfr_paths_t;
void zfr_detail(zfr_handle *, float gap); // call before the first zfr_push; notes paths that leave the beam within `gap` of the best
// Call before the first zfr_push, with zfr_detail or without. Each step then merges the best 2 x beam ways to go on, and
// keeps `beam` different texts (up to 2 x beam with phrases): more alternatives for zfr_paths. The text may differ from that of a plain zfr_stream.
void zfr_distinct(zfr_handle *);
const zfr_paths_t *zfr_paths(zfr_handle *); // lives until the next zfr_paths or zfr_end; needs zfr_detail
// log P(sound of the steps from..to-1 | text) for each of n texts, over all the ways to place the tokens, at most
// one on a step. a and b are the two tokens before (-1, 0 at the start of the sound). `tokens` has the texts one
// after another, and `counts` their lengths. -infinity if a text has more tokens than there are steps.
void zfr_score(const zfr_engine *, zfr_handle *, size_t from, size_t to, int32_t a, int32_t b,
               const int32_t *tokens, const size_t *counts, size_t n, float *out);

// The parts one at a time, for a search of one's own over a whole recording. Unlike a stream, `zfr_encode` doesn't cut long ones.
typedef struct zfr_parts_t zfr_parts_t; // buffers and threads, for one caller at a time
zfr_parts_t *zfr_parts(size_t threads);
void zfr_dims(const zfr_engine *, size_t *k, size_t *vocab);
const float *zfr_encode(const zfr_engine *, zfr_parts_t *, const float *samples, size_t count, size_t *n); // n rows of k, until the next call
bool zfr_twice(const zfr_engine *, const float *row); // whether an adaptive model takes a second step over the row, masked
void zfr_decoder(const zfr_engine *, zfr_parts_t *, int32_t a, int32_t b, float *out); // k numbers for the last two tokens, -1 for none
void zfr_joiner(const zfr_engine *, zfr_parts_t *, const float *rows, const float *decoders, size_t n, bool masked, float *out); // n x vocab logits
void zfr_parts_end(zfr_parts_t *);
bool zfr_has_vnni(void); // x86-64 only: whether the build with AVX-VNNI runs on this computer
#ifdef __cplusplus
}
#endif
