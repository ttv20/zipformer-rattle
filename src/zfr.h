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
zfr_engine *zfr_open(const char *path, size_t threads); // runs from the file, which has to stay as it is; NULL if it isn't a model
bool zfr_unpack(const char *small, const char *path); // writes the file to open, out of a small one
zfr_engine *zfr_load(uint8_t *model, size_t size, size_t threads); // the same from memory: takes back what zfr_alloc gave
float zfr_tail(const zfr_engine *, bool live);     // the silence, in seconds, to push before zfr_finish
zfr_handle *zfr_stream(const zfr_engine *, size_t beam, size_t threads, bool live); // threads share this stream's work
void zfr_push(const zfr_engine *, zfr_handle *, const float *samples, size_t count);
void zfr_finish(const zfr_engine *, zfr_handle *);
const char *zfr_text(const zfr_engine *, zfr_handle *); // lives until the stream's next call
void zfr_end(zfr_handle *);
void zfr_unload(zfr_engine *);
#ifdef __cplusplus
}
#endif
