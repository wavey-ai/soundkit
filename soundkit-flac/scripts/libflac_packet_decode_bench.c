// libFLAC decoding of one raw 5 ms packet per call, with interleaved i32 output.
// Build from soundkit-flac with
//   cc -O3 scripts/libflac_packet_decode_bench.c $(pkg-config --cflags --libs flac) -o decode
// Run with
//   ./decode PACKET_BUNDLE PCM_S32LE RATE ITERATIONS RUNS [CHANNELS BITS]
#define _POSIX_C_SOURCE 200809L
#include <FLAC/stream_decoder.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "benchmark_clock.h"

enum { WARMUP = 1024, MAX_PACKET_BYTES = 16 * 1024 * 1024 };

typedef struct {
    const uint8_t *data;
    size_t size;
} Packet;

typedef struct {
    Packet input;
    FLAC__uint64 position;
    unsigned rate, frame_length, channels, bits;
    int wrote, failed;
    FLAC__int32 pcm[480 * 8];
} Context;

// Make only the current packet available. Any attempt to read beyond it fails.
static FLAC__StreamDecoderReadStatus read_packet(
    const FLAC__StreamDecoder *decoder, FLAC__byte buffer[], size_t *bytes, void *user
) {
    (void)decoder;
    Context *ctx = user;
    if (*bytes > ctx->input.size)
        *bytes = ctx->input.size;
    if (*bytes == 0)
        return FLAC__STREAM_DECODER_READ_STATUS_ABORT;
    memcpy(buffer, ctx->input.data, *bytes);
    ctx->input.data += *bytes;
    ctx->input.size -= *bytes;
    ctx->position += *bytes;
    return FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
}

static FLAC__StreamDecoderTellStatus tell(
    const FLAC__StreamDecoder *decoder, FLAC__uint64 *offset, void *user
) {
    (void)decoder;
    *offset = ((Context *)user)->position;
    return FLAC__STREAM_DECODER_TELL_STATUS_OK;
}

static FLAC__StreamDecoderWriteStatus write_pcm(
    const FLAC__StreamDecoder *decoder, const FLAC__Frame *frame,
    const FLAC__int32 *const planes[], void *user
) {
    (void)decoder;
    Context *ctx = user;
    const unsigned n = ctx->frame_length;
    if (ctx->wrote || frame->header.blocksize != n ||
        frame->header.channels != ctx->channels || frame->header.sample_rate != ctx->rate ||
        frame->header.bits_per_sample != ctx->bits)
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;

    FLAC__int32 *restrict dst = ctx->pcm;
    if (ctx->channels == 2) {
        for (unsigned i = 0; i < n; i++) {
            dst[2 * i] = planes[0][i];
            dst[2 * i + 1] = planes[1][i];
        }
    } else {
        for (unsigned i = 0; i < n; i++)
            for (unsigned ch = 0; ch < ctx->channels; ch++)
                dst[i * ctx->channels + ch] = planes[ch][i];
    }
    ctx->wrote = 1;
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

static void on_error(
    const FLAC__StreamDecoder *decoder, FLAC__StreamDecoderErrorStatus error, void *user
) {
    (void)decoder;
    ((Context *)user)->failed = 1;
    fprintf(stderr, "libFLAC: %s\n", FLAC__StreamDecoderErrorStatusString[error]);
}

static int start_decoder(FLAC__StreamDecoder *decoder, Context *ctx) {
    // Supply the same fixed track parameters as FlacFrameConfig. Leave total
    // samples unknown so the same decoder can consume repeated corpus passes.
    uint8_t header[42] = {'f', 'L', 'a', 'C', 0x80, 0, 0, 34};
    header[8] = header[10] = (uint8_t)(ctx->frame_length >> 8);
    header[9] = header[11] = (uint8_t)ctx->frame_length;
    const uint32_t params = (ctx->rate << 12) | ((ctx->channels - 1) << 9) |
                            ((ctx->bits - 1) << 4);
    for (unsigned i = 0; i < 4; i++)
        header[18 + i] = (uint8_t)(params >> (24 - i * 8));

    ctx->input = (Packet){header, sizeof(header)};
    return FLAC__stream_decoder_set_md5_checking(decoder, 0) &&
           FLAC__stream_decoder_init_stream(
               decoder, read_packet, NULL, tell, NULL, NULL, write_pcm, NULL, on_error, ctx
           ) == FLAC__STREAM_DECODER_INIT_STATUS_OK &&
           FLAC__stream_decoder_process_until_end_of_metadata(decoder) &&
           !ctx->failed && ctx->input.size == 0;
}

static int decode(FLAC__StreamDecoder *decoder, Context *ctx, Packet packet) {
    ctx->input = packet;
    ctx->wrote = 0;
    return FLAC__stream_decoder_process_single(decoder) && ctx->wrote &&
           !ctx->failed && ctx->input.size == 0;
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;
    long n = fseek(file, 0, SEEK_END) ? -1 : ftell(file);
    uint8_t *data = NULL;
    if (n > 0 && !fseek(file, 0, SEEK_SET)) {
        data = malloc((size_t)n);
        if (data && fread(data, 1, (size_t)n, file) != (size_t)n) {
            free(data);
            data = NULL;
        }
    }
    fclose(file);
    if (data)
        *size = (size_t)n;
    return data;
}

static unsigned number(const char *text) {
    char *end;
    errno = 0;
    unsigned long n = strtoul(text, &end, 10);
    return *text < '0' || *text > '9' || *end || errno || n > UINT_MAX ? 0 : (unsigned)n;
}

int main(int argc, char **argv) {
    Context ctx = {0};
    unsigned iterations = 0, runs = 0;
    if (argc == 6 || argc == 8) {
        ctx.rate = number(argv[3]);
        iterations = number(argv[4]);
        runs = number(argv[5]);
        ctx.channels = argc == 8 ? number(argv[6]) : 2;
        ctx.bits = argc == 8 ? number(argv[7]) : 24;
    }
    if ((ctx.rate != 48000 && ctx.rate != 96000) || !iterations || !runs ||
        ctx.channels < 1 || ctx.channels > 8 || (ctx.bits != 16 && ctx.bits != 24)) {
        fprintf(stderr, "usage: %s PACKET_BUNDLE PCM_S32LE RATE ITERATIONS RUNS "
                        "[CHANNELS BITS]\n", argv[0]);
        return 2;
    }
    ctx.frame_length = ctx.rate / 200;
    const size_t samples = ctx.frame_length * ctx.channels;
    size_t pcm_size = 0, bundle_size = 0;
    uint8_t *pcm = read_file(argv[2], &pcm_size);
    uint8_t *bundle = read_file(argv[1], &bundle_size);
    const size_t count = pcm_size / (4 * samples);
    Packet *packets = calloc(count, sizeof(*packets));
    FLAC__StreamDecoder *decoder = FLAC__stream_decoder_new();
    int status = 1;
    if (!pcm || !bundle || !packets || !count || pcm_size % (4 * samples) ||
        !decoder || !start_decoder(decoder, &ctx)) {
        fprintf(stderr, "invalid input or decoder initialization failed\n");
        goto done;
    }

    // Verify all frames once, including when iterations covers a shorter prefix.
    // The decode position accounts for any bytes left in libFLAC's input FIFO.
    size_t offset = 0;
    for (size_t frame = 0; frame < count; frame++) {
        const size_t remaining = bundle_size - offset;
        const size_t length = remaining >= 4 ? read_le32(bundle + offset) : 0;
        if (!length || length > MAX_PACKET_BYTES || length > remaining - 4) {
            fprintf(stderr, "invalid bundle entry at frame %zu\n", frame);
            goto done;
        }
        packets[frame] = (Packet){bundle + offset + 4, length};
        offset += 4 + length;
        FLAC__uint64 position;
        if (!decode(decoder, &ctx, packets[frame]) ||
            !FLAC__stream_decoder_get_decode_position(decoder, &position) ||
            position != ctx.position) {
            fprintf(stderr, "invalid FLAC packet at frame %zu\n", frame);
            goto done;
        }
        for (size_t i = 0; i < samples; i++) {
            if ((uint32_t)ctx.pcm[i] != read_le32(pcm + (frame * samples + i) * 4)) {
                fprintf(stderr, "PCM mismatch at frame %zu sample %zu\n", frame, i);
                goto done;
            }
        }
    }
    if (offset != bundle_size) {
        fprintf(stderr, "extra packet data after %zu frames\n", count);
        goto done;
    }

    double elapsed_us = 0;
    uint64_t checksum = 0;
    for (unsigned run = 0; run < runs; run++) {
        for (unsigned i = 0; i < WARMUP; i++) {
            if (!decode(decoder, &ctx, packets[i % count])) {
                fprintf(stderr, "warmup decode failed at call %u\n", i);
                goto done;
            }
        }
        const uint64_t start = benchmark_now_ticks();
        for (unsigned i = 0; i < iterations; i++) {
            if (!decode(decoder, &ctx, packets[i % count])) {
                fprintf(stderr, "timed decode failed at call %u\n", i);
                goto done;
            }
            checksum += (uint32_t)ctx.pcm[0];
        }
        elapsed_us += benchmark_elapsed_us(start, benchmark_now_ticks());
    }
    const uint64_t calls = (uint64_t)iterations * runs;
    const double mean_us = elapsed_us / (double)calls;
    printf("libflac decode rate=%u frame=%u corpus_frames=%zu ns_per_packet=%.3f "
           "mean_us=%.6f calls=%" PRIu64 " runs=%u parity=ok channels=%u bits=%u "
           "checksum=%" PRIu64 "\n",
           ctx.rate, ctx.frame_length, count, mean_us * 1000, mean_us, calls,
           runs, ctx.channels, ctx.bits, checksum);
    status = 0;
done:
    if (decoder)
        FLAC__stream_decoder_delete(decoder);
    free(packets);
    free(bundle);
    free(pcm);
    return status;
}
