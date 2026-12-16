// Persistent FFmpeg FLAC encoder over 5 ms stereo PCM frames.
// Build with cc -O3 scripts/ffmpeg_flac_packet_encode_bench.c
//     $(pkg-config --cflags --libs libavcodec libavutil) -o ffmpeg_encode
// Usage: ffmpeg_encode RATE LEVEL ITERATIONS RUNS PCM_S32LE [PACKET_BUNDLE]

#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/channel_layout.h>
#include <libavutil/intreadwrite.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "benchmark_clock.h"

enum { CHANNELS = 2, BITS_PER_SAMPLE = 24, WARMUP = 1024 };

// Point a reusable frame into one reference-counted corpus buffer. FFmpeg
// expects the signed 24-bit samples in the high bits of each S32 word.
static AVFrame *read_pcm(const char *path, int rate, size_t *count) {
    AVFrame *frame = av_frame_alloc();
    FILE *file = fopen(path, "rb");
    if (!frame || !file || fseek(file, 0, SEEK_END))
        goto fail;
    const long length = ftell(file);
    const int block = rate / 200;
    const int stride = block * CHANNELS * 4;
    if (length <= 0 || length % stride || fseek(file, 0, SEEK_SET))
        goto fail;
    const size_t bytes = (size_t)length;
    frame->buf[0] = av_buffer_allocz(bytes + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!frame->buf[0] || fread(frame->buf[0]->data, 1, bytes, file) != bytes)
        goto fail;
    for (size_t i = 0; i < bytes; i += 4) {
        uint8_t *p = frame->buf[0]->data + i;
        const uint32_t sample = AV_RL32(p);
        if (sample + 0x800000u > 0xffffffu)
            goto fail;
        AV_WN32(p, sample << 8);
    }
    fclose(file);
    frame->format = AV_SAMPLE_FMT_S32;
    frame->sample_rate = rate;
    frame->nb_samples = block;
    frame->linesize[0] = stride;
    av_channel_layout_default(&frame->ch_layout, CHANNELS);
    *count = bytes / stride;
    return frame;

fail:
    if (file)
        fclose(file);
    av_frame_free(&frame);
    return NULL;
}

static int encode(AVCodecContext *ctx, AVFrame *frame, size_t index,
                  AVPacket *packet) {
    frame->data[0] = frame->buf[0]->data + index * frame->linesize[0];
    const int sent = avcodec_send_frame(ctx, frame);
    frame->pts += frame->nb_samples;
    return sent < 0 || avcodec_receive_packet(ctx, packet) < 0 || packet->size <= 0;
}

// A separate encoder writes the optional corpus once from frame number zero.
// Each timed run starts with a fresh encoder and 1024 untimed warmup packets.
static int run_once(AVFrame *frame, size_t count, int level, int iterations,
                    FILE *bundle, double *elapsed_us) {
    const AVCodec *codec = avcodec_find_encoder(AV_CODEC_ID_FLAC);
    AVCodecContext *ctx = avcodec_alloc_context3(codec);
    AVPacket *packet = av_packet_alloc();
    int failed = 1;
    if (!codec || !ctx || !packet)
        goto done;
    ctx->thread_count = 1;
    ctx->compression_level = level;
    ctx->bits_per_raw_sample = BITS_PER_SAMPLE;
    ctx->sample_fmt = AV_SAMPLE_FMT_S32;
    ctx->sample_rate = frame->sample_rate;
    ctx->time_base = (AVRational){1, ctx->sample_rate};
    ctx->frame_size = frame->nb_samples;
    av_channel_layout_default(&ctx->ch_layout, CHANNELS);
    if (avcodec_open2(ctx, codec, NULL) < 0 || ctx->frame_size != frame->nb_samples ||
        ctx->bits_per_raw_sample != BITS_PER_SAMPLE)
        goto done;

    frame->pts = 0;
    if (bundle) {
        for (size_t i = 0; i < count; i++) {
            if (encode(ctx, frame, i, packet))
                goto done;
            uint8_t size[4];
            AV_WL32(size, packet->size);
            if (fwrite(size, 1, sizeof(size), bundle) != sizeof(size) ||
                fwrite(packet->data, 1, packet->size, bundle) != (size_t)packet->size)
                goto done;
            av_packet_unref(packet);
        }
    } else {
        for (int i = 0; i < WARMUP; i++) {
            if (encode(ctx, frame, i % count, packet))
                goto done;
            av_packet_unref(packet);
        }
        const uint64_t start = benchmark_now_ticks();
        for (int i = 0; i < iterations; i++) {
            if (encode(ctx, frame, i % count, packet))
                goto done;
            av_packet_unref(packet);
        }
        *elapsed_us += benchmark_elapsed_us(start, benchmark_now_ticks());
    }
    failed = 0;

done:
    av_packet_free(&packet);
    avcodec_free_context(&ctx);
    return failed;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s RATE LEVEL ITERATIONS RUNS PCM_S32LE "
                        "[PACKET_BUNDLE]\n", argv[0]);
        return 2;
    }
    const int rate = atoi(argv[1]);
    const int level = atoi(argv[2]);
    const int iterations = atoi(argv[3]);
    const int runs = atoi(argv[4]);
    if ((rate != 48000 && rate != 96000) || (level != 0 && level != 2) ||
        iterations <= 0 || runs <= 0)
        return 2;

    size_t count = 0;
    AVFrame *frame = read_pcm(argv[5], rate, &count);
    if (!frame) {
        fprintf(stderr, "expected complete 5 ms stereo frames of signed 24-bit PCM in S32LE\n");
        return 1;
    }
    double us = 0;
    if (argc == 7) {
        FILE *bundle = fopen(argv[6], "wb");
        int failed = !bundle || run_once(frame, count, level, 0, bundle, &us);
        if (bundle && fclose(bundle))
            failed = 1;
        if (failed) {
            fprintf(stderr, "could not generate FFmpeg packet bundle\n");
            av_frame_free(&frame);
            return 1;
        }
    }
    for (int i = 0; i < runs; i++) {
        if (run_once(frame, count, level, iterations, NULL, &us)) {
            fprintf(stderr, "FFmpeg FLAC frame encode failed\n");
            av_frame_free(&frame);
            return 1;
        }
    }
    const size_t calls = (size_t)runs * iterations;
    printf("ffmpeg encode ns_per_packet=%.3f calls=%zu rate=%d frame=%d "
           "level=%d corpus_frames=%zu\n", us * 1000.0 / calls, calls,
           rate, frame->nb_samples, level, count);
    av_frame_free(&frame);
    return 0;
}
