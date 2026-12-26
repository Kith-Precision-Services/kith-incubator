// Native Apple Metal compute bridge for kith-incubator (macOS / Apple Silicon).
// Zero external Rust crate dependencies: compiled by build.rs on target_os="macos"
// and linked against -framework Metal -framework Foundation.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

typedef struct MtlCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
} MtlCtx;

typedef struct MtlBuf {
    id<MTLBuffer> buffer;
    size_t size;
} MtlBuf;

typedef struct MtlBatch {
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
    uint32_t dispatches;
} MtlBatch;

MtlCtx *mtl_init_ex(const char *msl_source, int32_t precise_math, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "newCommandQueue returned nil");
            return NULL;
        }
        NSString *src = [NSString stringWithUTF8String:msl_source];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (precise_math) {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            if (precise_math) {
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&error];
        if (!lib) {
            if (err_buf && err_cap > 0) {
                const char *msg = error ? [[error localizedDescription] UTF8String] : "unknown Metal compile error";
                snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown Metal compile error");
            }
            return NULL;
        }
        MtlCtx *ctx = (MtlCtx *)calloc(1, sizeof(MtlCtx));
        ctx->device = dev;
        ctx->queue = queue;
        ctx->library = lib;
        ctx->pipelines = [[NSMutableDictionary alloc] init];
        return ctx;
    }
}

MtlCtx *mtl_init(const char *msl_source, char *err_buf, size_t err_cap) {
    return mtl_init_ex(msl_source, 0, err_buf, err_cap);
}

void mtl_destroy(MtlCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->pipelines = nil;
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

size_t mtl_device_name(const MtlCtx *ctx, char *out, size_t cap) {
    if (!ctx || !out || cap == 0) return 0;
    @autoreleasepool {
        const char *name = [[ctx->device name] UTF8String];
        if (!name) return 0;
        snprintf(out, cap, "%s", name);
        return strlen(out);
    }
}

uint64_t mtl_recommended_max_working_set(const MtlCtx *ctx) {
    if (!ctx) return 0;
    return (uint64_t)[ctx->device recommendedMaxWorkingSetSize];
}

int32_t mtl_has_unified_memory(const MtlCtx *ctx) {
    if (!ctx) return 0;
    return [ctx->device hasUnifiedMemory] ? 1 : 0;
}

MtlBuf *mtl_buf_alloc(MtlCtx *ctx, size_t bytes) {
    if (!ctx) return NULL;
    size_t alloc_bytes = bytes == 0 ? 16 : bytes;
    @autoreleasepool {
        // Uninitialized shared buffer; callers requiring zeroed memory (e.g. zero_init=true) zero explicitly.
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        MtlBuf *h = (MtlBuf *)calloc(1, sizeof(MtlBuf));
        h->buffer = buf;
        h->size = bytes;
        return h;
    }
}

void *mtl_buf_ptr(MtlBuf *buf) {
    if (!buf) return NULL;
    return [buf->buffer contents];
}

void mtl_buf_free(MtlBuf *buf) {
    if (!buf) return;
    @autoreleasepool {
        buf->buffer = nil;
        free(buf);
    }
}

static id<MTLComputePipelineState> mtl_get_pipeline(MtlCtx *ctx, const char *fn_name, char *err_buf, size_t err_cap) {
    NSString *key = [NSString stringWithUTF8String:fn_name];
    id<MTLComputePipelineState> pso = ctx->pipelines[key];
    if (pso) return pso;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:key];
    if (!fn) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Metal function not found: %s", fn_name);
        return nil;
    }
    NSError *error = nil;
    pso = [ctx->device newComputePipelineStateWithFunction:fn error:&error];
    if (!pso) {
        if (err_buf && err_cap > 0) {
            const char *msg = error ? [[error localizedDescription] UTF8String] : "pipeline build failed";
            snprintf(err_buf, err_cap, "%s", msg ? msg : "pipeline build failed");
        }
        return nil;
    }
    ctx->pipelines[key] = pso;
    return pso;
}

int32_t mtl_dispatch_one(
    MtlCtx *ctx,
    const char *fn_name,
    MtlBuf *const *bufs,
    uint32_t nbufs,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx || !fn_name) return -1;
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = mtl_get_pipeline(ctx, fn_name, err_buf, err_cap);
        if (!pso) return -2;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "commandBuffer returned nil");
            return -3;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < nbufs; i++) {
            [enc setBuffer:bufs[i]->buffer offset:0 atIndex:i];
        }
        if (push_data && push_bytes > 0) {
            [enc setBytes:push_data length:push_bytes atIndex:nbufs];
        }
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            if (err_buf && err_cap > 0) {
                NSError *e = [cmd error];
                const char *msg = e ? [[e localizedDescription] UTF8String] : "MTLCommandBufferStatusError";
                snprintf(err_buf, err_cap, "%s: %s", fn_name, msg ? msg : "error");
            }
            return -4;
        }
        return 0;
    }
}

MtlBatch *mtl_batch_begin(MtlCtx *ctx) {
    if (!ctx) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) return NULL;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return NULL;
        MtlBatch *b = (MtlBatch *)calloc(1, sizeof(MtlBatch));
        b->cmd = cmd;
        b->enc = enc;
        b->dispatches = 0;
        return b;
    }
}

int32_t mtl_batch_dispatch(
    MtlCtx *ctx,
    MtlBatch *batch,
    const char *fn_name,
    MtlBuf *const *bufs,
    uint32_t nbufs,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx || !batch || !fn_name) return -1;
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = mtl_get_pipeline(ctx, fn_name, err_buf, err_cap);
        if (!pso) return -2;
        if (batch->dispatches > 0) {
            [batch->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [batch->enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < nbufs; i++) {
            [batch->enc setBuffer:bufs[i]->buffer offset:0 atIndex:i];
        }
        if (push_data && push_bytes > 0) {
            [batch->enc setBytes:push_data length:push_bytes atIndex:nbufs];
        }
        [batch->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        batch->dispatches++;
        return 0;
    }
}

int32_t mtl_batch_commit_wait(MtlBatch *batch, char *err_buf, size_t err_cap) {
    if (!batch) return -1;
    int32_t rc = 0;
    @autoreleasepool {
        [batch->enc endEncoding];
        [batch->cmd commit];
        [batch->cmd waitUntilCompleted];
        if ([batch->cmd status] == MTLCommandBufferStatusError) {
            if (err_buf && err_cap > 0) {
                NSError *e = [batch->cmd error];
                const char *msg = e ? [[e localizedDescription] UTF8String] : "MTLCommandBufferStatusError";
                snprintf(err_buf, err_cap, "batch: %s", msg ? msg : "error");
            }
            rc = -4;
        }
        batch->enc = nil;
        batch->cmd = nil;
        free(batch);
    }
    return rc;
}

MtlBuf *mtl_buf_alloc_private(MtlCtx *ctx, size_t bytes) {
    if (!ctx) return NULL;
    size_t alloc_bytes = bytes == 0 ? 16 : bytes;
    @autoreleasepool {
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:alloc_bytes options:MTLResourceStorageModePrivate];
        if (!buf) return NULL;
        MtlBuf *h = (MtlBuf *)calloc(1, sizeof(MtlBuf));
        h->buffer = buf;
        h->size = bytes;
        return h;
    }
}

typedef struct MtlSlot {
    uint32_t index;
    MtlBuf *buf;
    const void *bytes;
    uint32_t len;
} MtlSlot;

int32_t mtl_dispatch_slots(
    MtlCtx *ctx,
    const char *fn_name,
    const MtlSlot *slots,
    uint32_t nslots,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx || !fn_name) return -1;
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = mtl_get_pipeline(ctx, fn_name, err_buf, err_cap);
        if (!pso) return -2;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "commandBuffer returned nil");
            return -3;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < nslots; i++) {
            if (slots[i].buf) {
                [enc setBuffer:slots[i].buf->buffer offset:0 atIndex:slots[i].index];
            } else if (slots[i].bytes && slots[i].len > 0) {
                [enc setBytes:slots[i].bytes length:slots[i].len atIndex:slots[i].index];
            }
        }
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            if (err_buf && err_cap > 0) {
                NSError *e = [cmd error];
                const char *msg = e ? [[e localizedDescription] UTF8String] : "MTLCommandBufferStatusError";
                snprintf(err_buf, err_cap, "%s: %s", fn_name, msg ? msg : "error");
            }
            return -4;
        }
        return 0;
    }
}

int32_t mtl_batch_dispatch_slots(
    MtlCtx *ctx,
    MtlBatch *batch,
    const char *fn_name,
    const MtlSlot *slots,
    uint32_t nslots,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx || !batch || !fn_name) return -1;
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = mtl_get_pipeline(ctx, fn_name, err_buf, err_cap);
        if (!pso) return -2;
        if (batch->dispatches > 0) {
            [batch->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [batch->enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < nslots; i++) {
            if (slots[i].buf) {
                [batch->enc setBuffer:slots[i].buf->buffer offset:0 atIndex:slots[i].index];
            } else if (slots[i].bytes && slots[i].len > 0) {
                [batch->enc setBytes:slots[i].bytes length:slots[i].len atIndex:slots[i].index];
            }
        }
        [batch->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        batch->dispatches++;
        return 0;
    }
}

int32_t mtl_batch_commit_async(MtlBatch *batch) {
    if (!batch) return -1;
    @autoreleasepool {
        if (batch->enc) {
            [batch->enc endEncoding];
            batch->enc = nil;
        }
        [batch->cmd commit];
        return 0;
    }
}

int32_t mtl_batch_wait(MtlBatch *batch, char *err_buf, size_t err_cap) {
    if (!batch) return -1;
    int32_t rc = 0;
    @autoreleasepool {
        [batch->cmd waitUntilCompleted];
        if ([batch->cmd status] == MTLCommandBufferStatusError) {
            if (err_buf && err_cap > 0) {
                NSError *e = [batch->cmd error];
                const char *msg = e ? [[e localizedDescription] UTF8String] : "MTLCommandBufferStatusError";
                snprintf(err_buf, err_cap, "batch: %s", msg ? msg : "error");
            }
            rc = -4;
        }
        batch->cmd = nil;
        free(batch);
    }
    return rc;
}

void mtl_batch_abort(MtlBatch *batch) {
    if (!batch) return;
    @autoreleasepool {
        if (batch->enc) {
            [batch->enc endEncoding];
            batch->enc = nil;
        }
        if (batch->cmd && [batch->cmd status] >= MTLCommandBufferStatusCommitted &&
            [batch->cmd status] < MTLCommandBufferStatusCompleted) {
            [batch->cmd waitUntilCompleted];
        }
        batch->cmd = nil;
        free(batch);
    }
}
