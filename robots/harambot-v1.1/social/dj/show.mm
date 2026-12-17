#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <algorithm>
#include <vector>
#include <chrono>
using namespace std;
typedef id<MTLTexture> tex;
id<MTLDevice> dev;
id<MTLCommandQueue> queueG;
id<MTLLibrary> lib;
id<MTLComputePipelineState> make(NSString *nm) {
    NSError *e = nil;
    auto k = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:nm] error:&e];
    if (!k) {
        NSLog(@"Shader %@", e);
        exit(1);
    }
    return k;
}
tex alloc(int w, int h, MTLPixelFormat fmt, bool mip) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:mip];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModeShared;
    return [dev newTextureWithDescriptor:d];
}
static void readTex(tex t, FILE *fp) {
    size_t w = t.width, h = t.height;
    static vector<unsigned char> data;
    data.resize(w * h * 4);
    if (!fp || fread(data.data(), 4, w * h, fp) != w * h) {
        fprintf(stderr, "Incomplete input texture (%zu x %zu)\n", w, h);
        exit(2);
    }
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data.data() bytesPerRow:w * 4];
}
static void readFile(tex t, const char *dir, int i) {
    char name[256];
    snprintf(name, 255, "%s/%03d", dir, i);
    auto f = fopen(name, "rb");
    readTex(t, f);
    fclose(f);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "Metal unavailable\n");
            return 2;
        }
        queueG = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"light.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto bg = make(@"club"), fg = make(@"composite"), fx = make(@"finish");
        if (argc == 1)
            return 0;
        if (argc != 3 || string(argv[2]) != "run")
            return 2;
        int W = atoi(argv[1]), H = W * 16 / 9;
        int K = (W > 1200 ? 2 : 1), mw = W / K, mh = H / K;
        tex srcTex = alloc(W, H, MTLPixelFormatRGBA8Unorm, true),
            mask = alloc(864, 1536, MTLPixelFormatRGBA8Unorm, true);
        tex screen = alloc(1440, 900, MTLPixelFormatRGBA8Unorm, true),
            env = alloc(mw, mh, MTLPixelFormatRGBA16Float, true);
        tex mid = alloc(W, H, MTLPixelFormatRGBA16Float, true),
            dst = alloc(W, H, MTLPixelFormatRGBA8Unorm, false);
        vector<unsigned char> output(size_t(W) * H * 4);
        // Rows contain the origin, rotation, screen homography, object anchors and lens.
        float cameras[483][36];
        FILE *f = fopen("camera.bin", "rb");
        if (!f || fread(cameras, sizeof cameras, 1, f) != 1) {
            fprintf(stderr, "Missing or incomplete camera.bin\n");
            return 1;
        }
        fclose(f);
        float c[1024] = {};
        auto time0 = chrono::steady_clock::now();
        int count = 0;
        for (int i = 0; i < 483; ++i)
            @autoreleasepool {
                memcpy(c, cameras[i], sizeof cameras[0]);
                c[36] = float(i);
                c[37] = float(W);
                c[38] = float(H);
                memcpy(c + 40, cameras[max(0, i - 1)], sizeof cameras[0]);
                readTex(srcTex, stdin);
                readFile(mask, "m", i);
                readFile(screen, "ui", max(231, i));
                auto buf = [queueG commandBuffer];
                auto mip = [&](tex t) {
                    auto e = [buf blitCommandEncoder];
                    [e generateMipmapsForTexture:t];
                    [e endEncoding];
                };
                auto draw = [&](id<MTLComputePipelineState> pipe, vector<tex> ts) {
                    auto e = [buf computeCommandEncoder];
                    [e setComputePipelineState:pipe];
                    [e setBytes:c length:sizeof(c) atIndex:0];
                    for (int j = 0; j < ts.size(); j++)
                        [e setTexture:ts[j] atIndex:j];
                    [e dispatchThreads:MTLSizeMake(ts[0].width, ts[0].height, 1)
                        threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                    [e endEncoding];
                };
                mip(srcTex);
                mip(mask);
                mip(screen);
                draw(bg, {env, srcTex, mask});
                mip(env);
                draw(fg, {mid, env, srcTex, mask, screen});
                mip(mid);
                draw(fx, {dst, mid});
                [buf commit];
                [buf waitUntilCompleted];
                if (buf.status == MTLCommandBufferStatusError) {
                    NSLog(@"%@", buf.error);
                    return 1;
                }
                [dst getBytes:output.data()
                    bytesPerRow:4 * W
                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                    mipmapLevel:0];
                if (fwrite(output.data(), 4, size_t(W) * H, stdout) != size_t(W) * H)
                    return 3;
                ++count;
                if (count % 30 == 0 || count == 483) {
                    float time = chrono::duration<float>(chrono::steady_clock::now() - time0).count();
                    fprintf(stderr, "rendered %d / %lu  %.1f fps  %.1fs\n", count, 483UL, count / time, time);
                }
            }
    }
}
