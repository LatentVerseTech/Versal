// sm_120 BF16 patch projection. Preserve all 48 FP32 updates per lane,
// then reduce by distances 16, 8, 4, 2, 1 and add the original BF16 bias.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
using bf = __nv_bfloat16;
template<int R,int C>
__global__ void patch_dot(const bf* __restrict__ x,const bf* __restrict__ w,
                          const bf* __restrict__ bias,bf* __restrict__ out) {
    const int row=blockIdx.y*R;
    const int col=(blockIdx.x*4+threadIdx.y)*C;
    const int lane=threadIdx.x;
    float sum[R][C]={};
    #pragma unroll 6
    for(int t=0;t<48;++t) {
        const int k=t*32+lane;
        float a[R],b[C];
        #pragma unroll
        for(int i=0;i<R;++i) a[i]=__bfloat162float(x[(row+i)*1536+k]);
        #pragma unroll
        for(int j=0;j<C;++j) b[j]=__bfloat162float(w[(col+j)*1536+k]);
        #pragma unroll
        for(int i=0;i<R;++i) {
            #pragma unroll
            for(int j=0;j<C;++j) sum[i][j]+=a[i]*b[j];
        }
    }
    #pragma unroll
    for(int i=0;i<R;++i) {
        #pragma unroll
        for(int j=0;j<C;++j) {
            float a=sum[i][j];
            #pragma unroll
            for(int k=16;k>0;k/=2) a+=__shfl_down_sync(0xffffffff,a,k);
            if(!lane) out[(row+i)*1152+col+j]=__float2bfloat16_rn(a+__bfloat162float(bias[col+j]));
        }
    }
}
}
extern "C" void project(const bf* x,const bf* w,const bf* bias,bf* out,int n,
                        cudaStream_t s,int r,int c) {
#define LAUNCH(R,C) if (r==R && c==C) return patch_dot<R,C><<<dim3(288/C,n/R),dim3(32,4),0,s>>>(x,w,bias,out)
    LAUNCH(1,1); LAUNCH(2,2); LAUNCH(2,4); LAUNCH(4,2); LAUNCH(4,4);
    LAUNCH(4,8); LAUNCH(8,4); LAUNCH(8,8); LAUNCH(8,2); LAUNCH(16,2);
#undef LAUNCH
}
