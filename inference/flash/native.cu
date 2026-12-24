// sm_120, torch 2.11.0+cu130. Keep the production BF16 round points and
// separate Inductor and eager ATen reductions. No fast-math approximation.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
using bf = __nv_bfloat16;
struct alignas(8) Quad { bf v[4]; };
constexpr unsigned all=0xffffffffu;
__device__ __forceinline__ float f(bf x) {return __bfloat162float(x);}
__device__ __forceinline__ bf b(float x) {return __float2bfloat16_rn(x);}
__device__ __forceinline__ float silu(float x) {return x/(1.f+expf(-x));}
__device__ __forceinline__ float down_sum(float a, bool descending=false) {
    if (descending) {
        // PyTorch 2.11 CUDA Reduce.cuh uses descending shuffle offsets.
        #pragma unroll
        for (int i=16;i>0;i/=2) a+=__shfl_down_sync(all,a,i);
    } else {
        #pragma unroll
        for (int i=1;i<32;i*=2) a+=__shfl_down_sync(all,a,i);
    }
    return __shfl_sync(all,a,0);
}

// ATen reduces contiguous wide rows as float4 streams down a single warp.
// Each warp at the start of the block contributes one vector per lane.
// Keep the full-row ATen reduction for the two or six condition tokens.
template<int W,bool Residual>
__device__ void ordinary(int row,const bf* x,const bf* dx,const bf* weight,bf* res,bf* y,
                         float eps,float4* shared) {
    constexpr int iters=W/128;
    int t=threadIdx.x;
    if (t >= W/4) return;
    int i=row*W+t*4;
    Quad a=*reinterpret_cast<const Quad*>(x+i);
    Quad z=*reinterpret_cast<const Quad*>(weight+t*4);
    if constexpr(Residual) {
        Quad d=*reinterpret_cast<const Quad*>(dx+i);
        #pragma unroll
        for(int j=0;j<4;++j) a.v[j]=__hadd(a.v[j],d.v[j]);
        *reinterpret_cast<Quad*>(res+i)=a;
    }
    float4 v=make_float4(f(a.v[0]),f(a.v[1]),f(a.v[2]),f(a.v[3]));
    shared[t]=make_float4(v.x*v.x,v.y*v.y,v.z*v.z,v.w*v.w);
    __syncthreads();
    if(t<32) {
        float4 acc=shared[t];
        #pragma unroll
        for(int j=1;j<iters;++j) {
            float4 u=shared[t+j*32];
            acc.x+=u.x; acc.y+=u.y; acc.z+=u.z; acc.w+=u.w;
        }
        float ss=down_sum(((acc.x+acc.y)+acc.z)+acc.w, W!=4096);
        if(t==0) shared[0].x=rsqrtf(ss/W+eps);
    }
    __syncthreads();
    float inv=shared[0].x;
    #pragma unroll
    for(int j=0;j<4;++j) a.v[j]=b((f(a.v[j])*inv)*(1.f+f(z.v[j])));
    *reinterpret_cast<Quad*>(y+i)=a;
}

template<bool Residual, int W=2048,int Rows=52>
__global__ void act_rms(const bf* x,const bf* update,const bf* prev,const bf* weight,
                        const bf* mod,bf* res,bf* y,float eps) {
    __shared__ float4 shared[512];
    int t=threadIdx.x;
    int row=blockIdx.x;
    if(row%Rows < Rows-50) {
        ordinary<W,Residual>(row,x,update,weight,res,y,eps,shared);
        return;
    }
    // torch.compile(_adaptive_values) sees row stride 4096 in production.
    // Its logical 1024/2048-vector is reduced by a 512 thread block.
    float v[W/512];
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<W/512;++j) {
        int c=t+512*j, i=row*W+c;
        bf a=x[i];
        if constexpr(Residual) {
            bf delta=__hmul_rn(update[i],prev[2*W+c]);
            a=__hadd(a,delta);
            res[i]=a;
        }
        v[j]=f(a);
        ss+=v[j]*v[j];
    }
    #pragma unroll
    for(int j=16;j>0;j/=2) ss+=__shfl_xor_sync(all,ss,j);
    if((t%32)==0) shared[t/32].x=ss;
    __syncthreads();
    ss=shared[t%16].x;
    #pragma unroll
    for(int j=8;j>0;j/=2) ss+=__shfl_xor_sync(all,ss,j);
    float inv=rsqrtf(ss/W+eps);
    #pragma unroll
    for(int j=0;j<W/512;++j) {
        int c=t+512*j, i=row*W+c;
        y[i]=b(__fmaf_rn(v[j]*inv,1.f+f(mod[c]),f(mod[W+c])));
    }
}

template<bool Residual>
__global__ void prefix_rms(const bf* x,const bf* update,const bf* w,bf* res,bf* y,float eps) {
    __shared__ float4 shared[1024];
    ordinary<4096,Residual>(blockIdx.x,x,update,w,res,y,eps,shared);
}

template<bool Mapped>
__global__ void norm_gate(const bf* x,const bf* gate,const bf* weight,bf* y,int sz,float eps,
                          const int* rows,const bf* tail) {
    int row=blockIdx.x*8+threadIdx.x/32;
    int lane=threadIdx.x%32;
    int target=row*128+lane;
    int start=target;
    if constexpr(Mapped) {
        int source=rows[row/32];
        if(source<0) { x=tail; source=-1-source; }
        start=source*4096+(row%32)*128+lane;
    }
    int gi=(row/32)*sz+(row%32)*128+lane;
    float v[4],g[4],ss=0.f;
    #pragma unroll
    for(int j=0;j<4;++j) {
        v[j]=f(x[start+32*j]);
        g[j]=f(gate[gi+32*j]);
        ss+=v[j]*v[j];
    }
    float inv=rsqrtf(down_sum(ss)/128.f+eps);
    #pragma unroll
    for(int j=0;j<4;++j) {
        bf n=__hmul(b(v[j]*inv),weight[lane+32*j]);
        y[target+32*j]=b(f(n)*silu(g[j]));
    }
}

__global__ void swiglu(const bf* gate,const bf* up,bf* y,int stride) {
    int c=blockIdx.x*1024+threadIdx.x*4;
    int i=blockIdx.y*stride+c;
    Quad g=*reinterpret_cast<const Quad*>(gate+i);
    Quad u=*reinterpret_cast<const Quad*>(up+i);
    #pragma unroll
    for(int j=0;j<4;++j) g.v[j]=__hmul(b(silu(f(g.v[j]))),u.v[j]);
    *reinterpret_cast<Quad*>(y+blockIdx.y*(gridDim.x*1024)+c)=g;
}
}

extern "C" void normal(const bf* x,const bf* w,const bf* mod,const bf* dx,const bf* prev,
                       bf* r,bf* y,int rows,float eps,cudaStream_t stream) {
    if(mod) {
        if(dx) act_rms<true><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
        else act_rms<false><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
    } else {
        if(dx) prefix_rms<true><<<rows,1024,0,stream>>>(x,dx,w,r,y,eps);
        else prefix_rms<false><<<rows,1024,0,stream>>>(x,dx,w,r,y,eps);
    }
}

extern "C" void normgate(const bf* x,const bf* z,const bf* w,bf* y,int rows,int stride,float eps,cudaStream_t stream) {
    norm_gate<false><<<rows/8,256,0,stream>>>(x,z,w,y,stride,eps,nullptr,nullptr);
}

extern "C" void gathered_normgate(const bf* x,const bf* z,const bf* w,bf* y,const int* map,const bf* tail,
                                  int rows,int stride,float eps,cudaStream_t stream) {
    norm_gate<true><<<rows/8,256,0,stream>>>(x,z,w,y,stride,eps,map,tail);
}

extern "C" void silumul(const bf* gate,const bf* up,bf* y,int rows,int width,int stride,cudaStream_t stream) {
    swiglu<<<dim3(width/1024,rows),256,0,stream>>>(gate,up,y,stride);
}

// One warp reduces a 256-coordinate Q or K head. Normalization uses the
// native ATen float4 order. Rotary multiplications round independently.
namespace {
__device__ __forceinline__ int query_index(int t,int h,int form) {
    // Form 1 folds four query heads into sequence, form 2 moves the
    // four independent KV groups to batch. Both leave K positions intact.
    if(form==1) return t*16+(h%4)*4+h/4;
    if(form==2) return ((t/52*4+h/4)*52+t%52)*4+h%4;
    return t*16+h;
}
template<int GROUPS,bool DIRECT>
__global__ void norm_rotary(const bf* qg,const bf* k,const bf* qw,const bf* kw,
                            const bf* co,const bf* si,bf* query,bf* key,bf* gate,
                            int sq,int sk,float eps,int form,bf* values,const int* starts,int width) {
    int token=query?blockIdx.x/GROUPS:blockIdx.x;
    int head=(query?blockIdx.x%GROUPS:4)*4+threadIdx.x/32;
    int lane=threadIdx.x%32;
    bool q=head<16;
    int dst=(q?query_index(token,head,form):(token*4+head-16))*256;
    const bf* src=q?qg+token*sq+head*512:k+token*sk+(head-16)*256;
    if constexpr(DIRECT) {
        if(!q) {
            int seq=token/52;
            int col=starts[seq]+token%52;
            dst=((seq*4+head-16)*width+col)*256;
            // One packed projection contains K immediately followed by V.
            // Each warp owns a complete 256-channel KV head.
            #pragma unroll
            for(int j=0;j<2;++j) {
                int c=lane*4+128*j;
                *reinterpret_cast<Quad*>(values+dst+c)=*reinterpret_cast<const Quad*>(src+1024+c);
            }
        }
    }
    const bf* w=q?qw:kw;
    bf* y=(q?query:key)+dst;
    Quad a[2],wt[2];
    #pragma unroll
    for(int j=0;j<2;++j) {
        int c=lane*4+128*j;
        a[j]=*reinterpret_cast<const Quad*>(src+c);
        wt[j]=*reinterpret_cast<const Quad*>(w+c);
        if(q && gate) *reinterpret_cast<Quad*>(gate+dst+c)=*reinterpret_cast<const Quad*>(src+c+256);
    }
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<4;++j) {
        float x0=f(a[0].v[j]),x1=f(a[1].v[j]);
        ss+=x0*x0+x1*x1;
    }
    float inv=rsqrtf(down_sum(ss)/256.f+eps);
    #pragma unroll
    for(int u=0;u<2;++u) {
        #pragma unroll
        for(int j=0;j<4;++j) a[u].v[j]=b((f(a[u].v[j])*inv)*(1.f+f(wt[u].v[j])));
    }
    if(lane<16) {
        Quad cs=*reinterpret_cast<const Quad*>(co+token*64+lane*4);
        Quad sn=*reinterpret_cast<const Quad*>(si+token*64+lane*4);
        #pragma unroll
        for(int j=0;j<4;++j) {
            float other=__shfl_xor_sync(0xffffu,f(a[0].v[j]),8);
            bf buddy=b(lane<8?-other:other);
            a[0].v[j]=__hadd(__hmul_rn(cs.v[j],a[0].v[j]),__hmul_rn(sn.v[j],buddy));
        }
    }
    #pragma unroll
    for(int j=0;j<2;++j) *reinterpret_cast<Quad*>(y+lane*4+128*j)=a[j];
}
}
extern "C" void rotary(const bf* qg,const bf* k,const bf* qw,const bf* kw,
                        const bf* co,const bf* si,bf* qout,bf* kout,bf* gate,
                        int rows,int sq,int sk,float eps,cudaStream_t stream,int form) {
    norm_rotary<5,false><<<rows*(qout?5:1),128,0,stream>>>(qg,k,qw,kw,co,si,qout,kout,gate,sq,sk,
                                                        eps,form,nullptr,nullptr,0);
}

namespace {
template<int dim>
__global__ void vit_rotary(const bf* qkv,const float* co,const float* si,bf* out,int count) {
    int t=blockIdx.x;
    int field=blockIdx.y;
    int i=threadIdx.x;
    constexpr int groups = dim / 8, width = 16 * dim;
    int c=(i/groups)*dim+(i%groups)*4;
    int start=t*(3*width)+field*width+c;
    int trig=t*dim+(i%groups)*4;
    Quad lo=*reinterpret_cast<const Quad*>(qkv+start);
    Quad hi=*reinterpret_cast<const Quad*>(qkv+start+dim/2);
    Quad a,z;
    #pragma unroll
    for(int j=0;j<4;++j) {
        float x=f(lo.v[j]),y=f(hi.v[j]);
        a.v[j]=b(__fadd_rn(__fmul_rn(x,co[trig+j]),__fmul_rn(-y,si[trig+j])));
        z.v[j]=b(__fadd_rn(__fmul_rn(y,co[trig+dim/2+j]),__fmul_rn(x,si[trig+dim/2+j])));
    }
    int dst=(field*count+t)*width+c;
    *reinterpret_cast<Quad*>(out+dst)=a;
    *reinterpret_cast<Quad*>(out+dst+dim/2)=z;
}
}

extern "C" void vit_rotate(const bf* x,const float* co,const float* si,bf* y,int t,int head_dim,cudaStream_t stream) {
    if(head_dim==64) vit_rotary<64><<<dim3(t,2),128,0,stream>>>(x,co,si,y,t);
    else if(head_dim==72) vit_rotary<72><<<dim3(t,2),144,0,stream>>>(x,co,si,y,t);
}

namespace {
__device__ __forceinline__ bf sigmoid_bf(bf x) {return b(1.f/(1.f+expf(-f(x))));}
__global__ void beta_decay(const bf* ba,const float* neg_a,const float* bias,
                           bf* beta,float* decay,int n) {
    int j=blockIdx.x*256+threadIdx.x;
    if (j>=n) return;
    int i=(j/32)*64+j%32;
    float x=f(ba[i+32])+bias[j%32];
    beta[j]=sigmoid_bf(ba[i]);
    decay[j]=neg_a[j%32]*(x>20.f?x:log1pf(expf(x)));
}

__global__ void gated_attention(const bf* y,const bf* qg,bf* out,int stride,int form) {
    int t=blockIdx.y;
    int h=blockIdx.x;
    int c=threadIdx.x*4;
    int dst=t*4096+h*256+c;
    Quad a=*reinterpret_cast<const Quad*>(y+query_index(t,h,form)*256+c);
    Quad g=*reinterpret_cast<const Quad*>(qg+t*stride+h*512+256+c);
    #pragma unroll
    for (int j=0;j<4;++j) a.v[j]=__hmul(a.v[j],sigmoid_bf(g.v[j]));
    *reinterpret_cast<Quad*>(out+dst)=a;
}
}
extern "C" void gdn_params(const bf* ba,const float* neg_a,const float* bias,bf* beta,
                           float* decay,int n,cudaStream_t s) {
    beta_decay<<<(n+255)/256,256,0,s>>>(ba,neg_a,bias,beta,decay,n);
}

extern "C" void attention_gate(const bf* y,const bf* qg,bf* out,int rows,int stride,cudaStream_t s,int form) {
    gated_attention<<<dim3(16,rows),64,0,s>>>(y,qg,out,stride,form);
}

namespace {
using u8=unsigned char;
template<bool Horizontal, int K>
__global__ void resample(const u8* src,const int2* table,u8* dst,int n,int from,int to,
                         int row,int taps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int p=(i/row)%to;
    int base=(i/(to*row))*(from*row)+i%row;
    int sum=1<<21;
    #pragma unroll
    for (int j=0;j<(K?K:taps);++j) {
        int2 v=table[p+j*to];
        sum+=int(src[base+v.x*row])*v.y;
    }
    dst[i]=u8(min(255,max(0,sum>>22)));
}
}

extern "C" void resize_rgb(const u8* src,const int2* x,const int2* y,u8* mid,u8* dst,int n,
                           int h,int w,int rh,int rw,int kx,int ky,cudaStream_t s) {
    int nx=n*h*rw*3,ny=n*rh*rw*3;
    if(kx==10) resample<true,10><<<(nx+255)/256,256,0,s>>>(src,x,mid,nx,w,rw,3,kx);
    else resample<true,0><<<(nx+255)/256,256,0,s>>>(src,x,mid,nx,w,rw,3,kx);
    if(ky==10) resample<false,10><<<(ny+255)/256,256,0,s>>>(mid,y,dst,ny,h,rh,rw*3,ky);
    else resample<false,0><<<(ny+255)/256,256,0,s>>>(mid,y,dst,ny,h,rh,rw*3,ky);
}

extern "C" void wrist_norm(const bf* x,const bf* w,const bf* mod,const bf* dx,const bf* prev,
                       bf* r,bf* y,int rows,float eps,cudaStream_t stream) {
    if(rows==52 || rows==104) {
        if(dx) act_rms<true,1024,52><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
        else act_rms<false,1024,52><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
        return;
    }
    if(dx) act_rms<true,1024,56><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
    else act_rms<false,1024,56><<<rows,512,0,stream>>>(x,dx,prev,w,mod,r,y,eps);
}
