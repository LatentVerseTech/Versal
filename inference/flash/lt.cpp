// CUDA 12 cuBLASLt bindings. Torch owns inputs, output, scratch space and stream.
// Compile only for the optional tuned BF16 path. No global BLAS settings.
#include <cublasLt.h>
#include <cstdint>
#include <new>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace {
struct Plan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t choices[192]{};
    int count = 0;
    size_t bytes = 0;
    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
}

extern "C" void release_lt(Plan* p) { delete p; }

static Plan* prepare_layout(int m, int n, int k, size_t bytes, int *count, bool columns,
                           bool query=true, int pad=0) {
    Plan* p = new(std::nothrow) Plan;
    if (!p) return nullptr;
    p->bytes = bytes;
    const cublasOperation_t trans = columns ? CUBLAS_OP_N : CUBLAS_OP_T;
    // Y column-major [N,M] = W [N,K] @ X [K,M]. The optionally
    // pretransposed weight has unit stride along N instead of K.
    if (cublasLtCreate(&p->handle)
        || cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F)
        || cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans))
        || cublasLtMatrixLayoutCreate(&p->w,CUDA_R_16BF,columns?n:k,columns?k:n,(columns?n:k)+pad)
        || cublasLtMatrixLayoutCreate(&p->x,CUDA_R_16BF,k,m,k)
        || cublasLtMatrixLayoutCreate(&p->y,CUDA_R_16BF,n,m,n)
        || cublasLtMatmulPreferenceCreate(&p->pref)
        || cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &p->bytes,sizeof(p->bytes))
        || (query && cublasLtMatmulAlgoGetHeuristic(p->handle,p->op,p->w,p->x,p->y,p->y,
                                                   p->pref,40,p->choices,&p->count))) {
        delete p;
        return nullptr;
    }
    *count = p->count;
    return p;
}

extern "C" Plan* prepare_lt(int m, int n, int k, size_t bytes, int *count) {
    return prepare_layout(m,n,k,bytes,count,false);
}

namespace {
using Algo=cublasLtMatmulAlgo_t;
using Result=cublasLtMatmulHeuristicResult_t;
using Dims=std::array<int,5>;
int get(const Algo& a,cublasLtMatmulAlgoConfigAttributes_t key) {
    int v=0;
    cublasLtMatmulAlgoConfigGetAttribute(&a,key,&v,sizeof(v),nullptr);
    return v;
}
Dims dims(const Algo& a) {
    return {get(a,CUBLASLT_ALGO_CONFIG_ID),get(a,CUBLASLT_ALGO_CONFIG_TILE_ID),
            get(a,CUBLASLT_ALGO_CONFIG_STAGES_ID),std::max(1,get(a,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)),
            get(a,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)};
}
using Extra=std::array<int,2>;
Extra extra(const Algo& a) {
    return {get(a,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),get(a,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION)};
}
void add(Plan* p, Algo algo, int splits, int reduction, bool detailed=false) {
    if(p->count>=192 || reduction==CUBLASLT_REDUCTION_SCHEME_INPLACE) return;
    if(cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&splits,sizeof(splits))
       || cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&reduction,sizeof(reduction)))
        return;
    auto d=dims(algo);
    for(int j=0;j<p->count;++j)
        if(dims(p->choices[j].algo)==d && (!detailed || extra(p->choices[j].algo)==extra(algo))) return;
    Result record{};
    if(!cublasLtMatmulAlgoCheck(p->handle,p->op,p->w,p->x,p->y,p->y,&algo,&record)
            &&record.state==CUBLAS_STATUS_SUCCESS&&record.workspaceSize<=p->bytes) {
        record.algo=algo;
        p->choices[p->count++]=record;
    }
}

std::vector<int> capabilities(const Algo& a,cublasLtMatmulAlgoCapAttributes_t attr) {
    size_t bytes=0;
    if(cublasLtMatmulAlgoCapGetAttribute(&a,attr,nullptr,0,&bytes)||!bytes)
        return {0};
    std::vector<int> values(bytes/sizeof(int));
    if(cublasLtMatmulAlgoCapGetAttribute(&a,attr,values.data(),bytes,&bytes)) return {0};
    return values;
}
void enumerate(Plan* p,int splits,int reduction) {
    int ids[128],n=0;
    constexpr auto bf=CUDA_R_16BF;
    if(cublasLtMatmulAlgoGetIds(p->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,bf,bf,bf,bf,128,ids,&n))
        return;
    for(int i=0;i<n&&p->count<192;++i) {
        Algo a;
        if(cublasLtMatmulAlgoInit(p->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,bf,bf,bf,bf,ids[i],&a))
            continue;
        auto tiles=capabilities(a,CUBLASLT_ALGO_CAP_TILE_IDS);
        auto stages=capabilities(a,CUBLASLT_ALGO_CAP_STAGES_IDS);
        int sw=0,cust=0;
        cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,&sw,sizeof(sw),nullptr);
        cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,&cust,sizeof(cust),nullptr);
        auto set=[&](cublasLtMatmulAlgoConfigAttributes_t k,int v) {
            return !cublasLtMatmulAlgoConfigSetAttribute(&a,k,&v,sizeof(v));
        };
        for(int opt=0;opt<=cust&&p->count<192;++opt) {
            if(opt && !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,opt)) continue;
            for(int s=0;s<=std::min(1,sw);++s) {
                if(sw && !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,s)) continue;
                for(int tile:tiles) {
                    if(tile && !set(CUBLASLT_ALGO_CONFIG_TILE_ID,tile)) continue;
                    for(int stage:stages) {
                        if(stage && !set(CUBLASLT_ALGO_CONFIG_STAGES_ID,stage)) continue;
                        add(p,a,splits,reduction,true);
                    }
                }
            }
        }
    }
}
}

extern "C" void describe_extra(Plan* p,int i,int *dst) {
    auto d=extra(p->choices[i].algo);
    std::copy(d.begin(),d.end(),dst);
}
extern "C" void describe_lt(Plan* p,int i,int *dst) {
    auto d=dims(p->choices[i].algo);
    std::copy(d.begin(),d.end(),dst);
}

// Common shapes have measured tiles. Try one legal algorithm before asking
// Lt for hundreds of alternative tiles. The engine still runs the native
// projection and compares its BF16 output on real input before capture.
extern "C" Plan* prepare_hint(int m,int n,int k,size_t bytes,int columns,
                              const int* reference,int tile,int stages,int pad) {
    int count=0;
    std::unique_ptr<Plan> p(prepare_layout(m,n,k,bytes,&count,columns,false,pad));
    if(!p || reference[0]!=21) return nullptr;
    Algo a;
    constexpr auto bf=CUDA_R_16BF;
    if(cublasLtMatmulAlgoInit(p->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,bf,bf,bf,bf,reference[0],&a)
       || cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile))
       || cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stages,sizeof(stages)))
        return nullptr;
    add(p.get(),a,reference[3],reference[4]);
    return p->count ? p.release() : nullptr;
}

// Transfer the reduction used by an unmerged native projection to a larger
// tile grid. Keep split count and FP32/BF16 reduction type fixed. The caller
// compares each candidate with production GEMMs before it can be captured.
extern "C" Plan* prepare_like(int m,int n,int k,int original_m,int original_n,
                              size_t bytes,int wide,int columns,int *count,int *reference) {
    int ignored=0;
    std::unique_ptr<Plan> src(prepare_lt(original_m,original_n,k,8u*1024*1024,&ignored));
    if(!src||!src->count) return nullptr;
    auto d=dims(src->choices[0].algo);
    std::copy(d.begin(),d.end(),reference);
    const int splits=d[3], reduction=d[4];
    if(reduction==CUBLASLT_REDUCTION_SCHEME_INPLACE) return nullptr;
    Plan* p=prepare_layout(m,n,k,bytes,&ignored,columns);
    if(!p) return nullptr;
    Result initial[96];
    std::copy(p->choices,p->choices+p->count,initial);
    int start=p->count;
    p->count=0;
    add(p,src->choices[0].algo,splits,reduction);
    for(int j=0;j<start;++j) add(p,initial[j].algo,splits,reduction);
    for(int j=1;j<src->count;++j) add(p,src->choices[j].algo,splits,reduction);
    // The top sm_120 heuristics typically return only two or three distinct
    // tiles for these skinny M. Ask Lt to validate the other tensor core
    // tile/stage combinations before timing them under the same reduction.
    if(wide && d[0]==21) {
        for(int tile: {11,12,13,14,15,16,17,18,19,20,21,23,24,26,27,28,29,30,31}) {
            for(int stage: {7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,25}) {
                if(stage==25 && wide!=3) continue;
                Algo a=src->choices[0].algo;
                if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile))
                   || cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,sizeof(stage))) continue;
                add(p,a,splits,reduction);
            }
        }
    }
    if(wide==2) enumerate(p,splits,reduction);
    *count=p->count;
    return p;
}

extern "C" int run_lt(Plan* p, int algo, const void *w, const void *x, void *y,
                      void *workspace, cudaStream_t stream) {
    const float alpha = 1.f, beta = 0.f;
    if (algo < 0 || algo >= p->count || p->choices[algo].state != CUBLAS_STATUS_SUCCESS)
        return -1;
    return cublasLtMatmul(p->handle,p->op,&alpha,w,p->w,x,p->x,&beta,y,p->y,y,p->y,
                          &p->choices[algo].algo,workspace,p->bytes,stream);
}

extern "C" int bias_lt(Plan* p, int algo, const void *w,const void *x,void *y,
                       void *workspace,cudaStream_t stream,const void *bias) {
    cublasLtEpilogue_t epi=CUBLASLT_EPILOGUE_BIAS;
    if(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_EPILOGUE,&epi,sizeof(epi))
       || cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)))
        return -1;
    return run_lt(p,algo,w,x,y,workspace,stream);
}
