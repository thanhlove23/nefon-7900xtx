#include "kernel_contract.cuh"

namespace hf {
namespace {
constexpr int THREADS=256, ITEMS=2048;
constexpr float NONE=-1e30f;
struct Top { float score; uint32_t priority; };

__device__ __forceinline__ Top empty_top() { return {NONE,~uint32_t(0)}; }
__device__ __forceinline__ Top pick(Top a,Top b) {
    return b.score>a.score || (b.score==a.score && b.priority<a.priority) ? b : a;
}
__device__ __forceinline__ uint32_t tie_priority(int i) {
    // Legacy's 128,64,...,1 butterfly prefers bit-reversed thread order on ties.
    // Each original thread prefers the first i it saw. Active-block order is significant.
    return ((__builtin_bitreverse32(uint32_t(i)&255u)>>24)<<16) | (uint32_t(i)>>8);
}
__device__ __forceinline__ Top scan(const float* logits,const int32_t* ids,int begin,int end) {
    float score=NONE;
    int pos=-1;
    for(int i=begin+threadIdx.x;i<end;i+=THREADS) {
        const int tok=ids[i>>7]*128+(i&127);
        if(tok>=0 && tok<ModelConfig::VOCAB_SIZE && logits[tok]>score) {
            score=logits[tok]; pos=i;
        }
    }
    return pos>=0 ? Top{score,tie_priority(pos)} : empty_top();
}
__device__ __forceinline__ Top warp_top(Top a) {
    #pragma unroll
    for(int off=16;off;off>>=1) {
        Top b{__shfl_down(a.score,off,32),__shfl_down(a.priority,off,32)};
        a=pick(a,b);
    }
    return a;
}
__device__ __forceinline__ Top block_top(Top a,Top* shared) {
    const int lane=threadIdx.x&31;
    a=warp_top(a);
    if(lane==0)shared[threadIdx.x>>5]=a;
    __syncthreads();
    if(threadIdx.x<32)a=warp_top(threadIdx.x<8 ? shared[threadIdx.x] : empty_top());
    return a;
}

__global__ __launch_bounds__(THREADS)
void mac_draft_top1_partial(const float* logits,const int32_t* ids,const int32_t* count,int capacity,Top* partial) {
    const int n=*count;
    const int begin=blockIdx.x*ITEMS;
    if(n<=0 || n>capacity || begin>=n*128)return;
    __shared__ Top shared[8];
    const Top a=block_top(scan(logits,ids,begin,min(begin+ITEMS,n*128)),shared);
    if(threadIdx.x==0)partial[blockIdx.x]=a;
}

__global__ __launch_bounds__(THREADS)
void mac_draft_top1_final(const float* logits,const int32_t* ids,const int32_t* count,
                         int capacity,const Top* partial,int64_t* output) {
    const int n=*count;
    // Defensive overflow: with a valid longer active list, keep all IDs rather than truncate.
    // Graph construction normally selects a capacity >= n; full-vocab fallback belongs to the caller.
    const int parts=n>0 ? (n*128+ITEMS-1)/ITEMS : 0;
    const Top mine=n>capacity ? scan(logits,ids,0,n*128) :
        (threadIdx.x<parts ? partial[threadIdx.x] : empty_top());
    __shared__ Top shared[8];
    const Top a=block_top(mine,shared);
    if(threadIdx.x==0) {
        const int i=int(((a.priority&0xffffu)<<8) | (__builtin_bitreverse32(a.priority>>16)>>24));
        *output=a.priority==~uint32_t(0) ? 0 : int64_t(ids[i>>7])*128+(i&127);
    }
}
} // namespace

bool try_launch_mac_draft_top1(
    const float* logits, const int32_t* ids, const int32_t* count,
    int capacity,int64_t* output,float* margin_out,void* scratch,
    bool enabled,cudaStream_t stream) {
    if(!enabled || margin_out || !scratch || !count || (capacity!=768 && capacity!=1536))return false;
    const int grid=(capacity*128+ITEMS-1)/ITEMS;
    ScopedScratchRange::observe(scratch,static_cast<size_t>(grid)*sizeof(Top));
    auto* partial=static_cast<Top*>(scratch);
    mac_draft_top1_partial<<<grid,THREADS,0,stream>>>(logits,ids,count,capacity,partial);
    mac_draft_top1_final<<<1,THREADS,0,stream>>>(logits,ids,count,capacity,partial,output);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
} // namespace hf
