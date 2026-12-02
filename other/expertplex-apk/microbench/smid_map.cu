// What is the actual blockIdx.x -> %smid mapping for a persistent grid?
// The static-binding attempt assumed consecutive blockIdx land on distinct SMs, so that
// striding by blocks-per-SM would pick one CTA per SM. That assumption was never checked,
// and the resulting placement made 16 decode tiles run ~100x slower than exclusive.
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
#include <set>
__global__ void k(int* smid, long long hold) {
  if (threadIdx.x == 0) {
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    smid[blockIdx.x] = (int)s;
    long long t0 = clock64();
    while (clock64() - t0 < hold) __nanosleep(500);   // stay resident so all CTAs coexist
  }
}
int main(){
  cudaDeviceProp p; cudaGetDeviceProperties(&p,0);
  int occ=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,(void*)k,128,0);
  int use_sm = p.multiProcessorCount/4;
  int grid = occ*use_sm;
  printf("# SMs=%d occ=%d blk/SM, grid=%d (using %d SMs)\n", p.multiProcessorCount, occ, grid, use_sm);
  int* d; cudaMalloc(&d, grid*4);
  k<<<grid,128>>>(d, 2000000000LL);
  cudaDeviceSynchronize();
  std::vector<int> h(grid); cudaMemcpy(h.data(),d,grid*4,cudaMemcpyDeviceToHost);
  printf("blockIdx -> smid, first 48:\n");
  for (int i=0;i<48 && i<grid;++i) printf("%s%3d->%-3d", (i%12==0?"\n  ":" "), i, h[i]);
  printf("\n\n");
  // Does striding by occ pick distinct SMs?  That is what the binding relied on.
  std::set<int> strided, all;
  for (int i=0;i<grid;i+=occ) strided.insert(h[i]);
  for (int i=0;i<grid;++i) all.insert(h[i]);
  int nstride = (grid+occ-1)/occ;
  printf("stride-by-%d picks %d CTAs landing on %zu DISTINCT SMs -> %s\n",
         occ, nstride, strided.size(),
         (int)strided.size()==nstride ? "assumption HOLDS" : "assumption BROKEN");
  printf("consecutive blockIdx 0..%d land on %zu distinct SMs\n", occ-1, ({
      std::set<int> c; for(int i=0;i<occ && i<grid;++i) c.insert(h[i]); c.size(); }));
  printf("whole grid covers %zu SMs\n", all.size());
  // Which layout DOES give one CTA per SM?
  std::set<int> firstN; for (int i=0;i<use_sm && i<grid;++i) firstN.insert(h[i]);
  printf("first %d blockIdx land on %zu distinct SMs -> %s\n", use_sm, firstN.size(),
         (int)firstN.size()==use_sm ? "CONSECUTIVE is the right stride" : "neither");
  return 0;
}
