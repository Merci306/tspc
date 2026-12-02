// isolation A: compile-time __cluster_dims__, NO cooperative_groups header, pure PTX
#include <cstdio>
#include <cstdint>
__global__ void __cluster_dims__(2,1,1) k(int* out) {
  __shared__ int slot;
  unsigned rank, nrank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(nrank));
  if (threadIdx.x == 0) slot = 0xA000 + rank;
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
  if (rank == 0 && threadIdx.x == 0) {
    unsigned smem_addr = (unsigned)__cvta_generic_to_shared(&slot);
    unsigned peer;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(smem_addr), "r"(1u));
    int v;
    asm volatile("ld.shared::cluster.b32 %0, [%1];" : "=r"(v) : "r"(peer));
    out[0] = v; out[1] = slot; out[2] = (int)nrank;
  }
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
}
int main(){
  int* d; cudaMalloc(&d, 16); cudaMemset(d, 0, 16);
  k<<<2,128>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  int h[4]; cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost);
  printf("ISO_A exec=%s peer=0x%X own=0x%X nrank=%d -> %s\n", cudaGetErrorString(e), h[0], h[1], h[2],
         (h[0]==0xA001 && h[1]==0xA000) ? "DSMEM_PASS" : "DSMEM_FAIL");
  return 0;
}
