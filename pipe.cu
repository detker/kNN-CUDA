#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <R.h>
#include <Rinternals.h>

#define ERR(source) (perror(source), fprintf(stderr, "%s:%d\n", __FILE__, __LINE__), exit(EXIT_FAILURE))

#define CHECK_CUDA(call) do {                                         \
    cudaError_t e = (call);                                           \
    if (e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1);                                                      \
    } } while(0)

#define CHECK_CUBLAS(call) do {                                       \
    cublasStatus_t s = (call);                                        \
    if (s != CUBLAS_STATUS_SUCCESS) {                                 \
        fprintf(stderr, "cuBLAS error %s:%d code %d\n", __FILE__, __LINE__, s); \
        exit(1);                                                      \
    } } while(0)

__device__ __constant__ float DEVICE_INF = 1e30f;

__global__ void norms_kernel(const float *P, float *norms, int n, int d)
{
  int tid = threadIdx.x;
  int i = blockIdx.x;
  extern __shared__ float shm[];

  const float *row = P + i*d;
  float sum = 0.0f;
  for(int col=tid; col<d; col+=blockDim.x)
  {
    float v = row[col];
    sum += v*v;
  }
  shm[tid] = sum;
  __syncthreads();

  for(int stride=blockDim.x/2; stride>0; stride >>= 1)
  {
    if(tid < stride)
    {
      shm[tid] += shm[tid+stride];
    }
    __syncthreads();
  }

  if(tid == 0) norms[i] = shm[0]; 
}

void compute_dot_products(float *d_A, float *d_B, float *d_G, int m, int n, int d, cublasHandle_t handle)
{
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // X = A * B^T => X^T = B * A^T 
  CHECK_CUBLAS(cublasSgemm_v2(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,d,&alpha,d_B,d,d_A,d,&beta,d_G,n));
}

__global__ void dist_topk_kernel(const float* __restrict__ G,
                                 const float* __restrict__ na,
                                 const float* __restrict__ nb,
                                 int m, int n, int k,
                                 int batch_j_offset,
                                 float* __restrict__ global_topk_vals,
                                 int* __restrict__ global_topk_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;

    const int K_MAX = 256;
    if (k > K_MAX) return;

    float local_vals[K_MAX];
    int local_idx[K_MAX];

    for (int t = 0; t < k; ++t) {
        local_vals[t] = DEVICE_INF;
        local_idx[t] = -1;
    }

    int base = i * n;
    float nai = na[i];
    for (int j = 0; j < n; ++j) {
        if(batch_j_offset + j == i) continue;
        float dot = G[base + j];
        float dist = nai + nb[j] - 2.0f * dot;
        if (dist < 0.0f && dist > -1e-6f) dist = 0.0f;
        int imax = 0;
        float vmax = local_vals[0];
        for (int t = 1; t < k; ++t) {
            if (local_vals[t] > vmax) {
                vmax = local_vals[t];
                imax = t;
            }
        }
        if (dist < vmax) {
            local_vals[imax] = dist;
            local_idx[imax] = batch_j_offset + j;
        }
    }

    float g_vals[K_MAX];
    int g_idx[K_MAX];
    float merged_vals[2*K_MAX];
    int merged_idx[2*K_MAX];

    int baseG = i * k;
    for (int t = 0; t < k; ++t) {
        g_vals[t] = global_topk_vals[baseG + t];
        g_idx[t]  = global_topk_idx[baseG + t];
    }
    int cnt = 0;
    for (int t = 0; t < k; ++t) {
        merged_vals[cnt] = g_vals[t];
        merged_idx[cnt] = g_idx[t];
        cnt++;
    }
    for (int t = 0; t < k; ++t) {
        merged_vals[cnt] = local_vals[t];
        merged_idx[cnt] = local_idx[t];
        cnt++;
    }

    for (int out = 0; out < k; ++out) {
        int argmin = out;
        for (int t = out+1; t < cnt; ++t) {
            if (merged_vals[t] < merged_vals[argmin] || (merged_vals[t]==merged_vals[argmin] && merged_idx[t]<merged_idx[argmin])) argmin = t;
        }
        float tv = merged_vals[out]; merged_vals[out] = merged_vals[argmin]; merged_vals[argmin] = tv;
        int ti = merged_idx[out]; merged_idx[out] = merged_idx[argmin]; merged_idx[argmin] = ti;
        global_topk_vals[baseG + out] = merged_vals[out];
        global_topk_idx[baseG + out]  = merged_idx[out];
    }
}

float *convert_to_float(double *x_ptr, R_xlen_t len)
{
  float *x_f = (float *)R_alloc(len, sizeof(float));
  for(R_xlen_t i=0; i < len; ++i)
  {
    x_f[i] = (float)x_ptr[i];
  }
  return x_f;
}

void init_global_topk(float *h_global_topk_vals, int *h_global_topk_idx, int m, int k)
{
  const float h_inf = 1e30f;
  const int h_temp = -1;
  for(int i=0; i<m*k; ++i)
  {
    h_global_topk_vals[i] = h_inf;
    h_global_topk_idx[i] = h_temp;
  }
}

void host(float *h_P, int N, int D, int K, int BATCH_M, int BATCH_N, float *h_global_topk_vals, int *h_global_topk_idx)
{
  float *d_A, *d_B[2], *d_na, *d_global_topk_vals; 
  float *d_nb[2], *d_G[2];
  int *d_global_topk_idx;

  CHECK_CUDA(cudaMalloc(&d_A, sizeof(float)*BATCH_M*D));
  CHECK_CUDA(cudaMemcpy(d_A, h_P, sizeof(float)*BATCH_M*D, cudaMemcpyHostToDevice));

  for(int i=0; i<2; ++i) CHECK_CUDA(cudaMalloc(&d_B[i], sizeof(float)*BATCH_N*D));
  for(int i=0; i<2; ++i) CHECK_CUDA(cudaMalloc(&d_G[i], sizeof(float)*BATCH_M*BATCH_N));
  CHECK_CUDA(cudaMalloc(&d_na, sizeof(float)*BATCH_M));
  for(int i=0; i<2; ++i) CHECK_CUDA(cudaMalloc(&d_nb[i], sizeof(float)*BATCH_N));
  CHECK_CUDA(cudaMalloc(&d_global_topk_vals, sizeof(float)*BATCH_M*K));
  CHECK_CUDA(cudaMalloc(&d_global_topk_idx, sizeof(int)*BATCH_M*K));
  CHECK_CUDA(cudaMemcpy(d_global_topk_vals, h_global_topk_vals, sizeof(float)*BATCH_M*K, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_global_topk_idx, h_global_topk_idx, sizeof(int)*BATCH_M*K, cudaMemcpyHostToDevice));

  cublasHandle_t cublas_handle;
  CHECK_CUBLAS(cublasCreate_v2(&cublas_handle));
  cudaStream_t stream_copy[2], stream_compute[2];
  for(int i=0; i<2; ++i)
  {
    CHECK_CUDA(cudaStreamCreate(&stream_copy[i]));
    CHECK_CUDA(cudaStreamCreate(&stream_compute[i]));
  }

  int threads = 512;
  int shm_dim = sizeof(float)*threads;
  norms_kernel<<<BATCH_M, threads, shm_dim>>>(d_A, d_na, BATCH_M, D);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  // TODO: CZY ROBIC DEVICE SYNCHRONIZE?

  cudaEvent_t copy_events[2];
  for(int i=0; i<2; ++i)
  {
    cudaEventCreate(&copy_events[i]);
  }

  int num_batches = (N+BATCH_N-1)/BATCH_N;
  for(int batch_idx = 0; batch_idx<num_batches; ++batch_idx)
  {
    int buf = batch_idx % 2;
    int j_start = batch_idx * BATCH_N;
    int this_n = std::min(BATCH_N, N-j_start);

    CHECK_CUDA(cudaMemcpyAsync(d_B[buf], h_P+j_start*D, this_n*D*sizeof(float), cudaMemcpyHostToDevice, stream_copy[buf]));
    
    CHECK_CUDA(cudaEventRecord(copy_events[buf], stream_copy[buf]));
    CHECK_CUDA(cudaStreamWaitEvent(stream_compute[buf], copy_events[buf]));

    norms_kernel<<<this_n, threads, shm_dim, stream_compute[buf]>>>(d_B[buf], d_nb[buf], this_n, D);
    CHECK_CUBLAS(cublasSetStream_v2(cublas_handle, stream_compute[buf]));
    compute_dot_products(d_A, d_B[buf], d_G[buf], BATCH_M, this_n, D, cublas_handle);

    int threads2 = 128;
    int blocks2 = (BATCH_M+threads2-1)/threads2;
    size_t shared_size = 0;
    if(batch_idx > 0)
    {
      CHECK_CUDA(cudaStreamSynchronize(stream_compute[1-buf]));
    }
    dist_topk_kernel<<<blocks2, threads2, shared_size, stream_compute[buf]>>>(d_G[buf], d_na, d_nb[buf], BATCH_M, this_n, K, j_start, d_global_topk_vals, d_global_topk_idx);
    CHECK_CUDA(cudaGetLastError());
  }

  for(int i=0; i<2; ++i)
  {
    CHECK_CUDA(cudaStreamSynchronize(stream_copy[i]));
    CHECK_CUDA(cudaStreamSynchronize(stream_compute[i]));
  }

  CHECK_CUDA(cudaMemcpy(h_global_topk_vals, d_global_topk_vals, sizeof(float)*BATCH_M*K, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_global_topk_idx, d_global_topk_idx, sizeof(int)*BATCH_M*K, cudaMemcpyDeviceToHost));

  for(int i=0; i<2; ++i)
  {
    cudaFree(d_B[i]);
    cudaStreamDestroy(stream_copy[i]);
    cudaStreamDestroy(stream_compute[i]);
    cudaEventDestroy(copy_events[i]);
    cudaFree(d_nb[i]);
    cudaFree(d_G[i]);
  }
  cublasDestroy_v2(cublas_handle);
  cudaFree(d_A);
  cudaFree(d_na);
  cudaFree(d_global_topk_vals);
  cudaFree(d_global_topk_idx);
}


extern "C"
SEXP launch(SEXP r_P, SEXP r_N, SEXP r_D, SEXP r_K, SEXP r_BATCH_M, SEXP r_BATCH_N, SEXP r_RESULT)
{
  double *double_h_P = REAL(r_P);
  R_xlen_t len_P = XLENGTH(r_P);
  float *h_P = convert_to_float(double_h_P, len_P);

  int N = INTEGER(r_N)[0];
  int D = INTEGER(r_D)[0];
  int K = INTEGER(r_K)[0];
  int BATCH_M = INTEGER(r_BATCH_M)[0]; // query batch size
  int BATCH_N = INTEGER(r_BATCH_N)[0]; // candidate batch size 

  double *double_h_result = REAL(r_RESULT);
  R_xlen_t len_result = XLENGTH(r_RESULT);
  float *h_result = convert_to_float(double_h_result, len_result);

  float *h_global_topk_vals = (float *)malloc(sizeof(float)*BATCH_M*K);
  int *h_global_topk_idx = (int *)malloc(sizeof(int)*BATCH_M*K);
  if(!h_global_topk_vals || !h_global_topk_idx) ERR("malloc");

  init_global_topk(h_global_topk_vals, h_global_topk_idx, BATCH_M, K);

  host(h_P,N,D,K,BATCH_M,BATCH_N,h_global_topk_vals,h_global_topk_idx);

  for(int i=0; i<BATCH_M*K; ++i) double_h_result[i] = (float)h_global_topk_idx[i];

  if(h_global_topk_vals) free(h_global_topk_vals);
  if(h_global_topk_idx) free(h_global_topk_idx);

  return r_RESULT;
}
