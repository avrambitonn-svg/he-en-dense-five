// C++17 CPU matrix step for the independent dense trial. Scalar state stays FP32.
// A per-tensor, per-step counter key makes rounding independent of chunk order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

using u32 = uint32_t;
using u16 = uint16_t;

static inline float widen(u16 h) {
    u32 u = u32(h) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

// Invertible mixing on 32-bit counters, with independent starting points
// for different epochs/steps/tensors. This is for stochastic rounding.
static inline u32 noise(u32 u) {
    u = (u ^ (u >> 16)) * 0x7feb352dU;
    u = (u ^ (u >> 15)) * 0x846ca68bU;
    return (u ^ (u >> 16)) & 65535U;
}

static inline u16 narrow(float f, u32 key) {
    u32 u;
    std::memcpy(&u, &f, 4);
    return u16((u + noise(key)) >> 16);
}

extern "C" int update_matrix(
    u16 * __restrict w, const u16 * __restrict g, float * __restrict row,
    float * __restrict col, int rows, int cols, float old_share, float new_share,
    float lr, u32 seed, int workers, double* output) {
    if (!w || !g || !row || !col || !output || w == g || rows < 1 || cols < 1
        || int64_t(rows) * cols > 0x7fffffffLL || workers < 1 || workers > 128 ||
        cols > 1048576 || !(old_share >= 0 && old_share <= 1) ||
        !(new_share > 0 && new_share <= 1) || !(lr > 0 && lr < 1)) return 1;
    try {
        // Fixed stripe assignment and deterministic serial merge of per-stripe
        // sums. Each stripe writes separate rows, even with dynamic OpenMP teams.
        workers = std::min(workers, rows);
        std::vector<float> by_column(size_t(cols) * workers);
        std::vector<float> rs(rows), cs(cols);
        std::vector<double> moments(workers), energy(workers);
        std::vector<int64_t> touched(workers);
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (int k=0; k<workers; ++k) {
            float * __restrict acc = by_column.data() + k*cols;
            int start = int(int64_t(rows)*k/workers);
            int end = int(int64_t(rows)*(k+1)/workers);
            double sum = 0;
            for (int i=start;i<end;++i) {
                int p=i*cols;
                float sq=0.0f;
                #pragma omp simd reduction(+:sq)
                for (int j=0;j<cols;++j) {
                    float x=widen(g[p+j]), y=x*x;
                    sq+=y;
                    acc[j]+=y;
                }
                row[i] = old_share*row[i] + new_share*(sq/float(cols) + 1.e-30f);
                sum += row[i];
            }
            moments[k] = sum;
        }
        double all=0;
        for (int k=0;k<workers;++k) all+=moments[k];
        float scale = float(all/rows);
        if (!(scale>0) || !std::isfinite(scale)) return 2;
        #pragma omp simd
        for (int i=0;i<rows;++i) rs[i]=1.0f/std::sqrt(row[i]/scale);
        float *base=by_column.data();
        for (int k=1;k<workers;++k) {
            #pragma omp simd
            for(int j=0;j<cols;++j) base[j]+=base[k*cols+j];
        }
        #pragma omp simd
        for(int j=0;j<cols;++j) {
            col[j] = old_share*col[j] + new_share*(base[j]/float(rows)+1.e-30f);
            cs[j]=1.0f/std::sqrt(col[j]);
        }
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (int k=0;k<workers;++k){
            int start = int(int64_t(rows)*k/workers), end=int(int64_t(rows)*(k+1)/workers);
            double total=0;
            for(int i=start;i<end;++i) {
                int p=i*cols;
                float a=rs[i], sq=0;
                #pragma omp simd reduction(+:sq)
                for(int j=0;j<cols;++j) {
                    float grad=(widen(g[p+j])*a)*cs[j];
                    sq+=grad*grad;
                }
                total+=sq;
            }
            energy[k]=total;
        }
        double sqsum=0;
        for (double x: energy) sqsum+=x;
        double rms = std::sqrt(sqsum / (int64_t(rows)*cols));
        if (!std::isfinite(rms)) return 3;
        float eta = float(lr/std::max(1.0,rms));
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(int k=0;k<workers;++k) {
            int start = int(int64_t(rows)*k/workers), end=int(int64_t(rows)*(k+1)/workers);
            int64_t changed=0;
            for(int i=start;i<end;++i) {
                int p=i*cols;
                float a=rs[i];
                int c=0;
                #pragma omp simd reduction(+:c)
                for (int j=0;j<cols;++j) {
                    float grad=(widen(g[p+j])*a)*cs[j];
                    u16 previous=w[p+j];
                    u16 now=narrow(widen(previous) - eta*grad, seed+u32(p+j));
                    w[p+j]=now;
                    c+=int(now!=previous);
                }
                changed+=c;
            }
            touched[k]=changed;
        }
        output[0]=rms;
        output[1]=0;
        for (auto c: touched) output[1]+=c;
        return 0;
    } catch (...) {return 4;}
}
