#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <random>
#include <algorithm>

// Compare the repacked projection against dequantized Q3_K with FP64 accumulation.
// Optional path must be the verified LoyalAI/loyal-6gb GGUF at revision 0508997ee5.
int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto backend=ggml_backend_init_by_name("MTL0",nullptr);
    assert(backend);
    auto dev=ggml_backend_get_device(backend);
    std::mt19937 rg(93);
    std::normal_distribution<float> rnd(0,1);
    int count=0;
    int batch_count=0;
    const bool bits = std::getenv("CHECK_Q3_VECTORS") != nullptr;
    for (int k : {256,512,768,1280,5120,6144}) {
        int m=4110;
        const bool model=argc==2 && k==5120;
        const auto size=ggml_row_size(GGML_TYPE_Q3_K,k)*m;
        const auto pages=(size+getpagesize()-1)/getpagesize()*getpagesize();
        void * p=mmap(nullptr,pages,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
        assert(p!=MAP_FAILED);
        std::vector<float> weights(m*k);
        if(model) {
            FILE * f=fopen(argv[1],"rb"); assert(f);
            assert(fseeko(f,11121184,SEEK_SET)==0);
            assert(fread(p,1,size,f)==size);
            fclose(f);
        } else {
            for(auto& w:weights) w=rnd(rg);
            quantize_row_q3_K_ref(weights.data(),(block_q3_K*)p,m*k);
            // Exercise the full set of low and high bit masks, also negative group scales.
            for(int j=0;j<256;++j){
                auto& b=((block_q3_K*)p)[j];
                for(size_t i=0;i<sizeof(b.qs);i++) b.qs[i]=j+31*i;
                for(size_t i=0;i<sizeof(b.hmask);i++) b.hmask[i]=j+43*i;
                for(size_t i=0;i<sizeof(b.scales);i++) b.scales[i]=j+59*i;
                b.d=ggml_fp32_to_fp16(.0078125f);
            }
        }
        dequantize_row_q3_K((block_q3_K*)p,weights.data(),m*k);
        auto wb=ggml_backend_dev_buffer_from_host_ptr(dev,p,size,size);
        assert(wb);
        ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto ctx=ggml_init({4*1024*1024,nullptr,true});
        auto a=ggml_new_tensor_2d(ctx,GGML_TYPE_Q3_K,k,m);
        assert(ggml_backend_tensor_alloc(wb,a,p)==GGML_STATUS_SUCCESS);
        auto x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,k);
        auto c=ggml_mul_mat(ctx,a,x);
        auto g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,c);
        // At 4110 rows the last SIMD group of each paired dispatch is
        // inactive. Include odd widths and widths beyond verification.
        std::vector<ggml_tensor *> batches;
        std::vector<ggml_cgraph *> graphs;
        if (bits) {
            for (int n : {2, 3, 7, 8, 9, 17, 65}) {
                auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                auto * batch = ggml_mul_mat(ctx, a, input);
                auto * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, batch);
                batches.push_back(batch);
                graphs.push_back(graph);
            }
        }
        auto out=ggml_backend_alloc_ctx_tensors(ctx,backend);
        assert(out);
        std::vector<float> in(k), result(m);
        std::vector<float> samples, reference;
        double err=0,den=0,worst=0;
        for(int trial=0;trial<7;++trial) {
            for(int j=0;j<k;j++) {
                float v=rnd(rg);
                if(trial==0) v=0;
                if(trial==1) v=(j%2==0?1.f:-1.f);
                if(trial==2) v=j%256==15 ? .33f : 0;
                if(trial==3) v=(j%11-5)*.03125f;
                in[j]=v;
            }
            ggml_backend_tensor_set(x,in.data(),0,k*4);
            assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(c,result.data(),0,m*4);
            if (bits) {
                samples.insert(samples.end(), in.begin(), in.end());
                reference.insert(reference.end(), result.begin(), result.end());
            }
            for(int r=0;r<m;r++){
                double ref=0;
                for(int i=0;i<k;i++) ref+=double(weights[r*k+i])*in[i];
                const double delta=double(result[r])-ref;
                if(!std::isfinite(delta)) return 1;
                worst=std::max(worst,std::abs(delta));
                err+=delta*delta;
                den+=ref*ref;
                if (trial==0) assert(result[r]==0);
                ++count;
            }
        }
        printf("K=%d M=%d weights=%s NMSE=%.4g max_error=%.4g\n",k,m,model?"loyal":"synthetic",err/den,worst);
        if(!(err/den < 1.e-10)) return 2;
        for (size_t i = 0; i < batches.size(); ++i) {
            const int n = (int) batches[i]->ne[1];
            auto * input = batches[i]->src[1];
            std::vector<float> values(k*n), logits(m*n);
            for (int pos = 0; pos < n; ++pos) {
                std::copy_n(samples.data() + (pos%7)*k, k, values.data() + pos*k);
            }
            ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
            assert(ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(batches[i], logits.data(), 0, ggml_nbytes(batches[i]));
            for (int pos = 0; pos < n; ++pos) {
                for (int r = 0; r < m; ++r) {
                    if (logits[pos*m + r] != reference[(pos%7)*m + r]) {
                        std::fprintf(stderr, "Q3_K mismatch at K=%d N=%d position=%d row=%d\n", k, n, pos, r);
                        return 3;
                    }
                    ++batch_count;
                }
            }
        }
        ggml_backend_buffer_free(out);
        ggml_free(ctx);
        ggml_backend_buffer_free(wb);
        munmap(p,pages);
    }
    ggml_backend_free(backend);
    if (bits) {
        std::printf("PASS: %d paired vocabulary logits match single positions\n", batch_count);
    }
    printf("PASS: %d scalar outputs\n",count);
}
