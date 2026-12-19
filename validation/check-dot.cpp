#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <random>
#include <cstring>
#include <algorithm>

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0",nullptr);
    assert(backend);
    auto device = ggml_backend_get_device(backend);
    std::mt19937 gen(7521);
    std::normal_distribution<float> randn(0,1);
    std::uniform_real_distribution<float> rnd(-1.0f,1.0f);
    int count = 0;
    const int max_n = std::getenv("MAX_N") ? atoi(std::getenv("MAX_N")) : 1;
    const bool batch=getenv("TQ1_BATCH_TEST")!=nullptr;
    std::vector<int> widths;
    if (batch) {
        for (int n:{9,15,16,17,19,23,24,25,31,32,33,47,48,49,53,64,65,73,80,95,96,97,104,112,113,127,128,129,191,193,224,255,256}) {
            if(n<=max_n) widths.push_back(n);
        }
        assert(!widths.empty());
    } else {
        for(int n=1;n<=max_n;++n) widths.push_back(n);
    }
    for (int k : {256,512,768,1280,5120,6144,17408}) {
        int m=k==256 ? 256 : (batch?32:128);
        if (getenv("TQ1_TAIL_TEST")) {
            m = k==256 ? 4 : (k==512 ? 12 : 132);
        }
        const size_t bytes=ggml_row_size(GGML_TYPE_TQ1_0,k)*m;
        const size_t rounded=(bytes+getpagesize()-1)/getpagesize()*getpagesize();
        void * ptr=mmap(nullptr,rounded,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        assert(ptr!=MAP_FAILED);
        std::vector<float> w(m*k);
        for (float &v:w) v = rnd(gen);
        quantize_row_tq1_0_ref(w.data(),(block_tq1_0*)ptr,k*m);
        if (k==256) {
            for (int r=0;r<m;r++) {
                auto &b=((block_tq1_0*)ptr)[r];
                for (unsigned j=0;j<48;++j) b.qs[j]=(uint8_t)(r+29*j);
                for (unsigned j=0;j<4;++j) b.qh[j]=(uint8_t)(r+53*j);
                b.d=ggml_fp32_to_fp16(0.0625f);
            }
        }
        dequantize_row_tq1_0((block_tq1_0*)ptr,w.data(),m*k);
        auto wb=ggml_backend_dev_buffer_from_host_ptr(device,ptr,bytes,bytes);
        assert(wb); ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int n:widths) {
            auto ctx=ggml_init({4*1024*1024,nullptr,true});
            auto a=ggml_new_tensor_2d(ctx,GGML_TYPE_TQ1_0,k,m);
            assert(ggml_backend_tensor_alloc(wb,a,ptr)==GGML_STATUS_SUCCESS);
            auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
            const bool fused=getenv("FUSED") != nullptr;
            auto signs=fused ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,k) : nullptr;
            auto b=fused ? ggml_mul(ctx,x,signs) : x;
            const bool add=getenv("RESIDUAL") != nullptr;
            auto skip=add ? ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,n) : nullptr;
            auto c=ggml_mul_mat(ctx,a,b);
            if (getenv("FORCE_FLOAT")) assert(ggml_prec_set_src(c,GGML_PREC_F32,1));
            auto second=fused ? ggml_mul_mat(ctx,a,b) : nullptr;
            if (fused && getenv("FORCE_FLOAT")) assert(ggml_prec_set_src(second,GGML_PREC_F32,1));
            assert(ggml_backend_supports_op(backend,c));
            if (add) {
                c=ggml_add(ctx,c,skip);
                if (fused) second=ggml_add(ctx,skip,second);
            }
            auto g=ggml_new_graph(ctx);
            ggml_build_forward_expand(g,c);
            if (fused) ggml_build_forward_expand(g,second);
            auto out=ggml_backend_alloc_ctx_tensors(ctx,backend);
            assert(out);
            std::vector<float> in(k*n), result(m*n), res(m*n);
            std::vector<block_q8_K> q8(k/256);
            std::vector<float> deq(k);
            double err=0,den=0,ferr=0,fden=0,worst=0;
            for(int trial=0;trial<10;trial++){
                if(batch && trial!=0 && trial!=1 && trial!=5 && trial!=9)continue;
                for(int j=0;j<k*n;++j){
                    float x=randn(gen);
                    if(trial==0) x=0;
                    if(trial==1) x=(j%2==0?1.f:-1.f);
                    if(trial==2) x=j%256==2 ? 0.33f : 0;
                    if(trial==3) x=(j%11-5)*0.03125f;
                    if(trial==4) x=j%256==176?-127.0f:float(j%253-126)+0.5f;
                    in[j]=x;
                }
                ggml_backend_tensor_set(x,in.data(),0,in.size()*4);
                if (fused) {
                    std::vector<float> factors(k);
                    for(int j=0;j<k;j++) factors[j]=((j+trial)%3)==0 ? -1.0f : 1.0f;
                    for(int j=0;j<n*k;j++) in[j]*=factors[j%k];
                    ggml_backend_tensor_set(signs,factors.data(),0,k*4);
                }
                if (add) {
                    for(int j=0;j<m*n;++j) res[j]=rnd(gen);
                    ggml_backend_tensor_set(skip,res.data(),0,res.size()*4);
                }
                assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(c,result.data(),0,result.size()*4);
                if (fused) {
                    std::vector<float> extra(m*n);
                    ggml_backend_tensor_get(second,extra.data(),0,extra.size()*4);
                    assert(extra==result);
                }
                for (int col=0;col<n;col++){
                    quantize_row_q8_K_ref(in.data()+col*k,q8.data(),k);
                    dequantize_row_q8_K(q8.data(),deq.data(),k);
                    for(int r=0;r<m;r++){
                        float value=0;
                        ggml_vec_dot_tq1_0_q8_K(k,&value,0,(char*)ptr+r*ggml_row_size(GGML_TYPE_TQ1_0,k),0,q8.data(),0,1);
                        double ref=0,full=0;
                        for(int i=0;i<k;i++) {
                            ref+=double(w[r*k+i])*deq[i];
                            full+=double(w[r*k+i])*in[col*k+i];
                        }
                        const double delta=double(result[col*m+r])-res[col*m+r]-ref;
                        double df=double(result[col*m+r])-res[col*m+r]-full;
                        if(!std::isfinite(delta) || std::abs(value-ref)>0.01*(1+std::abs(ref))) {
                            fprintf(stderr,"invalid result at k=%d r=%d col=%d trial=%d GPU %g ARM %g exact %g\n",k,r,col,trial,result[col*m+r],value,ref);
                            return 1;
                        }
                        worst=std::max(worst,std::abs(delta));
                        err+=delta*delta;den+=ref*ref;
                        ferr+=df*df;fden+=full*full;
                        if (trial==0) assert(result[col*m+r]==res[col*m+r]);
                        ++count;
                    }
                }
            }
            printf("K=%d M=%d N=%d NMSE(Q8_K)=%.3g NMSE(F32)=%.3g max_diff_Q8=%.4g\n",k,m,n,err/den,ferr/fden,worst);
            fflush(stdout);
            if (!(err/den<1.e-8) && !batch && !getenv("CHECK_FLOAT")) return 2;
            if ((getenv("CHECK_FLOAT") || batch) && !(ferr/fden < (getenv("FORCE_FLOAT") ? 1.e-10 : 1.e-6))) return 3;
            ggml_backend_buffer_free(out);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(wb);
        munmap(ptr,rounded);
    }
    ggml_backend_free(backend);
    printf("PASS: %d scalar outputs\n",count);
}
