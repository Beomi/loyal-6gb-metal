#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <random>
#include <algorithm>
#include <cstring>
using V=std::vector<float>;
int main() {
    ggml_backend_load_all();
    auto be=ggml_backend_init_by_name("MTL0",nullptr);
    assert(be);
    auto dev=ggml_backend_get_device(be);
    const int k=5120,m=1024;
    std::mt19937 rng(9364);
    std::normal_distribution<float> rnd(0,1);
    auto bytes=ggml_row_size(GGML_TYPE_TQ1_0,k)*m;
    void * ptr=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
    assert(ptr!=MAP_FAILED);
    V w(m*k);
    for(float &v:w)v=rnd(rng);
    quantize_row_tq1_0_ref(w.data(),(block_tq1_0*)ptr,k*m);
    auto wb=ggml_backend_dev_buffer_from_host_ptr(dev,ptr,bytes,bytes);
    assert(wb);
    ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for(int n: {1,2,8}) {
        auto ctx=ggml_init({4*1024*1024,nullptr,true});
        auto a=ggml_new_tensor_2d(ctx,GGML_TYPE_TQ1_0,k,m);
        assert(ggml_backend_tensor_alloc(wb,a,ptr)==GGML_STATUS_SUCCESS);
        auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
        auto gain=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,k);
        auto sign=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,k);
        auto rot=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,1024,1024);
        // The reference materializes a copy before FWHT. The candidate is eligible for fusion.
        ggml_cgraph* graphs[2];
        ggml_tensor* layers[2][4];
        for(int mode=0;mode<2;mode++){
        auto nn=ggml_mul(ctx,ggml_rms_norm(ctx,x,1.e-6f),gain);
        auto raw=ggml_mul_mat(ctx,rot,ggml_reshape_2d(ctx,mode?nn:ggml_dup(ctx,nn),1024,5*n));
        ggml_mul_mat_set_hint(raw,GGML_HINT_SRC0_IS_HADAMARD);
        auto mul=ggml_mul(ctx,ggml_reshape_2d(ctx,raw,k,n),sign);
        auto output=ggml_mul_mat(ctx,a,mul);
        auto g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,output);
        graphs[mode]=g;
        layers[mode][0]=nn; layers[mode][1]=raw; layers[mode][2]=mul; layers[mode][3]=output;
        }
        auto ob=ggml_backend_alloc_ctx_tensors(ctx,be);assert(ob);
        V h(1024*1024);
        for(int r=0;r<1024;r++)for(int j=0;j<1024;j++)h[r*1024+j]=__builtin_parity(r&j)?-.03125f:.03125f;
        ggml_backend_tensor_set(rot,h.data(),0,h.size()*sizeof(float));
        V inputs(k*n),gg(k),ss(k);
        int diff[4]={};
        double err[4]={},den[4]={},mx[4]={};
        for(int t=0;t<48;t++){
            for(float &v:inputs)v=rnd(rng);
            for(int j=0;j<k;j++){gg[j]=rnd(rng);ss[j]=rng()%2?1.f:-1.f;}
            ggml_backend_tensor_set(x,inputs.data(),0,k*n*4);
            ggml_backend_tensor_set(gain,gg.data(),0,k*4);
            ggml_backend_tensor_set(sign,ss.data(),0,k*4);
            V pair[2][4];
            for(int mode:{0,1}){

                assert(ggml_backend_graph_compute(be,graphs[mode])==GGML_STATUS_SUCCESS);
                for(int i=0;i<4;i++){
                    pair[mode][i].resize(ggml_nelements(layers[mode][i]));
                    ggml_backend_tensor_get(layers[mode][i],pair[mode][i].data(),0,ggml_nbytes(layers[mode][i]));
                }
            }
            for(int i=0;i<4;i++)for(size_t q=0;q<pair[0][i].size();q++){
                double a=pair[0][i][q],b=pair[1][i][q],d=a-b;
                assert(std::isfinite(d));
                diff[i]+=d!=0;
                err[i]+=d*d;den[i]+=a*a;
                mx[i]=std::max(mx[i],std::abs(d));
            }
        }
        printf("n=%d ",n);
        for(int i=0;i<4;i++)printf("%d:diff=%d err=%.3g max=%.3g ",i,diff[i],err[i]/den[i],mx[i]);
        puts("");fflush(stdout);
        for(int i=0;i<4;i++) if(diff[i]!=0)return 2;
        ggml_backend_buffer_free(ob);ggml_free(ctx);
    }
    ggml_backend_buffer_free(wb);
    ggml_backend_free(be);
    munmap(ptr,bytes);
    puts("PASS: RMS, FWHT, signs and matrix projection matched the unfused pipeline.");
}
