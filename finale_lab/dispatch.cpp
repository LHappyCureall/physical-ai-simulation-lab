// One shared counter per Python call. Workers run the unmodified verify_peak routine.
#ifdef _WIN32
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC
#endif
using Kernel = void (*)(int,int,int,const double*,const double*,const double*,const int*,
                        const double*,const double*,double*,double*,const double*,double*);

extern "C" PUBLIC void drain(Kernel step,int* next,int n,int lanes,int depth,int adaptive,
        const double* initial,int stride,const double* props,const double* cells,const int* sizes,
        const double* path,const double* weights,double* out,double* stats,const double* reset,
        double* peak) {
    for (;;) {
        const int k=__atomic_fetch_add(next,1,__ATOMIC_RELAXED);
        if (k>=n*lanes) return;
        const int i=k/lanes, lane=k%lanes;
        step(1,depth,adaptive,initial+i*stride,props+lane*6,cells,sizes,
             path+i*183*depth,weights,out+k*depth*36,stats+k*8,reset,peak+k*depth);
    }
}
