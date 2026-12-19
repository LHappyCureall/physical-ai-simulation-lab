// Double precision forward-only specialization of implicit_lab.engine for
// three compound bodies and a kinematic paddle. One lane per queue/material.
#include <algorithm>
#include <cmath>

namespace {
using std::sqrt;
using std::abs;
constexpr int D=18, K=7;
constexpr double dt=1./60, floor_z=.10;
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double b) const {return {x*b,y*b,z*b};}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    double norm2() const {return dot(*this);}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
V read(const double* a){return {a[0],a[1],a[2]};}
void write(double* a,V b){a[0]=b.x;a[1]=b.y;a[2]=b.z;}
struct Frame {
    V x,y,z;
    V apply(V b) const {return x*b.x+y*b.y+z*b.z;}
    V local(V b) const {return {x.dot(b),y.dot(b),z.dot(b)};}
    Frame advance(V w) const {
        double a=sqrt(w.norm2()+1e-20), s=std::sin(a)/a, h=2*std::pow(std::sin(.5*a)/a,2);
        auto rot=[&](V v){V t=w.cross(v);return v+t*s+w.cross(t)*h;};
        return {rot(x),rot(y),rot(z)};
    }
    double support(V n) const {
        return .013*(abs(x.dot(n))+abs(y.dot(n)))+.016*abs(z.dot(n));
    }
    V feature(V n) const {
        auto sign=[](double u){return double((u>1e-6)-(u< -1e-6));};
        return apply({.013*sign(x.dot(n)),.013*sign(y.dot(n)),.016*sign(z.dot(n))});
    }
};
constexpr Frame world{{1,0,0},{0,1,0},{0,0,1}};
struct Body {
    V p,v,L,spin,rel[K],centers[K],cells[K];
    Frame R,A,inertia,inv,root;
    double mass,mu,scale;
    int size,degree;
    bool rest;
    void init(const double* s,const double* props,const double* c,int count){
        p=read(s);R={read(s+3),read(s+6),read(s+9)};
        mass=.225+.105*props[0];mu=.32+.24*props[1];
        scale=1/sqrt(mass);size=count;
        double xx=0,yy=0,xy=0;
        for(int i=0;i<size;i++){
            double x=c[2*i],y=c[2*i+1];
            cells[i]={x,y,0};
            xx+=x*x/size;yy+=y*y/size;xy+=x*y/size;
        }
        double side=(.026*.026+.032*.032)/12;
        double a=mass*(side+yy),b=mass*(side+xx),e=-mass*xy,d=mass*(.026*.026/6+xx+yy);
        double det=a*b-e*e;
        inertia={{a,e,0},{e,b,0},{0,0,d}};
        inv={{b/det,-e/det,0},{-e/det,a/det,0},{0,0,1/d}};
        double h=sqrt(inv.x.x),k=inv.x.y/h;
        root={{h,k,0},{0,sqrt(inv.y.y-k*k),0},{0,0,sqrt(1/d)}};
    }
    double bottom() const {
        double z=1;
        for(int j=0;j<size;j++)z=std::min(z,R.x.z*cells[j].x+R.y.z*cells[j].y);
        return z-R.support(world.z);
    }
    void free_step(){
        degree=0;
        for(int j=0;j<size;j++){
            rel[j]=R.apply(cells[j]);centers[j]=p+rel[j];
        }
        A={R.apply(root.x),R.apply(root.y),R.apply(root.z)};
        L=L*(1-.1*dt);spin=A.apply(A.local(L));
        rest=(p.z+bottom()-floor_z<.0004 &&
              std::max({abs(R.x.z),abs(R.y.z),abs(R.z.z)})>.9998 &&
              v.norm2()<.0004 && spin.norm2()<.36);
        v=v*(1-.05*dt)-world.z*(9.81*dt);
    }
    void integrate(const double* x,V moment){
        if(rest){v={};L={};}
        else{
            v=v+read(x)*scale;
            L=L+R.apply(inertia.apply(root.apply(read(x+3))))+moment;
            auto omega=[&](Frame Q){return Q.apply(inv.apply(Q.local(L)));};
            Frame half=R.advance(omega(R)*(.5*dt));
            R=R.advance(omega(half)*dt);
            p=p+v*dt;
        }
        double z=floor_z-bottom();
        if(p.z<z){p.z=z;v.z=std::max(0.,v.z);}
    }
};

// The flat buffer stores each Linear weight (row-major), then its bias.
template<int N,int M,bool last=false>
const double* layer(const double* w,const double* x,double* y){
    const double* bias=w+N*M;
    for(int i=0;i<M;i++){
        double z=bias[i];
        for(int j=0;j<N;j++)z+=x[j]*w[i*N+j];
        y[i]=last ? std::tanh(z) : z/(1+std::exp(-z));
    }
    return bias+M;
}
struct Patch {
    int a,b,start[12],count;
    V n,ra,rb,u,B[12],impulse;
    double gap,friction,weight,feat[22];
    void prepare(Body* bodies,const double* net){
        Body& l=bodies[a];Body& r=bodies[b<0?a:b];
        bool pair=b>=0,tool=b==-2;
        count=pair?12:6;
        auto fill=[&](Body& body,V arm,int id,int offset,double sign){
            V* d=B+offset;
            d[0]=world.x*(body.scale*sign);d[1]=world.y*(body.scale*sign);d[2]=world.z*(body.scale*sign);
            d[3]=body.A.x.cross(arm)*sign;d[4]=body.A.y.cross(arm)*sign;d[5]=body.A.z.cross(arm)*sign;
            for(int j=0;j<6;j++)start[offset+j]=6*id+j;
        };
        fill(l,ra,a,0,1);
        if(pair)fill(r,rb,b,6,-1);
        double eff=0;
        for(int i=0;i<count;i++)eff+=std::pow(n.dot(B[i]),2);
        double vn=n.dot(u),slip=sqrt((u-n*vn).norm2()+1e-10);
        double coef=.5*(l.mu+(pair?r.mu:tool?0.:.32)),im=1/l.mass+(pair?1/r.mass:0);
        feat[0]=vn;feat[1]=slip;feat[2]=gap*100;feat[3]=coef;feat[4]=im*.1;
        feat[5]=eff*.05;feat[6]=std::max(l.degree,r.degree)*.25;
        feat[7]=pair;feat[8]=tool;write(feat+9,ra*20);write(feat+12,rb*20);
        feat[15]=l.spin.dot(n)*.1;
        for(int j=0;j<16;j++)feat[j]=std::clamp(feat[j],-4.,4.);
        double y[48],z[32],o[4];
        net=layer<16,48>(net,feat,y);
        net=layer<48,32>(net,y,z);
        layer<32,4,true>(net,z,o);
        friction=coef*(1+.5*o[0]);
        double bounce=(pair?.22:tool?0.:.135)*(1+.8*o[1]);
        weight=(tool?9.:2.8+1.9*o[2])/im;
        double bias=(std::max(0.,gap)+.2*std::clamp(gap,-.01,0.))/dt
                    +bounce*std::min(0.,vn+.16)+friction*slip*(.8+.4*o[3]);
        u=u+n*bias;
    }
    V correction(Body* bodies,const double* net){
        if(impulse.norm2()==0)return {};
        V shared=b>=0?(ra+rb)*.5:ra;
        V rate=bodies[a].spin-(b>=0?bodies[b].spin:V{});
        write(feat+16,impulse*10);write(feat+19,rate*.1);
        for(int j=16;j<22;j++)feat[j]=std::clamp(feat[j],-4.,4.);
        double y[24],z[16],o[3];
        net=layer<22,24>(net+2516,feat,y);
        net=layer<24,16>(net,y,z);
        layer<16,3,true>(net,z,o);
        double along=shared.dot(n),twist=rate.dot(n);
        V t=shared-n*along;
        V shift=n*(.002*o[0]*std::tanh(50*along))+t*(.003*o[1]/sqrt(t.norm2()+.0004));
        return shift.cross(impulse)+n*(.0015*o[2]*impulse.dot(n)*twist/sqrt(1+twist*twist));
    }
};

// At most four witnesses per floor, body pair and paddle patch.
struct Witness {double key;int i,j;V n;};
struct Nearest {
    Witness items[4];int used=0;
    void insert(Witness w){
        int j=used;
        while(j>0 && w.key<items[j-1].key){
            if(j<4)items[j]=items[j-1];
            j--;
        }
        if(j<4){items[j]=w;used=std::min(4,used+1);}
    }
};
struct Scene {
    Body bodies[3];
    Patch contacts[36];
    int count;
    V tool,velocity;
    void add(int a,int b,V point,V n,double gap){
        if(gap>=.037)return;
        Body& l=bodies[a];
        V ra=point-l.p,rb={},u=l.v+l.spin.cross(ra);
        if(b>=0){
            Body& r=bodies[b];
            rb=point-r.p;u=u-r.v-r.spin.cross(rb);
        }else if(b==-2)u=u-velocity;
        if(gap>=.0006 && gap+u.dot(n)*dt>=0)return;
        Patch& c=contacts[count++];
        c.a=a;c.b=b;c.n=n;c.gap=gap;c.ra=ra;c.rb=rb;c.u=u;
        l.degree++;
        if(b!=-1)l.rest=false;
        if(b>=0){bodies[b].degree++;bodies[b].rest=false;}
    }
    void floor(int a){
        Body& l=bodies[a];
        if(l.rest)return;
        V x=l.R.x*.013,y=l.R.y*.013,z=l.R.z*.016;
        V base[]={V{}-x-y,x-y,x+y,y-x};
        V v[K*8];int m=0;
        double bottom=1;
        for(int i=0;i<l.size;i++)for(double sign:{-1.,1.})for(V r:base){
            v[m]=l.rel[i]+(r+z*sign);
            bottom=std::min(bottom,v[m++].z);
        }
        if(l.p.z+bottom-floor_z>=.037)return;
        double w[K*8],best=-1;
        int p=0,q=0,t=0,u=0;
        auto radius=[](V a){return a.x*a.x+a.y*a.y;};
        for(int i=0;i<m;i++){
            double d=v[i].z-bottom;
            w[i]=1/(1+std::pow(d/.003,2));
            if(d<=1e-7 && radius(v[i])>best){best=radius(v[i]);p=i;}
        }
        best=-1;
        for(int i=0;i<m;i++){
            double d=w[i]*radius(v[i]-v[p]);
            if(d>best){best=d;q=i;}
        }
        V ray=v[q]-v[p];
        double lo=0,hi=0;
        for(int i=0;i<m;i++){
            double area=w[i]*ray.cross(v[i]-v[p]).z;
            if(area<lo){lo=area;u=i;}
            if(area>hi){hi=area;t=i;}
        }
        for(int i:{p,q,t,u})add(a,-1,l.p+v[i],world.z,l.p.z+v[i].z-floor_z);
    }
    void pair(int a,int b){
        Body& l=bodies[a];Body& r=bodies[b];
        Nearest list;
        for(int i=0;i<l.size;i++)for(int j=0;j<r.size;j++)
            list.insert({(l.centers[i]-r.centers[j]).norm2(),i,j,{}});
        // A separating axis with gap <37 mm is necessary on all 3 body axes.
        if(list.items[0].key>3*std::pow(.016+.025+.037,2))return;
        V axes[15]={l.R.x,l.R.y,l.R.z,r.R.x,r.R.y,r.R.z};
        double reach[15];int k=6;
        for(int i=0;i<3;i++)for(int j=3;j<6;j++){
            V n=axes[i].cross(axes[j]);
            if(n.norm2()>1e-12)axes[k++]=n*(1/sqrt(n.norm2()));
        }
        for(int i=0;i<k;i++)reach[i]=l.R.support(axes[i])+r.R.support(axes[i]);
        for(int j=0;j<list.used;j++){
            auto w=list.items[j];
            V x=l.centers[w.i],y=r.centers[w.j],n={};
            double gap=-1;
            for(int i=0;i<k;i++){
                double s=(x-y).dot(axes[i]);
                if(abs(s)-reach[i]>gap){gap=abs(s)-reach[i];n=axes[i]*(s<0?-1.:1.);}
            }
            add(a,b,(x+y+r.R.feature(n)-l.R.feature(n))*.5,n,gap);
        }
    }
    void paddle(int a){
        Body& l=bodies[a];
        V axes[]={l.R.x,l.R.y,l.R.z,world.x,world.y,world.z};
        Nearest list;
        for(int i=0;i<l.size;i++){
            V d=l.centers[i]-tool,n={};
            if(abs(d.x)>.074 || abs(d.y)>.088 || abs(d.z)>.069)continue;
            double gap=-1;
            for(V axis:axes){
                double s=d.dot(axis);
                double sep=abs(s)-l.R.support(axis)-.012*abs(axis.x)-.026*abs(axis.y)-.007*abs(axis.z);
                if(sep>gap){gap=sep;n=axis*(s<0?-1.:1.);}
            }
            list.insert({gap,i,0,n});
        }
        for(int j=0;j<list.used;j++){
            auto w=list.items[j];V d=l.centers[w.i]-tool;
            add(a,-2,tool+V{std::clamp(d.x,-.012,.012),std::clamp(d.y,-.026,.026),
                            std::clamp(d.z,-.007,.007)},w.n,w.key);
        }
    }
    void build(const double* curve,const double* net){
        tool=read(curve);velocity=(read(curve+3)-tool)*(1/dt);
        count=0;
        for(auto& body:bodies)body.free_step();
        for(int i=0;i<3;i++){
            for(int j=i+1;j<3;j++)pair(i,j);
            paddle(i);
        }
        for(int i=0;i<3;i++)floor(i);
        for(int i=0;i<count;i++)contacts[i].prepare(bodies,net);
    }
};

using Matrix=double[D][D];
double dot(const double* x,const double* y){
    double d=0;
    for(int i=0;i<D;i++)d+=x[i]*y[i];
    return d;
}
// Objective, residual and symmetric generalized Hessian. Trial line-search
// evaluations do not overwrite accepted impulses.
double evaluate(Scene& scene,const double* x,double* g=nullptr,double (*H)[D]=nullptr){
    double value=dot(x,x);
    if(g)for(int i=0;i<D;i++){
        g[i]=x[i];std::fill(H[i],H[i]+D,0.);H[i][i]=1;
    }
    for(int i=0;i<scene.count;i++){
        Patch& c=scene.contacts[i];
        V y=V{}-c.u;
        for(int j=0;j<c.count;j++)y=y-c.B[j]*x[c.start[j]];
        double a=y.dot(c.n),mu=c.friction;
        V t=y-c.n*a;double r=sqrt(t.norm2());
        if(a+mu*r<=0){if(g)c.impulse={};continue;}
        bool inner=r<=mu*a;
        double h=(a+mu*r)/(1+mu*mu);
        V e=inner?V{}:t*(1/r),d=c.n+e*mu;
        V p=inner?y:d*h;
        value+=c.weight*p.norm2();
        if(!g)continue;
        c.impulse=p*c.weight;
        for(int j=0;j<c.count;j++){
            int row=c.start[j];
            V b=c.B[j];
            g[row]-=c.impulse.dot(b);
            V m=inner?b:d*(d.dot(b)/(1+mu*mu))+(b-c.n*c.n.dot(b)-e*e.dot(b))*(mu*h/r);
            m=m*c.weight;
            for(int k=0;k<=j;k++){
                int col=c.start[k];
                double hess=m.dot(c.B[k]);
                H[row][col]+=hess;
                if(j!=k)H[col][row]+=hess;
            }
        }
    }
    return .5*value;
}

struct Factor {
    Matrix L;
    int width;
    void build(const Matrix& H,int size){
        width=size;
        for(int i=0;i<D;i++)for(int j=i-i%width;j<=i;j++){
            double a=H[i][j];
            for(int k=i-i%width;k<j;k++)a-=L[i][k]*L[j][k];
            L[i][j]=(i==j)?1/sqrt(a):a*L[j][j];
        }
    }
    void apply(const double* r,double* x) const {
        for(int i=0;i<D;i++){
            double a=r[i];
            for(int k=i-i%width;k<i;k++)a-=L[i][k]*x[k];
            x[i]=a*L[i][i];
        }
        for(int i=D-1;i>=0;i--){
            double a=x[i];
            for(int k=i+1;k<i-i%width+width;k++)a-=L[k][i]*x[k];
            x[i]=a*L[i][i];
        }
    }
};
// Switch on normalized intra-body coupling. Both arms use the same
// inexact-Newton forcing sequence, line search and direct-solve safeguard.
bool linear(const Matrix& H,const double* g,double* x,double tol,bool adaptive,double* stats){
    bool block=false;
    if(adaptive)for(int i=0;i<D && !block;i++)for(int j=i-i%6;j<i;j++)
        if(H[i][j]*H[i][j]>.16*H[i][i]*H[j][j])block=true;
    stats[block?3:4]++;
    double r[D],z[D],p[D],hp[D],rz=0;
    Factor M;
    M.build(H,block?6:1);
    std::copy(g,g+D,r);std::fill(x,x+D,0.);
    for(int k=0;k<14;k++){
        stats[2]++;
        M.apply(r,z);
        double next=dot(r,z),beta=k==0?0:next/rz;
        for(int i=0;i<D;i++)p[i]=(k==0?z[i]:z[i]+beta*p[i]);
        rz=next;
        for(int i=0;i<D;i++)hp[i]=dot(H[i],p);
        double alpha=rz/dot(p,hp);
        for(int i=0;i<D;i++){x[i]+=alpha*p[i];r[i]-=alpha*hp[i];}
        if(dot(r,r)<=tol*tol)return false;
    }
    M.build(H,D);M.apply(g,x);
    return true;
}
void tick(Scene& scene,const double* curve,const double* net,bool adaptive,double* stats){
    stats[0]++;
    scene.build(curve,net);
    double x[D]={};
    V moments[3]={};
    if(scene.count){
        double g[D],d[D],trial[D],start=0;
        Matrix H;
        bool rescued=false;
        for(int k=0;;k++){
            double val=evaluate(scene,x,g,H);
            double norm=sqrt(dot(g,g));
            if(k==0)start=norm;
            bool converged=norm<=1e-8+1e-6*start;
            if(converged || k==24){
                stats[5]+=rescued;stats[6]+=!converged;
                stats[7]=std::max(stats[7],norm);
                break;
            }
            stats[1]++;
            double eta=std::clamp(.10*sqrt(norm/start),.0001,.08);
            rescued|=linear(H,g,d,norm*eta,adaptive,stats);
            double slope=dot(g,d);
            for(double a=1;;a*=.5){
                for(int i=0;i<D;i++)trial[i]=x[i]-a*d[i];
                if(evaluate(scene,trial)<=val-1e-4*a*slope || a<=1./1024)break;
            }
            std::copy(trial,trial+D,x);
        }
        for(int j=0;j<scene.count;j++){
            Patch& c=scene.contacts[j];V q=c.correction(scene.bodies,net);
            moments[c.a]=moments[c.a]+q;
            if(c.b>=0)moments[c.b]=moments[c.b]-q;
        }
    }
    for(int j=0;j<3;j++)scene.bodies[j].integrate(x+j*6,moments[j]);
}
} // namespace

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void verify_peak(int points,int horizon,int adaptive,const double* state,
        const double* props,const double* cells,const int* counts,const double* curves,
        const double* net,double* out,double* stats,const double* reset,double* peaks){
    for(int lane=0;lane<points;lane++){
        Scene scene;
        for(int j=0;j<3;j++)scene.bodies[j].init(state+j*12,props+lane*6+j*2,cells+j*K*2,counts[j]);
        for(int h=0;h<horizon;h++){
            for(auto& body:scene.bodies){body.v={};body.L={};}
            double peak2=0;
            for(int t=0;t<60;t++){
                tick(scene,curves+(61*h+t)*3,net,adaptive,stats);
                if(peaks)for(int j=1;j<3;j++){
                    V p=scene.bodies[j].p;
                    double x=p.x-reset[2*j],y=p.y-reset[2*j+1];
                    peak2=std::max(peak2,x*x+y*y);
                }
            }
            if(peaks)*peaks++=std::sqrt(peak2);
            for(auto& body:scene.bodies){
                write(out,body.p);write(out+3,body.R.x);write(out+6,body.R.y);write(out+9,body.R.z);
                out+=12;
            }
        }
    }
}

extern "C" EXPORT void verify(int points,int horizon,int adaptive,const double* state,
        const double* props,const double* cells,const int* counts,const double* curves,
        const double* net,double* out,double* stats){
    verify_peak(points,horizon,adaptive,state,props,cells,counts,curves,net,out,stats,nullptr,nullptr);
}
