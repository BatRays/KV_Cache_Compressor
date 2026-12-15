// Scalar scheduling with compiler-vectorized dot products. Only A1 and A5.
// Reconstruct A5 keys on each group boundary, values on insertion. Both
// modes keep reconstructed int16 rows on CPU, so this is a numerical control.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <chrono>
#include <stdexcept>
#include <cstring>
using i64=int64_t;
using I=int16_t;
using U=uint32_t;
using Clock=std::chrono::steady_clock;
static int8_t wt[1240448];
static U scale[8795];
static I gamma_[1152],rope[512][16][2];
static int root[1536],expo[256],sig[1024];
static I mem[4][2][2][512][32];
static inline I sat(i64 x){return (I)std::clamp<i64>(x,-32768,32767);}
static inline i64 rnd(i64 x,int shift){return (x+(i64(1)<<(shift-1)))>>shift;}
static inline i64 scaled(int x,U s){return rnd(i64(x)*(s&0xffffff),s>>24);}
template<int W> inline int dot(const I* x,const int8_t* w){
    int sum=0;
    for(int j=0;j<W;j++)sum+=x[j]*w[j];
    return sum;
}
template<int W> void lin(I* y,const I* x,int start,int row,int count){
    for(int i=0;i<count;i++)y[i]=sat(scaled(dot<W>(x,wt+start+i*W),scale[row+i]));
}
void norm(I* y,const I* x,int off,int frac=11){
    i64 ss=0;
    for(int i=0;i<128;i++) ss+=i64(x[i])*x[i];
    U ms=(ss>>7)+268;
    int q=(31-__builtin_clz(ms))/2;
    i64 r=root[((i64(ms)<<9)>>(2*q))-512];
    for(int i=0;i<128;i++) y[i]=sat(rnd(r*x[i]*gamma_[off+i],27+q-frac));
}
// Signed power-of-two quantization with nearest-even rounding.
static inline int even(int x,int s){
    if(!s)return x;
    int a=std::abs(x),q=a>>s,r=a-(q<<s),mid=1<<(s-1);
    q+=(r>mid||(r==mid && (q&1)));
    return x<0?-q:q;
}
template<int top> void quant(I *p){
    int lo=*std::min_element(p,p+32),hi=*std::max_element(p,p+32),s=0;
    while((top<<s)<hi-lo) ++s;
    int base=even(lo,s);
    for(int i=0;i<32;i++) p[i]=sat(std::clamp(even(p[i],s),base,base+top)*(1<<s));
}
void attention(I* y,const I* q,const I k[][32],const I v[][32],int n){
    int score[512];int peak=INT32_MIN;
    for(int t=0;t<n;t++){
        i64 z=0;
        for(int j=0;j<32;j++)z+=i64(k[t][j])*q[j];
        score[t]=(int)rnd(z*16714,28);
        peak=std::max(peak,score[t]);
    }
    i64 acc[32]={},total=0;
    for(int t=0;t<n;t++){
        int d=peak-score[t],s=d>>8;
        if(s>=16)continue;
        int a=expo[d&255],p=s?(int)rnd(a,s):a;
        total+=p;
        for(int j=0;j<32;j++)acc[j]+=i64(p)*v[t][j];
    }
    i64 inv=(i64(1)<<40)/total;
    for(int j=0;j<32;j++)y[j]=sat(rnd(acc[j]*inv,40));
}
int step(int id,int pos,int mode,bool final){
    I x[128],z[128],v[256],a[128],gu[682],h[352]={};
    const int emb=22688*32,erow=4776;
    for(int j=0;j<128;j++)x[j]=sat(scaled(wt[emb+128*id+j],scale[erow+id]));
    for(int l=0;l<4;l++){
        int w=l*5672*32,r=l*1194;
        norm(z,x,l*256);
        lin<128>(v,z,w,r,256);
        for(int j=0;j<192;j+=32)for(int i=0;i<16;i++){
            int u=v[j+i],b=v[j+i+16],c=rope[pos][i][0],s=rope[pos][i][1];
            v[j+i]=sat(rnd(i64(u)*c-i64(b)*s,14));
            v[j+i+16]=sat(rnd(i64(b)*c+i64(u)*s,14));
        }
        for(int head=0;head<2;head++){
            auto k=mem[l][0][head],val=mem[l][1][head];
            std::copy_n(v+128+32*head,32,k[pos]);
            std::copy_n(v+192+32*head,32,val[pos]);
            if(mode==2){
                quant<15>(val[pos]);
                if((pos&31)==31)for(int j=0;j<32;j++){
                    I temp[32];
                    for(int t=0;t<32;t++)temp[t]=k[pos-31+t][j];
                    quant<255>(temp);
                    for(int t=0;t<32;t++)k[pos-31+t][j]=temp[t];
                }
            }
            for(int j=head*64;j<head*64+64;j+=32)attention(a+j,v+j,k,val,pos+1);
        }
        lin<128>(z,a,w+256*128,r+256,128);
        for(int j=0;j<128;j++)x[j]=sat(x[j]+z[j]);
        norm(z,x,l*256+128);
        lin<128>(gu,z,w+384*128,r+384,682);
        for(int j=0;j<341;j++)h[j]=sat(rnd(i64(gu[j])*sig[(gu[j]>>6)+512]*gu[j+341],27));
        lin<352>(z,h,w+1066*128,r+1066,128);
        for(int j=0;j<128;j++)x[j]=sat(x[j]+z[j]);
    }
    if(!final)return -1;
    norm(z,x,1024,10);
    i64 best=INT32_MIN; int idx=0;
    for(int j=0;j<4019;j++){
        i64 logit=std::clamp<i64>(scaled(dot<128>(z,wt+emb+j*128),scale[erow+j]),INT32_MIN,INT32_MAX);
        if(logit>best){best=logit;idx=j;}
    }
    return idx;
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::ifstream in(argv[1],std::ios::binary),rom(argv[2],std::ios::binary);
    auto rd=[](auto& stream,auto& item){
        if(!stream.read(reinterpret_cast<char*>(&item),sizeof(item)))throw std::runtime_error("model data truncated");};
    rd(in,wt); rd(in,scale);in.seekg(1275648);rd(in,gamma_);
    rd(rom,rope);rd(rom,root);rd(rom,expo);rd(rom,sig);
    int n,mode,rep;
    while(std::cin>>n>>mode>>rep){
        if(n<1||n>481||(mode!=0&&mode!=2)||rep<1||rep>500)return 3;
        int ids[481],out[32];
        for(int i=0;i<n;i++)if(!(std::cin>>ids[i])||ids[i]<0||ids[i]>=4019)return 4;
        for(int r=0;r<=rep;r++){
            auto t0=Clock::now();
            for(int j=0;j<n;j++)out[0]=step(ids[j],j,mode,j==n-1);
            auto t1=Clock::now();
            for(int j=1;j<32;j++)out[j]=step(out[j-1],n+j-1,mode,true);
            auto t2=Clock::now();
            std::cout<<n<<" "<<mode<<" "<<r<<" "<<std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count()
                     <<" "<<std::chrono::duration_cast<std::chrono::nanoseconds>(t2-t1).count();
            for(int j:out)std::cout<<" "<<j;
            std::cout<<std::endl;
        }
    }
}
