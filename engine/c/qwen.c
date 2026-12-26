// The Blood engine's algorithm, step for step, in C. Vector width is 8 lanes (AVX2), or 16 with -DWIDE (AVX-512).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#ifdef WIDE
typedef __m512 V;
#define L 16
#define LD _mm512_loadu_ps
#define ST _mm512_storeu_ps
#define SET _mm512_set1_ps
#define FMA _mm512_fmadd_ps
#define MIN _mm512_min_ps
#define MAX _mm512_max_ps
static inline V LB(const int16_t*p){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((void*)p)),16));}
static inline V POW2(V s){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_castps_si512(s),_mm512_set1_epi32(127)),23));}
#else
typedef __m256 V;
#define L 8
#define LD _mm256_loadu_ps
#define ST _mm256_storeu_ps
#define SET _mm256_set1_ps
#define FMA _mm256_fmadd_ps
#define MIN _mm256_min_ps
#define MAX _mm256_max_ps
static inline V LB(const int16_t*p){return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((void*)p)),16));}
static inline V POW2(V s){return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(s),_mm256_set1_epi32(127)),23));}
#endif
static inline float sum(V v){float a[L],s=0;ST(a,v);for(int i=0;i<L;i++)s+=a[i];return s;}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec*1e-6;}
static float*fnew(size_t n){return calloc(n,4);}
static float dot(const float*a,const float*b,long n){V s=SET(0),t=s;for(long i=0;i<n;i+=2*L){s=FMA(LD(a+i),LD(b+i),s);t=FMA(LD(a+i+L),LD(b+i+L),t);}return sum(s+t);}
static void dot4x1(const int16_t*w,const float*x,long n,float*o,long st){
  V a[4],b[4];for(int k=0;k<4;k++)a[k]=b[k]=SET(0);
  for(long i=0;i<n;i+=2*L){V u=LD(x+i),v=LD(x+i+L);for(int k=0;k<4;k++){a[k]=FMA(LB(w+k*n+i),u,a[k]);b[k]=FMA(LB(w+k*n+i+L),v,b[k]);}}
  for(int k=0;k<4;k++)o[k*st]=sum(a[k]+b[k]);}
static void dot4x3(const int16_t*w,const float*x,long n,float*o,long st){
  V a[4][3];for(int k=0;k<4;k++)for(int j=0;j<3;j++)a[k][j]=SET(0);
  for(long i=0;i<n;i+=L){V v0=LD(x+i),v1=LD(x+n+i),v2=LD(x+2*n+i);
    for(int k=0;k<4;k++){V m=LB(w+k*n+i);a[k][0]=FMA(m,v0,a[k][0]);a[k][1]=FMA(m,v1,a[k][1]);a[k][2]=FMA(m,v2,a[k][2]);}}
  for(int k=0;k<4;k++)for(int j=0;j<3;j++)o[k*st+j]=sum(a[k][j]);}
static float*matmul(const int16_t*w,const float*x,long n,long m,long T){ // m is a multiple of 4
  float*o=fnew(m*T);long batch=(3072/n>1?3072/n:1)*3;
  #pragma omp parallel for schedule(dynamic)
  for(long c=0;c<m;c+=64){long e=c+64<m?c+64:m;
    for(long f=0;f<T;f+=batch){long to=f+batch<T?f+batch:T;
      for(long r=c;r<e;r+=4){long t=f;for(;t+3<=to;t+=3)dot4x3(w+r*n,x+t*n,n,o+r*T+t,T);for(;t<to;t++)dot4x1(w+r*n,x+t*n,n,o+r*T+t,T);}}}
  if(T==1)return o;float*y=fnew(m*T);
  #pragma omp parallel for schedule(dynamic)
  for(long g=0;g<T;g+=8)for(long lo=0;lo<m;lo+=32)for(long t=g;t<g+8&&t<T;t++)for(long r=lo;r<lo+32&&r<m;r++)y[t*m+r]=o[r*T+t];
  free(o);return y;}
static inline V vexp(V x){V v=MIN(MAX(x,SET(-87)),SET(88)),mg=SET(12582912.0f),s=FMA(v,SET(1.44269502f),mg),k=s-mg;
  V r=FMA(k,SET(-0.693145751953125f),v);r=FMA(k,SET(-0.000001428606765330187f),r);V p=SET(0.0013888889f);
  p=FMA(p,r,SET(0.0083333333f));p=FMA(p,r,SET(0.041666667f));p=FMA(p,r,SET(0.16666667f));p=FMA(p,r,SET(0.5f));p=FMA(p,r,SET(1));p=FMA(p,r,SET(1));return p*POW2(s);}
static void softmax(float*x,long n){float top=-INFINITY;for(long i=0;i<n;i++)if(x[i]>top)top=x[i];V S=SET(0);long i=0;
  for(;i+L<=n;i+=L){V e=vexp(LD(x+i)-SET(top));S+=e;ST(x+i,e);}float s=sum(S);for(;i<n;i++)s+=x[i]=expf(x[i]-top);for(i=0;i<n;i++)x[i]*=1/s;}
static void norm(float*x,const float*sc,long n,long rows,float eps){for(long r=0;r<rows;r++,x+=n){float k=1/sqrtf(dot(x,x,n)/n+eps);for(long i=0;i<n;i+=L)ST(x+i,LD(x+i)*SET(k)*LD(sc+i));}}
static char*hdr;static char*base;
static int16_t*T_(const char*fmt,int i){char k[99],q[120];snprintf(k,99,fmt,i);snprintf(q,120,"\"%s\"",k);char*p=strstr(hdr,q);if(!p){puts(q);exit(1);}p=strstr(p,"\"data_offsets\":[")+16;size_t a,b;sscanf(p,"%zu,%zu",&a,&b);int16_t*o=malloc(b-a);memcpy(o,base+a,b-a);return o;}
static float*F_(const char*f,int i,int n){int16_t*w=T_(f,i);float*o=fnew(n);for(int j=0;j<n;j++){uint32_t u=(uint32_t)(uint16_t)w[j]<<16;memcpy(o+j,&u,4);}free(w);return o;}
enum{H=1024,FF=3072,N=28,Q=16,K=8,D=128,VO=151936};
static struct{int16_t*q,*k,*v,*o,*g,*u,*d;float*ni,*np,*qn,*kn,*ck,*cv;}Y[N];static int16_t*E;static float*NF,*cs,*sn;static long P,MX;static const float eps=1e-6f;
static void rot(float*x,long p){for(int i=0;i<64;i++){float a=x[i],b=x[64+i],c=cs[p*64+i],s=sn[p*64+i];x[i]=a*c-b*s;x[64+i]=b*c+a*s;}}
static float*forward(const int*id,long T){float*x=fnew(T*H);for(long t=0;t<T;t++)for(int i=0;i<H;i++){uint32_t u=(uint32_t)(uint16_t)E[(long)id[t]*H+i]<<16;memcpy(x+t*H+i,&u,4);}
  for(int l=0;l<N;l++){float*h=fnew(T*H);memcpy(h,x,T*H*4);norm(h,Y[l].ni,H,T,eps);
    float*q=matmul(Y[l].q,h,H,Q*D,T),*k=matmul(Y[l].k,h,H,K*D,T),*v=matmul(Y[l].v,h,H,K*D,T);norm(q,Y[l].qn,D,T*Q,eps);norm(k,Y[l].kn,D,T*K,eps);
    for(long t=0;t<T;t++){for(int a=0;a<Q;a++)rot(q+(t*Q+a)*D,P+t);for(int a=0;a<K;a++){rot(k+(t*K+a)*D,P+t);memcpy(Y[l].ck+(a*MX+P+t)*D,k+(t*K+a)*D,D*4);memcpy(Y[l].cv+(a*MX+P+t)*D,v+(t*K+a)*D,D*4);}}
    float*j=fnew(T*Q*D);
    #pragma omp parallel for schedule(dynamic)
    for(int a=0;a<Q;a++){float*s=fnew(P+T),*ky=Y[l].ck+(long)(a/2)*MX*D,*va=Y[l].cv+(long)(a/2)*MX*D;for(long t=0;t<T;t++){float*qq=q+(t*Q+a)*D,*y=j+(t*Q+a)*D;long n=P+t+1,p=0;const float sc=1/sqrtf(D);
      for(;p+4<=n;p+=4){V z[4];for(int m=0;m<4;m++)z[m]=SET(0);for(int i=0;i<D;i+=L){V w=LD(qq+i);for(int m=0;m<4;m++)z[m]=FMA(LD(ky+(p+m)*D+i),w,z[m]);}for(int m=0;m<4;m++)s[p+m]=sum(z[m])*sc;}
      for(;p<n;p++)s[p]=dot(qq,ky+p*D,D)*sc;softmax(s,n);
      for(p=0;p+4<=n;p+=4)for(int i=0;i<D;i+=L){V w=LD(y+i);for(int m=0;m<4;m++)w=FMA(SET(s[p+m]),LD(va+(p+m)*D+i),w);ST(y+i,w);}
      for(;p<n;p++)for(int i=0;i<D;i+=L)ST(y+i,FMA(SET(s[p]),LD(va+p*D+i),LD(y+i)));}free(s);}
    float*o=matmul(Y[l].o,j,Q*D,H,T);for(long i=0;i<T*H;i++)x[i]+=o[i];memcpy(h,x,T*H*4);norm(h,Y[l].np,H,T,eps);
    float*g=matmul(Y[l].g,h,H,FF,T),*u=matmul(Y[l].u,h,H,FF,T);for(long i=0;i<T*FF;i+=L){V a=LD(g+i);ST(g+i,a/(SET(1)+vexp(-a))*LD(u+i));}
    float*d=matmul(Y[l].d,g,FF,H,T);for(long i=0;i<T*H;i++)x[i]+=d[i];free(h);free(q);free(k);free(v);free(j);free(o);free(g);free(u);free(d);}
  P+=T;norm(x+(T-1)*H,NF,H,1,eps);float*r=matmul(E,x+(T-1)*H,H,VO,1);free(x);return r;}
static int best(float*s){int b=0;for(int i=0;i<VO;i++)if(s[i]>s[b])b=i;free(s);return b;}
int main(int c,char**a){double t0=now();char f[300];snprintf(f,300,"%s/model.safetensors",a[2]);int fd=open(f,O_RDONLY);struct stat st;fstat(fd,&st);char*m=mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);uint64_t n;memcpy(&n,m,8);hdr=calloc(n+1,1);memcpy(hdr,m+8,n);base=m+8+n;
  #define A(x) "model.layers.%d." x ".weight"
  for(int l=0;l<N;l++){Y[l].q=T_(A("self_attn.q_proj"),l);Y[l].k=T_(A("self_attn.k_proj"),l);Y[l].v=T_(A("self_attn.v_proj"),l);Y[l].o=T_(A("self_attn.o_proj"),l);Y[l].g=T_(A("mlp.gate_proj"),l);Y[l].u=T_(A("mlp.up_proj"),l);Y[l].d=T_(A("mlp.down_proj"),l);
    Y[l].ni=F_(A("input_layernorm"),l,H);Y[l].np=F_(A("post_attention_layernorm"),l,H);Y[l].qn=F_(A("self_attn.q_norm"),l,D);Y[l].kn=F_(A("self_attn.k_norm"),l,D);}
  E=T_("model.embed_tokens.weight",0);NF=F_("model.norm.weight",0,H);munmap(m,st.st_size);double t1=now();
  int*id=malloc(4<<20),T=0;for(char*p=strtok(a[3],",");p;p=strtok(0,","))id[T++]=atoi(p);int G=atoi(a[4]);MX=T+G;
  for(int l=0;l<N;l++){Y[l].ck=fnew(K*MX*D);Y[l].cv=fnew(K*MX*D);}cs=fnew(MX*64);sn=fnew(MX*64);for(long p=0;p<MX;p++)for(int i=0;i<64;i++){float w=1/powf(1e6f,2*i/128.f)*p;cs[p*64+i]=cosf(w);sn[p*64+i]=sinf(w);}
  double t2=now();int k=best(forward(id,T));double t3=now();printf("%d ",k);for(int i=1;i<G;i++){k=best(forward(&k,1));printf("%d ",k);}double t4=now();
  printf("\nload_ms %.2f prompt_tokens %d prompt_ms %.2f decode_ms_per_token %.2f\n",t1-t0,T,t3-t2,(t4-t3)/(G-1));}
