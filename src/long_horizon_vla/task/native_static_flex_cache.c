/* Experimental exact-input cache for MuJoCo 3.4.0 world-static rigid flexes.
 * Explicit per-thread registration; public reset/copy/delete invalidates every
 * thread via an epoch. No engine binary or geometry is modified.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mujoco/mujoco.h>
#if mjVERSION_HEADER != 340
#error This experimental cache is restricted to MuJoCo 3.4.0
#endif

typedef struct { const void* input; void* copy; size_t size; } Buffer;
typedef struct {
  const mjModel* m; mjData* d;
  Buffer inputs[24]; int ninput, valid;
  int nflex, nvert, nelemdata, nedge, nbvh, nv, nbvhstatic;
  int flags, jacobian;
  mjtNum world_pos[3], world_mat[9];
  uint64_t epoch, hits, misses;
} Cache;
static _Thread_local Cache cache;
static _Atomic uint64_t epoch;
static void (*original_flex)(const mjModel*,mjData*);
static void (*original_reset)(const mjModel*,mjData*);
static void (*original_debug)(const mjModel*,mjData*,unsigned char);
static void (*original_keyframe)(const mjModel*,mjData*,int);
static mjData* (*original_copy)(mjData*,const mjModel*,const mjData*);
static void (*original_delete_data)(mjData*);
static void (*original_delete_model)(mjModel*);
static void (*original_set_const)(mjModel*,mjData*);
static mjModel* (*original_copy_model)(mjModel*,const mjModel*);
static mjData* (*original_make_data)(const mjModel*);
static void* (**user_malloc_hook)(size_t);
static int reclaim_zero_pages;
static size_t page_size;
static _Atomic uint64_t zero_page_bytes;

static void* symbol(const char* name) {
  void* value=dlsym(RTLD_NEXT,name);
  if (!value) { fprintf(stderr,"native flex cache: missing %s\n",name); abort(); }
  return value;
}
__attribute__((constructor)) static void initialize(void) {
  int (*version)(void)=symbol("mj_version");
  if (version()!=340) {fprintf(stderr,"native flex cache requires MuJoCo 3.4.0\n");abort();}
  original_flex=symbol("mj_flex"); original_reset=symbol("mj_resetData");
  original_debug=symbol("mj_resetDataDebug");
  original_keyframe=symbol("mj_resetDataKeyframe");
  original_copy=symbol("mj_copyData");
  original_delete_data=symbol("mj_deleteData");
  original_delete_model=symbol("mj_deleteModel");
  original_set_const=symbol("mj_setConst");
  original_copy_model=symbol("mj_copyModel");
  original_make_data=symbol("mj_makeData");
  user_malloc_hook=symbol("mju_user_malloc");
  const char* reclaim=getenv("MOMANIP_RECLAIM_STATIC_FLEX_ZERO_PAGES");
  reclaim_zero_pages=reclaim && !strcmp(reclaim,"1");
  long page=sysconf(_SC_PAGESIZE);
  page_size=page>0 ? (size_t)page : 0;
}
static void clear(void) {
  for (int i=0;i<cache.ninput;i++) free(cache.inputs[i].copy);
  memset(&cache,0,sizeof(cache));
}
static int eligible(const mjModel* m) {
  if (!m || !m->nflex) return 0;
  for (int f=0;f<m->nflex;f++)
    if (!m->flex_rigid[f] || m->flex_interp[f] ||
        (m->flex_bvhadr[f]>=0 && m->flex_bvhadr[f]<m->nbvhstatic)) return 0;
  for (int v=0;v<m->nflexvert;v++)
    if (m->flex_vertbodyid[v]) return 0;
  return 1;
}

/* Default MuJoCo allocations are private anonymous malloc storage. Reclaim
 * only complete interior pages whose bytes are verified to be zero. Linux
 * supplies zero-filled pages on subsequent access, preserving every byte and
 * ordinary later writes. Never touch allocation headers or adjacent fields.
 * The opt-in guard excludes custom allocators and plugins. Calls happen only
 * at synchronous data creation/reset/copy boundaries, not simulation steps.
 */
static size_t reclaim_zero_span(void* pointer,size_t size) {
  if (!page_size || size<1024*1024) return 0;
  uintptr_t address=(uintptr_t)pointer;
  if (!pointer || size>UINTPTR_MAX-address) return 0;
  uintptr_t begin=address+(page_size-address%page_size)%page_size;
  uintptr_t end=(address+size)/page_size*page_size;
  if (end<=begin) return 0;
  const unsigned char* bytes=(const unsigned char*)begin;
  uint64_t combined=0;
  for (size_t offset=0;offset<end-begin;offset+=sizeof(uint64_t)) {
    uint64_t value;
    memcpy(&value,bytes+offset,sizeof(value));
    combined|=value;
  }
  if (combined || madvise((void*)begin,end-begin,MADV_DONTNEED)) return 0;
  return end-begin;
}

uint64_t native_static_flex_reclaim_zero_pages(const mjModel* m,mjData* d) {
  if (!reclaim_zero_pages || !m || !d || *user_malloc_hook || m->nplugin ||
      m->nv<=0 || !eligible(m)) return 0;
  size_t count=(size_t)m->nflexedge*(size_t)m->nv;
  if (count>SIZE_MAX/sizeof(mjtNum)) return 0;
  uint64_t bytes=reclaim_zero_span(d->flexedge_J,count*sizeof(mjtNum));
  bytes+=reclaim_zero_span(d->flexedge_J_colind,count*sizeof(int));
  atomic_fetch_add(&zero_page_bytes,bytes);
  return bytes;
}

uint64_t native_static_flex_zero_page_bytes(void) {
  /* Cumulative advised bytes, not a measurement of unique resident savings. */
  return atomic_load(&zero_page_bytes);
}
static int add(const void* input,size_t size) {
  Buffer* b=&cache.inputs[cache.ninput++];
  b->input=input; b->size=size;
  b->copy=malloc(size ? size : 1);
  if (!b->copy) return 0;
  if (size) memcpy(b->copy,input,size);
  return 1;
}
#define ADD(field,count) if (!add(m->field,(size_t)(count)*sizeof(*m->field))) {clear(); return 0;}
int native_static_flex_cache_enable(const mjModel* m,mjData* d) {
  clear();
  if (!d || !eligible(m)) return 0;
  cache.m=m; cache.d=d;
  cache.nflex=m->nflex;cache.nvert=m->nflexvert;cache.nelemdata=m->nflexelemdata;
  cache.nedge=m->nflexedge;cache.nbvh=m->nbvh;cache.nv=m->nv;
  cache.nbvhstatic=m->nbvhstatic;
  ADD(flex_vert,3*m->nflexvert); ADD(flex_vertbodyid,m->nflexvert);
  ADD(flex_rigid,m->nflex); ADD(flex_interp,m->nflex); ADD(flex_centered,m->nflex);
  ADD(flex_vertadr,m->nflex); ADD(flex_vertnum,m->nflex);
  ADD(flex_dim,m->nflex); ADD(flex_elemnum,m->nflex);
  ADD(flex_elemdataadr,m->nflex); ADD(flex_elemadr,m->nflex);
  ADD(flex_elem,m->nflexelemdata); ADD(flex_radius,m->nflex);
  ADD(flex_bvhadr,m->nflex); ADD(flex_bvhnum,m->nflex);
  // mj_flex reads only dynamic BVH nodes; unrelated mesh/body BVHs are static.
  if (!add(m->bvh_nodeid+m->nbvhstatic,
           (size_t)(m->nbvh-m->nbvhstatic)*sizeof(*m->bvh_nodeid)) ||
      !add(m->bvh_child+2*m->nbvhstatic,
           (size_t)(m->nbvh-m->nbvhstatic)*2*sizeof(*m->bvh_child))) {
    clear();return 0;
  }
  return 1;
}
void native_static_flex_cache_stats(uint64_t* stats) {
  stats[0]=cache.hits;stats[1]=cache.misses;stats[2]=atomic_load(&epoch);
  stats[3]=0;
  for (int i=0;i<cache.ninput;i++) stats[3]+=cache.inputs[i].size;
}
int native_static_flex_cache_api_version(void) { return 1; }

void mj_flex(const mjModel* m,mjData* d) {
  if (m!=cache.m || d!=cache.d) { original_flex(m,d); return; }
  if (m->nflex!=cache.nflex || m->nflexvert!=cache.nvert ||
      m->nflexelemdata!=cache.nelemdata || m->nflexedge!=cache.nedge ||
      m->nbvh!=cache.nbvh || m->nv!=cache.nv || m->nbvhstatic!=cache.nbvhstatic) {
    clear();original_flex(m,d);return;
  }
  uint64_t current_epoch=atomic_load(&epoch);
  int unchanged=cache.valid && cache.epoch==current_epoch &&
    cache.flags==m->opt.disableflags && cache.jacobian==m->opt.jacobian &&
    !memcmp(cache.world_pos,d->xpos,sizeof(cache.world_pos)) &&
    !memcmp(cache.world_mat,d->xmat,sizeof(cache.world_mat));
  for (int i=0;unchanged && i<cache.ninput;i++) {
    Buffer* b=&cache.inputs[i];
    unchanged=!memcmp(b->copy,b->input,b->size);
  }
  if (unchanged) {cache.hits++;return;}
  cache.misses++;
  original_flex(m,d);
  // A caller may have changed a world-static flex to a body-attached one.
  // Fall back permanently until explicit re-registration in that case.
  if (!eligible(m)) {clear();return;}
  for (int i=0;i<cache.ninput;i++) {
    Buffer* b=&cache.inputs[i];memcpy(b->copy,b->input,b->size);
  }
  cache.flags=m->opt.disableflags;cache.jacobian=m->opt.jacobian;
  memcpy(cache.world_pos,d->xpos,sizeof(cache.world_pos));
  memcpy(cache.world_mat,d->xmat,sizeof(cache.world_mat));
  cache.epoch=current_epoch;cache.valid=1;
}
void mj_resetData(const mjModel* m,mjData* d) {
  atomic_fetch_add(&epoch,1);original_reset(m,d);
  native_static_flex_reclaim_zero_pages(m,d);
}
void mj_resetDataDebug(const mjModel* m,mjData* d,unsigned char value) {
  atomic_fetch_add(&epoch,1);original_debug(m,d,value);
  native_static_flex_reclaim_zero_pages(m,d);
}
void mj_resetDataKeyframe(const mjModel* m,mjData* d,int key) {
  atomic_fetch_add(&epoch,1);original_keyframe(m,d,key);
  native_static_flex_reclaim_zero_pages(m,d);
}
mjData* mj_copyData(mjData* dest,const mjModel* m,const mjData* src) {
  atomic_fetch_add(&epoch,1);
  mjData* result=original_copy(dest,m,src);
  native_static_flex_reclaim_zero_pages(m,result);
  return result;
}
mjData* mj_makeData(const mjModel* m) {
  mjData* result=original_make_data(m);
  native_static_flex_reclaim_zero_pages(m,result);
  return result;
}
void mj_deleteData(mjData* d) {
  atomic_fetch_add(&epoch,1);if (d==cache.d) clear();original_delete_data(d);
}
void mj_deleteModel(mjModel* m) {
  atomic_fetch_add(&epoch,1);if (m==cache.m) clear();original_delete_model(m);
}

void mj_setConst(mjModel* m,mjData* d) {
  atomic_fetch_add(&epoch,1);original_set_const(m,d);
}

mjModel* mj_copyModel(mjModel* dest,const mjModel* src) {
  atomic_fetch_add(&epoch,1);if (dest==cache.m) clear();
  return original_copy_model(dest,src);
}
