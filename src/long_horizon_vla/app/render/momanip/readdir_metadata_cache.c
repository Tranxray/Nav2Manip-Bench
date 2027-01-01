#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
/* Opt-in renderer cache: snapshot directory entries of ONE explicitly immutable
 * directory. File contents, opens, stats and every other directory are untouched. */
_Static_assert(sizeof(struct dirent)==sizeof(struct dirent64), "64-bit dirent ABI required");
static struct dirent64 *(*next64)(DIR*);
static struct dirent *(*next32)(DIR*);
static int (*close_real)(DIR*);
static void (*rewind_real)(DIR*);
static void (*seek_real)(DIR*,long);
static long (*tell_real)(DIR*);
static pthread_once_t once=PTHREAD_ONCE_INIT;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static struct dirent64 *entries;
static size_t count;
static int ready;
static const char *target;
typedef struct Stream {DIR *dir; size_t index; struct dirent64 item; struct Stream *next;} Stream;
static Stream *streams;
static void init(void) {
 next64=dlsym(RTLD_NEXT,"readdir64"); next32=dlsym(RTLD_NEXT,"readdir");
 close_real=dlsym(RTLD_NEXT,"closedir"); rewind_real=dlsym(RTLD_NEXT,"rewinddir");
 seek_real=dlsym(RTLD_NEXT,"seekdir"); tell_real=dlsym(RTLD_NEXT,"telldir");
 target=getenv("MOMANIP_IMMUTABLE_READDIR");
}
static Stream *find(DIR *dir) {for(Stream *s=streams;s;s=s->next) if(s->dir==dir)return s;return NULL;}
static int matches(DIR *dir) {
 if(!target || !*target)return 0;
 char path[64],value[PATH_MAX];snprintf(path,sizeof(path),"/proc/self/fd/%d",dirfd(dir));
 ssize_t n=readlink(path,value,sizeof(value)-1);if(n<0)return 0;value[n]=0;
 return !strcmp(value,target);
}
/* Called with lock held. Never cache an incomplete directory or read error. */
static Stream *create(DIR *dir) {
 if(!matches(dir))return NULL;
 long initial=tell_real(dir);
 if(!ready) {
  long original=tell_real(dir);size_t cap=0,n=0;struct dirent64 *data=NULL,*item;
  rewind_real(dir);
  for(;;) {
   errno=0;item=next64(dir);if(!item)break;
   if(n==cap) {size_t nc=cap?cap*2:256;void *v=realloc(data,nc*sizeof(*data));
    if(!v){free(data);seek_real(dir,original);return NULL;}data=v;cap=nc;}
   if(item->d_reclen>sizeof(*item)){free(data);seek_real(dir,original);return NULL;}
   memset(&data[n],0,sizeof(*data));memcpy(&data[n++],item,item->d_reclen);
  }
  int failed=errno;seek_real(dir,original);
  if(failed){free(data);return NULL;}
  entries=data;count=n;ready=1;
  fprintf(stderr,"MOMANIP_READDIR_METADATA_CACHE entries=%zu path=%s\n",count,target);
 }
 Stream *s=calloc(1,sizeof(*s));if(!s)return NULL;
 if(initial!=0) {
  size_t i=0;for(;i<count;i++)if(entries[i].d_off==initial)break;
  if(i==count){free(s);return NULL;}s->index=i+1;
 }
 s->dir=dir;s->next=streams;streams=s;return s;
}
struct dirent64 *readdir64(DIR *dir) {
 pthread_once(&once,init);if(!target)return next64(dir);
 pthread_mutex_lock(&lock);Stream *s=find(dir);if(!s)s=create(dir);
 if(!s){pthread_mutex_unlock(&lock);return next64(dir);}
 struct dirent64 *result=NULL;
 if(s->index<count){s->item=entries[s->index++];result=&s->item;}
 else errno=0;
 pthread_mutex_unlock(&lock);return result;
}
struct dirent *readdir(DIR *dir) {
 pthread_once(&once,init);if(!target)return next32(dir);
 return (struct dirent*)readdir64(dir);
}
int closedir(DIR *dir) {
 pthread_once(&once,init);pthread_mutex_lock(&lock);
 Stream **p=&streams;while(*p && (*p)->dir!=dir)p=&(*p)->next;
 if(*p){Stream *s=*p;*p=s->next;free(s);}pthread_mutex_unlock(&lock);return close_real(dir);
}
void rewinddir(DIR *dir) {
 pthread_once(&once,init);pthread_mutex_lock(&lock);Stream *s=find(dir);
 if(s){s->index=0;}
 pthread_mutex_unlock(&lock);rewind_real(dir);
}
long telldir(DIR *dir) {
 pthread_once(&once,init);pthread_mutex_lock(&lock);Stream *s=find(dir);
 long pos=s?(s->index?(long)entries[s->index-1].d_off:0):-1;
 pthread_mutex_unlock(&lock);return s?pos:tell_real(dir);
}
void seekdir(DIR *dir,long pos) {
 pthread_once(&once,init);pthread_mutex_lock(&lock);Stream *s=find(dir);
 if(s){if(pos==0)s->index=0;else for(size_t i=0;i<count;i++)if(entries[i].d_off==pos){s->index=i+1;break;}}
 pthread_mutex_unlock(&lock);seek_real(dir,pos);
}

const char *momanip_readdir_cache_target(void) {
 pthread_once(&once,init);return target;
}
