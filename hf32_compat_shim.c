#define _GNU_SOURCE

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

/*
 * CANN 8.2/PTA 7.1 asks the runtime to set the optional HF32 compile
 * option during NPU initialization.  The board firmware currently returns
 * ACL_ERROR_RT_FEATURE_NOT_SUPPORT for that option, while ordinary ACL
 * device initialization succeeds.  Keep this shim opt-in and forward every
 * other compile option unchanged.
 */

typedef int aclError;
typedef int aclCompileOpt;

enum { ACL_ALLOW_HF32_VALUE = 14 };

typedef aclError (*acl_set_compileopt_fn)(aclCompileOpt, const char *);

typedef void *(*dlsym_fn)(void *, const char *);

static dlsym_fn resolve_dlsym(void)
{
    static dlsym_fn fn = 0;
    if (fn == 0) {
        fn = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    }
    return fn;
}

static void *real_dlsym(void *handle, const char *symbol)
{
    dlsym_fn fn = resolve_dlsym();
    return fn == 0 ? 0 : fn(handle, symbol);
}

aclError aclSetCompileopt(aclCompileOpt option, const char *value)
{
    FILE *log = fopen("/tmp/hf32_compat_shim.log", "a");
    if (log != 0) {
        fprintf(log, "aclSetCompileopt option=%d value=%s\\n", option,
                value == 0 ? "<null>" : value);
        fclose(log);
    }
    if (option == ACL_ALLOW_HF32_VALUE) {
        return 0;
    }

    acl_set_compileopt_fn real_fn =
        (acl_set_compileopt_fn)real_dlsym(RTLD_NEXT, "aclSetCompileopt");
    return real_fn == 0 ? -1 : real_fn(option, value);
}

void *dlsym(void *handle, const char *symbol)
{
    if (symbol != 0 && strcmp(symbol, "aclSetCompileopt") == 0) {
        return (void *)&aclSetCompileopt;
    }
    return real_dlsym(handle, symbol);
}
