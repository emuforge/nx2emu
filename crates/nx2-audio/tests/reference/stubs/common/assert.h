#pragma once
#include "common/logging.h"
#define ASSERT(x) ((void)0)
#define ASSERT_MSG(...) ((void)0)
#define DEBUG_ASSERT(x) ((void)0)
#define UNREACHABLE() __builtin_unreachable()
#define UNIMPLEMENTED() ((void)0)
#define UNIMPLEMENTED_MSG(...) ((void)0)
