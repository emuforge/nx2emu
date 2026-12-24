#version 460
#extension GL_GOOGLE_include_directive : require
#define SOURCE sampler2DArray
#define TEXEL vec4
#define FILTERED
#include "blit.glsl"
