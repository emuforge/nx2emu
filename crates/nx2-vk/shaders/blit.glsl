// The colour of a pixel of a blit, from places in the source with 32 bits behind the point.
layout(push_constant) uniform Blit {
    ivec2 to;         // The first pixel, also when it is cut off.
    ivec2 last;       // The last texel of the source.
    uvec2 start_low;  // Where the first pixel is taken from.
    ivec2 start_high;
    uvec2 step_low;   // From one pixel to the next.
    ivec2 step_high;
    uint is_linear;
};
layout(set = 0, binding = 0) uniform SOURCE source;
layout(location = 0) out TEXEL colour;

TEXEL texel(ivec2 at) {
    return texelFetch(source, ivec3(clamp(at, ivec2(0), last), 0), 0);
}

void main() {
    uvec2 pixel = uvec2(ivec2(gl_FragCoord.xy) - to);
    uvec2 high, low, carry;
    umulExtended(pixel, step_low, high, low);
    high += pixel * uvec2(step_high);
    low = uaddCarry(low, start_low, carry);
    ivec2 at = ivec2(high + uvec2(start_high) + carry);
#ifdef FILTERED
    if (is_linear != 0) {
        vec2 part = vec2(low) / 4294967296.0;
        vec4 above = mix(texel(at), texel(at + ivec2(1, 0)), part.x);
        vec4 below = mix(texel(at + ivec2(0, 1)), texel(at + ivec2(1, 1)), part.x);
        colour = mix(above, below, part.y);
        return;
    }
#endif
    colour = texel(at);
}
