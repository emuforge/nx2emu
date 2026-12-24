#version 460
layout(push_constant) uniform Value { ivec4 value; };
layout(location = 0) out ivec4 colour;
void main() { colour = value; }
