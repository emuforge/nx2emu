#version 460
layout(push_constant) uniform Value { uvec4 value; };
layout(location = 0) out uvec4 colour;
void main() { colour = value; }
