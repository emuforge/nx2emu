#version 460
layout(push_constant) uniform Value { vec4 value; };
layout(location = 0) out vec4 colour;
void main() { colour = value; }
