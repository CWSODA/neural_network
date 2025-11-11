#version 330 core

uniform vec2 a_pos;

void main(){
    gl_Position = vec4(a_pos, 0.0, 1.0);

    gl_PointSize = 1.0;
}