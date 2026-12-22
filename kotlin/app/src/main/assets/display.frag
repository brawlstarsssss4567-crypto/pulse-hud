#version 300 es
precision highp float;
uniform highp sampler2D image;
uniform vec2 displaySize,offset;
uniform float split;
uniform highp sampler2D raw;
out vec4 color;
void main(){

  vec2 uv=gl_FragCoord.xy/displaySize;
  vec3 c=uv.x<split?texture(raw,uv-offset/vec2(textureSize(raw,0))).rgb:texture(image,uv).rgb;
  color=vec4(abs(uv.x-split)*displaySize.x<1.6?vec3(1.,.55,.25):c,1.);
}
