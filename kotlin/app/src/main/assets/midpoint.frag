#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D earlier, later, backward, forwardMap;
uniform vec2 displaySize,jitter;
out vec4 color;
vec2 flow(highp sampler2D field,vec2 uv){
    ivec2 extent=textureSize(field,0);
    ivec2 at=clamp(ivec2(uv*vec2(extent)-jitter),ivec2(0),extent-1);
    vec4 m=round(texelFetch(field,at,0)*255.);
    return (m.rg*256.+m.ba-32768.)/65536.;
}
void main(){
    vec2 uv=gl_FragCoord.xy/displaySize;
    vec2 f=flow(forwardMap,uv), b=flow(backward,uv);
    vec2 p=uv-.5*f, q=uv-.5*b;
    vec4 a=texture(earlier,p), c=texture(later,q);
    float error=length((f+b)*displaySize);
    float choose=.5;
    if(abs(a.a-c.a)>.04 || error>1.5){
        float e0=length((f+flow(backward,p+f))*displaySize);
        float e1=length((b+flow(forwardMap,q+b))*displaySize);
        choose=abs(e0-e1)>.75 ? step(e1,e0) : step(a.a,c.a);
    }
    color=vec4(mix(a.rgb,c.rgb,choose),1.);
}
