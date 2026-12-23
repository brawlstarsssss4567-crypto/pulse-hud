#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D lr, vectors, history;
uniform vec2 jitter;
uniform bool reuse, eclipse;
#ifdef LIVE_RGB
uniform float detail;
#endif
layout(location=0) out vec4 result;
#ifdef CAPTURE
layout(location=1) out vec4 edge;
layout(location=2) out vec4 crisp;
layout(location=3) out vec4 previous;
#endif
float luma(vec3 x){return dot(x,vec3(.25,.5,.25));}
vec4 readLR(ivec2 p){return texelFetch(lr,clamp(p,ivec2(0),textureSize(lr,0)-1),0);}
vec3 mixNet(vec4 x, vec4 y){
    vec3 outMix=vec3(-0.131219372,0.513088524,0.389063805);
    outMix+=vec3(0.210914239,-0.404509813,-1.039674044)*max(0.,dot(x,vec4(-0.959071517,-14.811294556,3.015271902,-21.860109329))+dot(y,vec4(6.013391972,-1.365868330,9.938030243,-20.462623596))+(0.626039684));
    outMix+=vec3(-0.141021982,-2.150508881,0.909107924)*max(0.,dot(x,vec4(-10.572297096,23.724794388,-58.293510437,-49.453022003))+dot(y,vec4(-9.467587471,-1.529674292,2.724372149,23.739719391))+(4.849464417));
    outMix+=vec3(0.653119624,0.044332694,1.221330881)*max(0.,dot(x,vec4(-0.043903794,-56.129402161,12.224757195,-8.665749550))+dot(y,vec4(2.820651293,0.304395407,19.954912186,-15.562327385))+(-0.060768425));
    outMix+=vec3(-0.613796055,-0.593837857,0.143772870)*max(0.,dot(x,vec4(4.223507881,-79.518257141,1.821432352,18.106515884))+dot(y,vec4(-6.903357506,0.175592959,-10.584353447,-5.171173573))+(2.381336927));
    outMix+=vec3(-0.396276593,0.973966897,0.140265346)*max(0.,dot(x,vec4(-8.927525520,0.079206236,50.490058899,17.125259399))+dot(y,vec4(-0.540227234,0.185108304,5.307456493,-11.392307281))+(0.463232279));
    outMix+=vec3(-0.486298889,-0.964876175,-0.204262093)*max(0.,dot(x,vec4(-3.931373835,-46.421199799,-27.648691177,6.726325512))+dot(y,vec4(6.059765339,0.576038241,-18.897623062,24.387151718))+(-1.226914406));
    outMix+=vec3(0.088974692,-0.473744541,0.095522068)*max(0.,dot(x,vec4(-3.178234816,1.082534313,42.127113342,-18.608600616))+dot(y,vec4(-5.524869919,1.171663761,18.067619324,9.659837723))+(0.625977516));
    outMix+=vec3(0.450877905,2.670976400,-1.511015892)*max(0.,dot(x,vec4(-8.318610191,-95.085311890,25.101531982,-16.962812424))+dot(y,vec4(-6.444138527,-1.137558460,-66.400520325,15.612763405))+(3.442884445));
    outMix+=vec3(0.792588532,-0.411913365,-0.683394194)*max(0.,dot(x,vec4(-1.174127340,-30.423381805,14.049826622,0.009809349))+dot(y,vec4(0.815156877,0.748395801,26.094547272,-15.732449532))+(-0.633254886));
    outMix+=vec3(-0.473376155,1.424538255,0.639354467)*max(0.,dot(x,vec4(-2.577033997,-56.019706726,6.480004787,14.471834183))+dot(y,vec4(5.604400158,-0.085420102,9.815264702,-11.820926666))+(-0.772780776));
    outMix+=vec3(-0.184557319,-0.419910580,0.907650232)*max(0.,dot(x,vec4(0.616558790,24.204172134,6.831653595,24.626329422))+dot(y,vec4(-1.130585074,-1.641000628,5.551023006,-32.777549744))+(1.746510506));
    outMix+=vec3(0.165132284,0.678807497,-0.403426230)*max(0.,dot(x,vec4(2.546244383,2.802919149,13.478329659,10.317898750))+dot(y,vec4(-6.408687115,-0.115478508,11.941314697,-36.499057770))+(2.650862217));
    return clamp(outMix,vec3(-.5,-.7,0.),vec3(1.,1.,.88));
}
void main(){
    vec2 sz=vec2(textureSize(lr,0));
    vec2 uv=gl_FragCoord.xy/(2.*sz);
    vec2 at=uv*sz-jitter;
    ivec2 center=clamp(ivec2(floor(at)),ivec2(0),ivec2(sz)-1);
    vec4 c=readLR(center);
    vec4 mv=texelFetch(vectors,center,0);
    vec3 base=texture(lr,at/sz).rgb;
    vec3 lo=c.rgb, hi=c.rgb, sum=vec3(0.), guided=vec3(0.);
    float total=0.;
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        ivec2 q=center+ivec2(x,y);
        vec4 v=readLR(q);
        vec2 d=(vec2(q)+.5)-at;
        float w=exp2(-2.8*dot(d,d)-36.*abs(v.a-c.a));
        guided+=w*v.rgb;total+=w;
        lo=min(lo,v.rgb);hi=max(hi,v.rgb);sum+=v.rgb;
    }
    guided/=max(total,.0001);
    vec3 sharp=clamp(base+.7*(base-sum/9.),lo,hi);
    vec2 oldUV=uv+(round(mv.rg*255.)*256.+round(mv.ba*255.)-32768.)/65536.;
    vec4 old=texture(history,oldUV);
    // Depth rejection and local clipping suppress history on disocclusions.
    bool valid=reuse && any(greaterThan(mv,vec4(0.))) && all(greaterThan(oldUV,vec2(0.))) && all(lessThan(oldUV,vec2(1.)))
        && abs(old.a-c.a)<.048;
    vec3 hist=valid ? clamp(old.rgb,lo,hi) : base;
    float contrast=luma(hi-lo);
#ifdef CAPTURE
    result=vec4(base,contrast);
    edge=vec4(guided,valid?1.:0.);
    crisp=vec4(sharp,0.);
    previous=vec4(hist,0.);
#else
    // A stationary star field has a different spectrum from the moving
    // spheres and grid. Keep clipping and the same disocclusion checks.
    if(eclipse && valid && c.a<.001 && old.a<.001){
        vec3 sky=mix(base,hist,.64)+.18*(sharp-base);
        result=vec4(clamp(sky,lo,hi),c.a);
        return;
    }
    vec3 a=guided-base,b=sharp-base,h=hist-base;
    vec4 x=vec4(contrast,luma(abs(a)),luma(abs(b)),luma(abs(h)));
    vec4 y=vec4(luma(base),valid?1.:0.,luma(abs(a-h)),luma(abs(b-h)));
    vec3 k=mixNet(x,y);
    vec3 pred=base+k.x*a+k.y*b+k.z*h;
#ifdef LIVE_RGB
    pred=base+detail*(pred-base);
#endif
    result=vec4(clamp(pred,lo,hi),c.a);
#endif
}
