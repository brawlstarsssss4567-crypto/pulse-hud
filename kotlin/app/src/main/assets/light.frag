#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D lr, vectors;
uniform bool denoise;
layout(location=0) out vec4 result;
// NETWORK
float net(vec4 x){
    float y=x.z;
    y+=(0.017864583)*max(0.,dot(x,vec4(0.140228435,-0.622751355,0.375113010,0.271343321))+(-0.675559342));
    y+=(-0.013953116)*max(0.,dot(x,vec4(-0.267127305,0.363017082,0.250582486,-0.372307956))+(-0.365515023));
    y+=(0.054899558)*max(0.,dot(x,vec4(0.178888246,0.348436177,-0.781444550,0.270321250))+(0.214874834));
    y+=(0.061466016)*max(0.,dot(x,vec4(0.215908080,0.890507400,-0.789301991,-0.591394842))+(0.213758335));
    y+=(0.010772261)*max(0.,dot(x,vec4(-0.486102104,0.484302253,0.150149852,-0.186088473))+(-0.433904201));
    y+=(0.080418453)*max(0.,dot(x,vec4(-1.179740667,0.515977800,-0.072119780,-0.422361463))+(-0.092741527));
    y+=(0.037004180)*max(0.,dot(x,vec4(0.016728193,0.164100319,-0.675092340,-0.178087726))+(0.619635344));
    y+=(0.010934725)*max(0.,dot(x,vec4(-0.684797466,-0.574475050,0.120479144,0.413149655))+(-0.281813502));
    y+=(-0.056158330)*max(0.,dot(x,vec4(0.146938428,-0.428520054,0.440701246,-0.351987243))+(0.434971929));
    y+=(0.000000000)*max(0.,dot(x,vec4(-0.116186120,-0.992172956,-0.526809037,-0.107676685))+(-0.057804398));
    y+=(0.017768465)*max(0.,dot(x,vec4(0.036542285,0.720021248,-0.811034858,-0.244508997))+(-0.231527627));
    y+=(0.014456308)*max(0.,dot(x,vec4(-0.103992797,-0.124768168,-0.218533799,-0.413559318))+(0.593727112));
    return clamp(y,0.,1.);
}
// END
void main(){
    ivec2 at=ivec2(gl_FragCoord.xy);
    vec4 c=texelFetch(lr,at,0), g=texelFetch(vectors,at,0);
    float v=g.z;
    if(denoise){
        float sum=0., total=0.;
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
            ivec2 q=clamp(at+ivec2(x,y),ivec2(0),textureSize(lr,0)-1);
            vec4 t=texelFetch(vectors,q,0);
            float dz=abs(texelFetch(lr,q,0).a-c.a);
            float w=exp2(-32.*dz-90.*dot(t.xy-g.xy,t.xy-g.xy));
            sum+=t.z*w;
            total+=w;
        }
        vec4 features=vec4(v,sum/total,g.w,total/9.);
#ifdef CAPTURE
        result=features;
        return;
#endif
        v=net(features);
    }
#ifdef VISIBILITY
    result=vec4(v);
#else
    vec3 linear=c.rgb*c.rgb;
    result=vec4(sqrt(linear*(.26+.74*v)),c.a);
#endif
}
