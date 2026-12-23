#version 300 es
precision highp float;
precision highp int;
uniform vec2 size, jitter;
uniform float time, prior, seed;
uniform bool rays, eclipse, occlusion;
uniform bool interpolate;
layout(location=0) out vec4 surface;
#ifdef PLANE
vec4 guide,geometry,forwardGuide;
#else
layout(location=1) out vec4 guide;
layout(location=2) out vec4 geometry;
layout(location=3) out vec4 forwardGuide;
#endif
float hash(float n){return fract(sin(n*15.19+seed*3.743)*2347.45);}
vec3 ball(int i,float t){
    float k=float(i);
    if(eclipse){
        float a=k*1.256637+t*.36;
        return vec3(1.29*cos(a),.52*sin(a)+.21*cos(a)-.11,.48-.23*sin(a));
    }
    float x=(k-2.)*.88+.32*sin(t*(.7+hash(k+1.))+k+seed);
    float y=.52*sin(2.42*k+seed+.6*t);
    return vec3(x,y,.44+.16*cos(k*2.+t*.4));
}
float radius(int i){
    if(eclipse) return .085+.038*float(i);
    return .26+.2*hash(10.+float(i));
}
float noise(vec2 p){
    vec2 i=floor(p),f=fract(p);
    f=f*f*(3.-2.*f);
    float a=dot(i,vec2(1.,57.));
    return mix(mix(hash(a),hash(a+1.),f.x),mix(hash(a+57.),hash(a+58.),f.x),f.y);
}
vec3 corona(vec2 p){
    vec2 z=p-vec2(0.,.11);
    float r=length(z), a=atan(z.y,z.x+.00001);
    float d=r-.457;
    vec3 tint=mix(vec3(.12,.48,1.),vec3(1.,.207,.034),smoothstep(-.84,.65,sin(a+.91)));
    vec3 c=vec3(.002,.003,.014);
    float dust=noise(p*3.)*.52+noise(p*6.)*.29+noise(p*19.)*.19;
    c+=tint*.06*dust;
    vec2 cell=p*93.;
    float star=hash(dot(floor(cell),vec2(53.,131.)));
    c+=vec3(.78,.89,1.)*step(.966,star)*exp(-17.*dot(fract(cell)-.5,fract(cell)-.5))*(star-.95)*12.;
    float flare=noise(vec2(32.*a,r*12.))*.44+noise(vec2(100.*a,r*31.))*.23;
    c+=tint*(.27+flare)*exp(-max(0.,d)*5.7);
    c=mix(vec3(.001,.002,.009)+tint*.09*exp(min(0.,d)*15.),c,smoothstep(-.003,0.,d));
    c+=(tint+.18)*(exp(-abs(d)*38.)+1.4*exp(-abs(d)*240.));
    vec2 ring=vec2(p.x,(p.y-.16*p.x+.015)*4.);
    float orbit=abs(length(ring)-1.26);
    if(d>0. || ring.y<0.)c+=tint*(.7*exp(-orbit*112.)+.14*exp(-orbit*14.));
    float glint=length(z-vec2(.356,.285));
    c+=vec3(1.,.63,.32)*.0015/(.00052+glint*glint);
    return c;
}
vec3 sky(vec3 d){
    float band=pow(max(0.,1.-abs(d.y-.42)),12.);
    return vec3(.022,.056,.105)+vec3(.18,.32,.5)*max(d.y,0.)+band*vec3(.5,.79,1.);
}
vec3 floorColor(vec2 p){
    if(eclipse)return corona(p);
    vec2 g=abs(fract(p*vec2(4.,4.)+.41)-.5);
    float grid=smoothstep(.472,.496,max(g.x,g.y));
    float line=smoothstep(.47,.49,abs(fract(p.x*1.7+p.y*.89+seed)-.5));
    float tile=mod(floor(4.*p.x+.41)+floor(4.*p.y+.41),2.);
    return mix(vec3(.015,.032,.066)+tile*vec3(.02,.037,.05),
        vec3(.07,.38,.53),grid)+vec3(.21,.11,.015)*line;
}
// Return the nearest positive intersection along a secondary ray.
float trace(vec3 o,vec3 d,int skip,out int id){
    float best=20.; id=-1;
    for(int i=0;i<5;i++){
        if(i==skip) continue;
        vec3 v=o-ball(i,time);
        float b=dot(v,d), r=radius(i), det=b*b-dot(v,v)+r*r;
        if(det>0.){
            float h=-b-sqrt(det);
            if(h>.001 && h<best){best=h;id=i;}
        }
    }
    return best;
}
// Neural visibility · fitted by mobile/penumbra.py
float coverage(float d,float r){
    float m=min(1.,r*r);
    if(d>=1.+r)return 0.;
    if(d<=abs(1.-r))return m;
    float t=(1.+r-d)/min(1.,r)-1., q=min(r,1./r);
    float y=-0.105395930;
    y+=(0.428888246)*max(0.,t+(0.00000)*q+(1.20000));
    y+=(-0.000378867)*max(0.,t+(0.30000)*q+(0.90000));
    y+=(-0.077862216)*max(0.,t+(0.60000)*q+(0.72000));
    y+=(0.131569596)*max(0.,t+(0.10000)*q+(0.56000));
    y+=(0.153446953)*max(0.,t+(-0.40000)*q+(0.45000));
    y+=(0.055736705)*max(0.,t+(-0.70000)*q+(0.15000));
    y+=(-0.099296785)*max(0.,t+(-0.60000)*q+(-0.15000));
    y+=(-0.049981472)*max(0.,t+(-0.20000)*q+(-0.45000));
    y+=(0.037711965)*max(0.,t+(0.00000)*q+(-0.66000));
    y+=(-0.176484142)*max(0.,t+(0.00000)*q+(-0.80000));
    y+=(-0.172330222)*max(0.,t+(0.00000)*q+(-0.94000));
    y+=(-0.024151040)*max(0.,t+(0.00000)*q+(0.04000));
    return m*clamp(y,0.,1.);
}
// End visibility
uniform bool softLight;
float softShadow(vec3 o, vec3 l, int skip){
    float vis=1.;
    for(int j=0;j<5;j++){
        if(j==skip) continue;
        vec3 v=ball(j,time)-o;
        float z=dot(v,l);
        if(z<=0.)continue;
        float spread=max(.001,z*.21);
        vis*=1.-coverage(length(v-z*l)/spread,radius(j)/spread);
    }
    return vis;
}

// Cosine-weighted ambient visibility. A projected solid-angle estimate
// accompanies the stochastic samples as a low-variance feature.
#ifndef SAMPLES
#define SAMPLES 6
#endif
vec2 ambient(vec3 p,vec3 n,int id){
    float bound=0.;
    for(int j=0;j<5;j++){
        if(j==id)continue;
        vec3 v=ball(j,time)-p;
        float ds=max(dot(v,v),.0001);
        bound+=max(0.,dot(n,v)*inversesqrt(ds))*min(1.,radius(j)*radius(j)/ds);
    }
    vec3 tangent=normalize(cross(n,abs(n.z)<.95?vec3(0,0,1):vec3(1,0,0)));
    vec3 side=cross(n,tangent);
    float visible=0.;
    vec2 pixel=gl_FragCoord.xy;
    float phase=fract(52.982*fract(dot(pixel,vec2(.06711056,.00583715))+.39*time));
    float shift=fract(37.15*fract(dot(pixel,vec2(.01321,.07431))+.77*time));
    for(int k=0;k<SAMPLES;k++){
        float f=(float(k)+shift)/float(SAMPLES);
        float a=6.2831853*(phase+.61803399*float(k));
        vec3 ray=n*sqrt(1.-f)+sqrt(f)*(cos(a)*tangent+sin(a)*side);
        int hit;
        trace(p+.002*n,ray,id,hit);
        visible+=hit<0 ? 1. : 0.;
    }
    return vec2(visible/float(SAMPLES),max(0.,1.-bound));
}
vec4 packMotion(vec2 m){
    vec2 bits=round(m*65536.)+32768.;
    return all(lessThan(abs(m),vec2(.499))) ?
        vec4(floor(bits/256.),mod(bits,256.))/255. : vec4(0.);
}
void main(){
    vec2 extent=vec2(2.*size.x/size.y,2.);
    vec2 xy=((gl_FragCoord.xy+jitter)/size-.5)*extent;
    vec3 n=vec3(0,0,1), p=vec3(xy,0);
    int id=-1;
    for(int i=0;i<5;i++){
        vec3 c=ball(i,time);
        vec2 delta=xy-c.xy;
        float r=radius(i), z=r*r-dot(delta,delta);
        if(z>0. && c.z+sqrt(z)>p.z){
            p.z=c.z+sqrt(z); n=normalize(p-c); id=i;
        }
    }
    vec2 motion=vec2(0);
    vec3 base=floorColor(xy);
    if(id>=0){
        motion=(ball(id,prior).xy-ball(id,time).xy)/extent;
        base=mix(vec3(.04,.65,.92),vec3(1.,.28,.055),hash(float(id)+19.));
        if(eclipse) base=mix(vec3(.035,.107,.24),vec3(.63,.159,.048),float(id%2));
        else base*=.7+.3*smoothstep(.43,.48,abs(fract((n.x+n.y)*5.)-.5));
    }
    vec3 light=normalize(vec3(-.72,.68,1.));
    float diffuse=max(0.,dot(n,light));
    vec3 color=base*(.22+.78*diffuse);
    if(eclipse && id<0)color=base;
    vec2 ao=vec2(1.);
    if(rays){
        int hit;
        if(occlusion)ao=ambient(p,n,id);
        if(softLight){color*=mix(.28,1.,softShadow(p+.002*n,light,id));}else{
        float shadow=trace(p+.002*n,light,id,hit);
        if(hit>=0 && shadow<10.) color*=.28;
        }
        if(id>=0){
            vec3 d=reflect(vec3(0,0,-1),n);
            float dist=trace(p+.002*n,d,id,hit);
            vec3 env=eclipse?corona(d.xy*1.1):sky(d);
            float floorT=d.z<-.001 ? -p.z/d.z : 100.;
            if(floorT<dist) env=floorColor(p.xy+d.xy*floorT);
            else if(hit>=0) env=mix(vec3(.04,.65,.92),vec3(1.,.28,.055),hash(float(hit)+19.));
            color=mix(color,env,.22+.62*pow(1.-n.z,3.));
        }
    }
    color+=vec3(.8,.92,1.)*pow(max(0.,dot(n,normalize(light+vec3(0,0,1)))),48.)*step(.01,p.z);
    if(eclipse && id>=0)color+=vec3(.34,.61,1.)*pow(1.-n.z,3.);
    geometry=vec4(n.xy*.5+.5,ao);
    surface=vec4(sqrt(clamp(color,0.,1.)),p.z*.8);
    // Two 16-bit biased components. All-zero means invalid displacement.
    guide=packMotion(motion);
    if(interpolate){
        vec2 delta=vec2(0.);
        float nearest=0.;
        for(int i=0;i<5;i++){
            vec3 c=ball(i,prior);
            vec2 v=xy-c.xy;
            float z=radius(i)*radius(i)-dot(v,v);
            if(z>0. && c.z+sqrt(z)>nearest){
                nearest=c.z+sqrt(z);
                delta=(ball(i,time).xy-c.xy)/extent;
            }
        }
        forwardGuide=packMotion(delta);
    }
#ifdef PLANE
#if PLANE == 1
    surface=guide;
#elif PLANE == 2
    surface=geometry;
#elif PLANE == 3
    surface=forwardGuide;
#endif
#endif
}
