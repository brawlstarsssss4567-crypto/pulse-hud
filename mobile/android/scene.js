// Orthographic ray tracer. Coordinates and motion are bottom-left normalized UV.
// Attachment 0: display RGB + normalized depth. Attachment 1: packed backward UV.
const pulseScene = `#version 300 es
precision highp float;
uniform vec2 size, jitter;
uniform float time, prior, seed;
uniform bool rays;
layout(location=0) out vec4 surface;
layout(location=1) out vec4 guide;
float hash(float n){return fract(sin(n*15.19+seed*3.743)*2347.45);}
vec3 ball(int i,float t){
    float k=float(i);
    float x=(k-2.)*.88+.32*sin(t*(.7+hash(k+1.))+k+seed);
    float y=.52*sin(2.42*k+seed+.6*t);
    return vec3(x,y,.44+.16*cos(k*2.+t*.4));
}
float radius(int i){return .26+.2*hash(10.+float(i));}
vec3 sky(vec3 d){
    float band=pow(max(0.,1.-abs(d.y-.42)),12.);
    return vec3(.022,.056,.105)+vec3(.18,.32,.5)*max(d.y,0.)+band*vec3(.5,.79,1.);
}
vec3 floorColor(vec2 p){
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
        base*=.7+.3*smoothstep(.43,.48,abs(fract((n.x+n.y)*5.)-.5));
    }
    vec3 light=normalize(vec3(-.72,.68,1.));
    float diffuse=max(0.,dot(n,light));
    vec3 color=base*(.22+.78*diffuse);
    if(rays){
        int hit;
        if(softLight){color*=mix(.28,1.,softShadow(p+.002*n,light,id));}else{
        float shadow=trace(p+.002*n,light,id,hit);
        if(hit>=0 && shadow<10.) color*=.28;
        }
        if(id>=0){
            vec3 d=reflect(vec3(0,0,-1),n);
            float dist=trace(p+.002*n,d,id,hit);
            vec3 env=sky(d);
            float floorT=d.z<-.001 ? -p.z/d.z : 100.;
            if(floorT<dist) env=floorColor(p.xy+d.xy*floorT);
            else if(hit>=0) env=mix(vec3(.04,.65,.92),vec3(1.,.28,.055),hash(float(hit)+19.));
            color=mix(color,env,.22+.62*pow(1.-n.z,3.));
        }
    }
    color+=vec3(.8,.92,1.)*pow(max(0.,dot(n,normalize(light+vec3(0,0,1)))),48.)*step(.01,p.z);
    surface=vec4(sqrt(clamp(color,0.,1.)),p.z*.8);
    // Two 16-bit biased components. All-zero means invalid displacement.
    vec2 bits=round(motion*65536.)+32768.;
    guide=all(lessThan(abs(motion),vec2(.499))) ?
        vec4(floor(bits/256.),mod(bits,256.))/255. : vec4(0.);
}`;
