// PULSE Mobile SR. All resources belong to the caller's WebGL2 context.
const PulseGPU = (() => {
  const vertex = `#version 300 es
  void main(){
    vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(2.*p-1.,0.,1.);
  }`;
  function program(gl, fs) {
    const p = gl.createProgram();
    function attach(type, src) {
      const shader=gl.createShader(type);
      gl.shaderSource(shader,src);
      gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p,shader);
      gl.deleteShader(shader);
    }
    attach(gl.VERTEX_SHADER,vertex);
    attach(gl.FRAGMENT_SHADER,fs);
    gl.linkProgram(p);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    return p;
  }
  function target(gl,w,h,count=1) {
    const fbo=gl.createFramebuffer(), tex=[], attachments=[];
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
    for(let i=0;i<count;i++){
      const t=gl.createTexture();
      tex.push(t);
      gl.bindTexture(gl.TEXTURE_2D,t);
      gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,w,h);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);
      attachments.push(gl.COLOR_ATTACHMENT0+i);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,attachments[i],gl.TEXTURE_2D,t,0);
    }
    gl.drawBuffers(attachments);
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) throw Error('Framebuffer unavailable');
    return {fbo,tex,w,h,dispose(){tex.forEach(t=>gl.deleteTexture(t));gl.deleteFramebuffer(fbo)}};
  }
  function draw(gl,p,out,uniforms={},textures={}) {
    gl.bindFramebuffer(gl.FRAMEBUFFER,out ? out.fbo : null);
    gl.viewport(0,0,out ? out.w : gl.drawingBufferWidth,out ? out.h : gl.drawingBufferHeight);
    gl.useProgram(p);
    for(const [name,v] of Object.entries(uniforms)){
      const u=gl.getUniformLocation(p,name);
      if(Array.isArray(v)) gl.uniform2fv(u,v);
      else if(typeof v==='boolean') gl.uniform1i(u,Number(v));
      else gl.uniform1f(u,v);
    }
    let i=0;
    for(const [name,tex] of Object.entries(textures)){
      gl.activeTexture(gl.TEXTURE0+i);
      gl.bindTexture(gl.TEXTURE_2D,tex);
      gl.uniform1i(gl.getUniformLocation(p,name),i++);
    }
    gl.drawArrays(gl.TRIANGLES,0,3);
  }
  const features = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D lr, vectors, history;
uniform vec2 jitter;
uniform bool reuse;
layout(location=0) out vec4 result;
#ifdef CAPTURE
layout(location=1) out vec4 edge;
layout(location=2) out vec4 crisp;
layout(location=3) out vec4 previous;
#endif
float luma(vec3 x){return dot(x,vec3(.25,.5,.25));}
vec4 readLR(ivec2 p){return texelFetch(lr,clamp(p,ivec2(0),textureSize(lr,0)-1),0);}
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
    vec3 a=guided-base,b=sharp-base,h=hist-base;
    vec4 x=vec4(contrast,luma(abs(a)),luma(abs(b)),luma(abs(h)));
    vec4 y=vec4(luma(base),valid?1.:0.,luma(abs(a-h)),luma(abs(b-h)));
    vec3 k=mixNet(x,y);
    vec3 pred=base+k.x*a+k.y*b+k.z*h;
    result=vec4(clamp(pred,lo,hi),c.a);
#endif
}`;
  function resolve(gl,network){
    if(!network) return program(gl,features.replace('#version 300 es','#version 300 es\n#define CAPTURE'));
    return program(gl,features.replace('void main()',network+'\nvoid main()'));
  }
  const phases=[[-.1875,-.1875],[.1875,.1875],[.1875,-.1875],[-.1875,.1875]];
  return {program,target,draw,resolve,phases};
})();

// Renderer adapter. Caller owns the current textures; the resolved texture
// remains valid up to the next resolve. Use an isolated fullscreen pass.
class PulseMobileSR {
  constructor(gl,width,height) {
    if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||
       width>960||height>540||Math.max(width,height)*2>gl.getParameter(gl.MAX_TEXTURE_SIZE))
      throw RangeError('Unsupported Mobile SR extent');
    this.gl=gl;
    this.program=PulseGPU.resolve(gl,pulseWeights);
    this.buffers=[];
    try {
      for(let i=0;i<2;i++) this.buffers.push(PulseGPU.target(gl,width*2,height*2));
    } catch(e) {this.dispose();throw e}
    this.reset();
  }
  reset() {this.frame=0;this.last=null;this.historyEligible=false}
  get jitter(){return PulseGPU.phases[this.frame%4]}
  resolve(colorDepth,motion,stamp,allowHistory=true) {
    if(!this.program || !colorDepth || !motion || !Number.isFinite(stamp))
      throw Error('Invalid Mobile SR frame');
    const reuse=allowHistory&&this.last!==null&&stamp>this.last&&stamp-this.last<100;
    this.historyEligible=reuse;
    const dest=this.buffers[this.frame%2];
    PulseGPU.draw(this.gl,this.program,dest,{jitter:this.jitter,reuse},
      {lr:colorDepth,vectors:motion,history:this.buffers[1-this.frame%2].tex[0]});
    this.last=stamp;
    this.frame++;
    return dest.tex[0];
  }
  dispose(){
    this.buffers.forEach(b=>b.dispose());
    this.buffers=[];
    this.gl.deleteProgram(this.program);
    this.program=null;
  }
}
