// Paint once per resolution. Only the two composited layers move.
window.paintCorona = function(canvas) {
 const c=canvas.getContext('2d');
 canvas.width=900;canvas.height=720;
 let seed=903;
 const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
 const pi=Math.PI;
 c.translate(484,356);
 const glow=(x,y,r,colors)=>{
   const g=c.createRadialGradient(x,y,0,x,y,r);
   colors.forEach(([at,col])=>g.addColorStop(at,col));
   c.fillStyle=g;c.fillRect(x-r,y-r,2*r,2*r);
 };
 glow(0,0,490,[[0,'#ffb254'],[.392,'#ff791f'],[.46,'#ff4811'],[.6,'#ad2a0a9c'],[1,'#69162000']]);
 c.globalCompositeOperation='lighter';
 for(let i=0;i<1300;i++){
   const x=random()*900-480,y=random()*720-360;
   c.fillStyle='rgba(255,182,117,'+random()*.7+')';
   c.fillRect(x,y,random()*2.9,random()*2.5);
 }
 for(let i=0;i<12000;i++){
   const t=random()*pi*2, x=Math.cos(t),y=Math.sin(t);
   const length=8+Math.pow(random(),5)*127*(.6+.25*Math.sin(t*7)+.15*Math.sin(t*15));
   c.strokeStyle='rgba(255,91,21,'+random()*.13+')';
   c.beginPath();c.moveTo(187*x,187*y);
   c.quadraticCurveTo((204+length*.55)*x+y*11,(204+length*.55)*y-x*11,(196+length)*x,(196+length)*y);c.stroke();
 }
 function orbit(front){
   c.save();c.rotate(-.43);
   for(let i=0;i<165;i++){
    const r=230+Math.pow(random(),1.7)*230;
    c.lineWidth=random()*2+.4;
    c.strokeStyle='rgba(255,134,45,'+(.03+random()*.33*(460-r)/230)+')';
    c.beginPath();c.ellipse(0,0,r,r*.224+random()*6,0,front?0:pi,front?pi:2*pi);c.stroke();
   }
   for(let i=0;i<2050;i++){
     let t=random()*pi+(front?0:pi),r=random()*190+232;
     c.fillStyle='rgba(255,195,104,'+random()*.98+')';
     c.fillRect(r*Math.cos(t),r*.23*Math.sin(t)+random()*20-10,random()*4,random()*2);
   }
   c.restore();
 }
 orbit(false);
 c.globalCompositeOperation='source-over';
 c.beginPath();c.arc(0,0,194,0,2*pi);c.fillStyle='#100c10';c.fill();
 c.save();c.clip();
 glow(26,42,241,[[0,'#08080c'],[.58,'#100d10'],[.8,'#43150c'],[.95,'#d33908'],[1,'#ffc554']]);
 for(let i=0;i<55000;i++){
   c.fillStyle='rgba(0,0,0,'+random()*.4+')';
   c.fillRect(random()*400-200,random()*400-200,random()*4,random()*3);
 }
 c.restore();c.globalCompositeOperation='lighter';
 for(let i=0;i<5;i++){
   c.lineWidth=1+i*3;c.strokeStyle=['#fff5b8','#ffce6d','#fc73187a','#eb3d113d','#ff671226'][i];
   c.beginPath();c.arc(0,0,193,0,pi*2);c.stroke();
 }
 orbit(true);
 for(const [x,y] of [[-164,-101],[158,112],[-225,119],[227,-83]]){
   glow(x,y,74,[[0,'white'],[.1,'#ffdd9c'],[.4,'#ff6c2266'],[1,'#ff441100']]);
 }
};
