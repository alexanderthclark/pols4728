import {C,clamp,lerp,ease,num,m,text,line,rect,circle,arrow,group,axes} from './shared.mjs';

const TOY={label:'Elhage et al. (2022)',url:'https://transformer-circuits.pub/2022/toy_model/index.html'};
const BRICKEN={label:'Bricken et al. (2023)',url:'https://transformer-circuits.pub/2023/monosemantic-features/'};
const CUNNINGHAM={label:'Cunningham et al. (ICLR 2024)',url:'https://arxiv.org/abs/2309.08600'};
const LEASK={label:'Leask et al. (ICLR 2025)',url:'https://arxiv.org/abs/2502.04878'};

// Exact constructions, not estimated language-model features or fitted SAEs.
export const DIRECTIONS=Object.freeze([[1,0],[-.5,Math.sqrt(3)/2],[-.5,-Math.sqrt(3)/2]].map(Object.freeze));
export const encode=z=>DIRECTIONS.reduce((h,d,j)=>[h[0]+z[j]*d[0],h[1]+z[j]*d[1]],[0,0]);
export const simpleDecode=h=>DIRECTIONS.map(d=>Math.max(0,d[0]*h[0]+d[1]*h[1]));
// Independent binary features, each active with probability p. Compare the
// triangle's fixed ReLU decoder with keeping two coordinates and dropping z_3.
export const superpositionRisk=p=>({triangle:1.5*p*p*(1+p),keepTwo:p});
export const reconstructionLoss=(h,z)=>{const r=encode(z);return (h[0]-r[0])**2+(h[1]-r[1])**2;};
export const TOY_CODE=Object.freeze([.6,0,.8]);
export const TOY_RESIDUAL=Object.freeze([.15,.1]);
export const TOY_RECONSTRUCTION=Object.freeze(encode(TOY_CODE));
export const TOY_ACTIVATION=Object.freeze(TOY_RECONSTRUCTION.map((x,i)=>x+TOY_RESIDUAL[i]));
export const ONE_FEATURE_CODE=Object.freeze([0,0,Math.max(0,TOY_ACTIVATION[0]*DIRECTIONS[2][0]+TOY_ACTIVATION[1]*DIRECTIONS[2][1])]);
export function sparsityTradeoff(lambda){
  return [TOY_CODE,ONE_FEATURE_CODE].map(z=>{const reconstruction=reconstructionLoss(TOY_ACTIVATION,z),sparsity=lambda*z.reduce((a,b)=>a+Math.abs(b),0);return {reconstruction,sparsity,total:reconstruction+sparsity};});
}
const names=['Taxation','Health','Defense'];
const colors=[C.blue,C.teal,C.purple];
const point=(v,cx,cy,r)=>[cx+r*v[0],cy-r*v[1]];
const vectorTex=v=>`(${v.map(x=>num(x)).join(',\\;')})`;
function directionField(ctx,{cx=ctx.width/2,cy=ctx.mobile?175:215,r=ctx.mobile?100:132,labels=true,opacity=1}={}){
  let s=axes(cx,cy,r+18)+circle(cx,cy,3,C.ink);
  DIRECTIONS.forEach((d,j)=>{
    const p=point(d,cx,cy,r);
    s+=group(arrow(cx,cy,...p,colors[j],2.5,j===2?'stroke-dasharray="6 4"':''),opacity);
    if(labels){
      if(j===0)s+=text(names[j],p[0]+10,p[1]+6,ctx.mobile?20:22,colors[j],'start');
      else s+=text(names[j],p[0]-8,p[1]+(j===1?-15:30),ctx.mobile?20:22,colors[j],'middle');
    }
  });
  return s;
}
function rotatedDirections(t,ctx){
  const q=ease(t),a=q*Math.PI/5,cx=ctx.width/2,cy=ctx.mobile?185:225,r=ctx.mobile?112:145;
  const d1=[Math.cos(a),Math.sin(a)],d2=[-Math.sin(a),Math.cos(a)];
  let s=axes(cx,cy,r+22);
  s+=m('h_1',cx+r+23,cy+23,60,36,23,C.muted)+m('h_2',cx+23,cy-r-20,60,36,23,C.muted);
  [d1,d2].forEach((d,j)=>{
    for(let k=1;k<=6;k++){const p=point(d.map(x=>x*k/7),cx,cy,r);s+=circle(...p,4,colors[j]);}
    const p=point(d,cx,cy,r);s+=arrow(cx,cy,...p,colors[j],3);
    const label=point(d,cx,cy,r+33);s+=text(names[j],label[0],label[1]+(j===0?7:-5),ctx.mobile?20:23,colors[j]);
  });
  const p=point(d1,cx,cy,r);
  s+=line(p[0],p[1],p[0],cy,C.blue,1.5,'stroke-dasharray="4 4"')+line(p[0],p[1],cx,p[1],C.blue,1.5,'stroke-dasharray="4 4"');
  s+=m(String.raw`d_1=${vectorTex(d1)}^\top`,cx,ctx.height-34,ctx.width-30,48,ctx.mobile?23:28,C.blue);
  return s;
}
function threeDirections(t,ctx){
  const q=ease(t),cx=ctx.width/2,cy=ctx.mobile?165:205,r=ctx.mobile?100:135;
  let s=axes(cx,cy,r+20)+circle(cx,cy,3,C.ink);
  const angles=[lerp(Math.PI/5,0,q),lerp(Math.PI/5+Math.PI/2,2*Math.PI/3,q),4*Math.PI/3];
  angles.forEach((a,j)=>{
    const factor=j===2?q:1,d=[Math.cos(a)*factor,Math.sin(a)*factor],p=point(d,cx,cy,r);
    if(factor>.01)s+=arrow(cx,cy,...p,colors[j],3,j===2?'stroke-dasharray="7 4"':'');
    if(j===0)s+=text(names[j],p[0]+11,p[1]+7,ctx.mobile?20:22,colors[j],'start');
    else s+=group(text(names[j],p[0]-8,p[1]+(j===1?-17:31),ctx.mobile?20:22,colors[j]),j===2?q:1);
  });
  const yy=ctx.height-40;
  s+=text('2 coordinates',ctx.width*.28,yy,ctx.mobile?20:23,C.muted)+text('3 feature directions',ctx.width*.68,yy,ctx.mobile?20:23,C.ink);
  return s;
}
function recoverSparse(t,ctx){
  const a=.8*ease(clamp(t/.48)),clip=ease(clamp((t-.48)/.52));
  const z=[0,a,0],h=encode(z),raw=DIRECTIONS.map(d=>d[0]*h[0]+d[1]*h[1]);
  const filtered=raw.map(v=>lerp(v,Math.max(0,v),clip));
  const cx=ctx.width/2,cy=ctx.mobile?135:180,r=ctx.mobile?85:125;
  let s=directionField(ctx,{cx,cy,r});
  const p=point(h,cx,cy,r);s+=circle(...p,7,C.paper,`stroke="${C.ink}" stroke-width="2.5"`)+m('h',p[0]+23,p[1]+20,42,36,25);
  s+=m(String.raw`D^\top h=${vectorTex(raw)}^\top`,cx,ctx.mobile?288:365,ctx.width-16,46,ctx.mobile?22:28,C.muted);
  const clippingLabel=clip===1?String.raw`\operatorname{ReLU}(D^\top h)=${vectorTex(filtered)}^\top`:String.raw`\text{clipping: }${vectorTex(filtered)}^\top`;
  s+=m(clippingLabel,cx,ctx.mobile?350:425,ctx.width-10,50,ctx.mobile?20:27,C.teal);
  return s;
}
function denseCollision(t,ctx){
  const q=ease(t),r=ctx.mobile?128:178,ox=ctx.width/2-r*.5,oy=ctx.mobile?235:285;
  const p1=[ox+r,oy],p2=[p1[0]-.5*r*q,p1[1]-Math.sqrt(3)/2*r*q],p3=[p2[0]-.5*r*q,p2[1]+Math.sqrt(3)/2*r*q];
  let s=axes(ox,oy,ctx.mobile?44:62);
  s+=arrow(ox,oy,...p1,C.blue,3)+text('Taxation',(ox+p1[0])/2,oy+34,ctx.mobile?20:23,C.blue);
  if(q>.001){
    s+=arrow(...p1,...p2,C.teal,3)+arrow(...p2,...p3,C.purple,3,'stroke-dasharray="7 4"');
  }
  s+=text('Health',p1[0]+18,oy-r*.47,ctx.mobile?20:23,C.teal,'start');
  s+=text('Defense',ox-13,oy-r*.47,ctx.mobile?20:23,C.purple,'end');
  if(1-q>.008)s+=arrow(ox,oy-8,p3[0],p3[1]-8,C.ink,4);
  s+=circle(...p3,6,C.paper,`stroke="${C.ink}" stroke-width="2.5"`);
  s+=m(String.raw`z=${vectorTex([1,q,q])}^\top`,ctx.width/2,ctx.mobile?52:62,ctx.width-20,48,ctx.mobile?25:30);
  s+=m(String.raw`h=${vectorTex(encode([1,q,q]))}^\top`,ctx.width/2,ctx.height-46,ctx.width-20,46,ctx.mobile?27:31,C.ink);
  return s;
}
function interference(t,ctx){
  const q=ease(t),z=[.4*q,.8,.2*q],decoded=simpleDecode(encode(z));
  const w=ctx.width,xs=[w*.22,w*.5,w*.78],base=ctx.mobile?280:330,scale=ctx.mobile?180:225,bw=ctx.mobile?42:58;
  let s=line(w*.1,base,w*.9,base,C.rule,1.5);
  [0,.4,.8].forEach(v=>{const yy=base-scale*v;s+=text(num(v),w*.085,yy+6,18,C.muted,'end');if(v)s+=line(w*.1,yy,w*.9,yy,C.light,1);});
  xs.forEach((x,j)=>{
    s+=rect(x-bw/2,base-scale*z[j],bw,scale*z[j],C.paper,colors[j],0,'stroke-width="2"');
    s+=rect(x-bw/2+7,base-scale*decoded[j],bw-14,scale*decoded[j],colors[j]);
    s+=text(names[j],x,base+32,ctx.mobile?19:23,colors[j]);
    s+=m(String.raw`${num(z[j])}\;/\;${num(decoded[j])}`,x,base-scale*.93,ctx.mobile?112:150,40,ctx.mobile?22:26);
  });
  s+=text('Supplied / decoded',w/2,ctx.mobile?48:57,ctx.mobile?21:25,C.muted);
  s+=text('Outline: supplied code · Fill: decoded code',w/2,ctx.height-28,ctx.mobile?18:21,C.muted);
  return s;
}

function sparseAdvantage(t,ctx){
  const p=lerp(1,.05,ease(t)),risk=superpositionRisk(p),w=ctx.width;
  const left=ctx.mobile?49:70,top=ctx.mobile?100:105,plotW=w-left-(ctx.mobile?28:35),plotH=ctx.mobile?185:245;
  const X=v=>left+v*plotW,Y=v=>top+plotH-v/3*plotH;
  let s=m(String.raw`p=${num(p)}`,w/2,27,180,44,29);
  const legends=ctx.mobile?[[28,'Three in two',C.blue,''],[237,'Keep two',C.rust,'stroke-dasharray="6 4"']]:[[120,'Three in two',C.blue,''],[430,'Keep two',C.rust,'stroke-dasharray="6 4"']];
  legends.forEach(([x,label,color,dash])=>s+=line(x,65,x+29,65,color,3,dash)+text(label,x+38,72,ctx.mobile?19:23,color,'start'));
  [0,1,2,3].forEach(v=>{
    s+=line(left,Y(v),left+plotW,Y(v),v?C.light:C.rule,v?1:1.5);
    s+=text(v,left-13,Y(v)+6,ctx.mobile?17:20,C.muted,'end');
  });
  s+=line(left,top,left,Y(0),C.rule,1.5);
  [0,.5,1].forEach(v=>s+=line(X(v),Y(0),X(v),Y(0)+5,C.rule)+text(v,X(v),Y(0)+24,ctx.mobile?17:20,C.muted));
  for(const [key,color,dash] of [['triangle',C.blue,''],['keepTwo',C.rust,'stroke-dasharray="6 4"']]){
    const path=Array.from({length:101},(_,i)=>`${i?'L':'M'}${X(i/100)},${Y(superpositionRisk(i/100)[key])}`).join(' ');
    s+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="3" ${dash}/>`;
  }
  s+=line(X(p),top,X(p),Y(0),C.rule,1.5,'stroke-dasharray="3 4"');
  s+=circle(X(p),Y(risk.triangle),6,C.blue);
  s+=rect(X(p)-5,Y(risk.keepTwo)-5,10,10,C.paper,C.rust,0,'stroke-width="2.5"');
  s+=text('Activation probability p',w/2,Y(0)+51,ctx.mobile?19:22,C.muted);
  const valueY=ctx.mobile?369:438;
  s+=text(`Three in two: ${num(risk.triangle,5)}`,ctx.mobile?23:107,valueY,ctx.mobile?18:23,C.blue,'start');
  s+=text(`Keep two: ${num(risk.keepTwo,4)}`,ctx.mobile?239:430,valueY,ctx.mobile?18:23,C.rust,'start');
  s+=text('Expected squared recovery error',w/2,ctx.height-7,ctx.mobile?17:21,C.muted);
  return s;
}

export const representationChapter={
  id:'representations',label:'Representations',title:'More features than coordinates',
  intro:'A representation can make a concept easy to use without assigning it to a single neuron. Sparse activity creates another possibility: several features can share a smaller space.',
  scenes:[
    {id:'directions-not-neurons',title:'A feature can be a direction',body:'Rotate the two feature directions while keeping the coordinate axes fixed. Taxation still has one direction, but its signal now changes both coordinates. A concept need not line up with an individual neuron.',formula:String.raw`h=z_1d_1+z_2d_2`,detail:'Constructed geometry. Two distributed features in two dimensions do not, by themselves, constitute superposition.',visual:'Two orthogonal feature directions rotate relative to fixed horizontal and vertical activation coordinates. Dotted projections show that one feature affects both coordinates.',sources:[TOY],draw:rotatedDirections},
    {id:'three-features-two-coordinates',title:'Three directions, two coordinates',body:'Superposition means representing more features than dimensions. Here three unit feature directions share two coordinates, forming an overcomplete dictionary. The directions are separated by 120 degrees, so each pair has inner product −1/2.',formula:String.raw`D=\begin{pmatrix}1&-1/2&-1/2\\0&\sqrt3/2&-\sqrt3/2\end{pmatrix}`,detail:'Taxation, health, and defense are illustrative labels chosen by construction. The two activation coordinates can be signed.',visual:'A third direction emerges below the horizontal axis while the first two settle into three equally spaced rays. The final diagram has three feature directions in a two-dimensional space.',sources:[TOY],draw:threeDirections},
    {id:'sparse-recovery',title:'Sparsity makes recovery possible',body:'Suppose the feature strengths are nonnegative and at most one is active. Project the activation onto each direction, then set negative projections to zero. This recovers the original sparse code exactly in our construction.',formula:String.raw`z=\operatorname{ReLU}(D^\top h),\qquad \|z\|_0\leq1`,detail:'Here the health feature has strength 0.8. Unit lengths and pairwise inner products of −1/2 make the simple decoder exact under this restriction.',visual:'A point moves along the health ray. Its projections are −0.4, 0.8, and −0.4; the two negative values are then clipped to zero.',sources:[TOY],draw:recoverSparse},
    {id:'dense-collision',title:'Arbitrary mixtures cannot be recovered',body:'Let all three features become active together. Their directions cancel. The resulting activation is identical to the activation when no feature is present. The restriction on the allowed codes was doing essential work.',formula:String.raw`D(1,1,1)^\top=D(0,0,0)^\top=0`,detail:'There is no contradiction with rank: exact recovery above was restricted to three rays, not all of three-dimensional space.',visual:'Three colored arrows form a closed triangle as the second and third strengths rise to one. The resultant activation contracts to the origin.',sources:[TOY],draw:denseCollision},
    {id:'interference',title:'Coactive features interfere',body:'The same simple decoder now receives a mixture of features. Cross-projections reduce the decoded health strength and erase the smaller components. Sparse activity limits this interference; it does not guarantee recovery of unrestricted mixtures.',formula:String.raw`\widehat z=\operatorname{ReLU}(D^\top Dz)`,detail:'Final supplied code: (0.4, 0.8, 0.2). This fixed decoder returns (0, 0.5, 0). These are exact values from the constructed dictionary.',visual:'Outlined bars show supplied feature strengths and filled bars show decoded strengths. As taxation and defense become coactive, decoded health falls from 0.8 to 0.5.',sources:[TOY],draw:interference},
    {id:'why-superposition',title:'When is interference worth accepting?',body:'Compare the triangle with keeping two features in separate coordinates and discarding the third. Let each feature independently equal 1 with probability p and 0 otherwise. As activity becomes sparse, the triangle’s rare interference costs less than always losing the third feature.',formula:String.raw`\mathbb E\|\widehat z-z\|_2^2=\begin{cases}\tfrac32p^2(1+p)&\text{three in two}\\p&\text{keep two}\end{cases}`,detail:'Two fixed representations and decoders, not a training run or a claim of global optimality. The triangle has zero error with at most one active feature, error 1/2 with two, and error 3 with all three. Lower loss can favor superposition.',visual:'Two expected recovery-error curves cross. As the activation probability falls from 1 to 0.05, three features in two coordinates goes from error 3 to 0.00394, while keeping only two goes from error 1 to 0.05.',sources:[TOY],draw:sparseAdvantage}
  ]
};

function frozenActivations(t,ctx){
  const q=ease(t),w=ctx.width,yy=ctx.mobile?73:95;
  const xs=ctx.mobile?[60,210,360]:[90,360,630];
  let s='';
  const labels=ctx.mobile?['Input','Model','Output']:['Text input','Frozen model','Prediction'];
  xs.forEach((x,j)=>{const bw=j===1?(ctx.mobile?126:170):(ctx.mobile?90:130);s+=rect(x-bw/2,yy-31,bw,62,C.paper,j===1?C.blue:C.rule,0,'stroke-width="1.7"')+text(labels[j],x,yy+7,ctx.mobile?20:24,j===1?C.blue:C.ink);});
  s+=arrow(xs[0]+(ctx.mobile?45:65),yy,xs[1]-(ctx.mobile?63:85)-8,yy,C.muted,2);
  s+=arrow(xs[1]+(ctx.mobile?63:85)+5,yy,xs[2]-(ctx.mobile?45:65)-8,yy,C.muted,2);
  s+=text('weights fixed',xs[1],yy-45,ctx.mobile?18:21,C.muted);
  const cx=w/2,cy=ctx.mobile?270:315,r=ctx.mobile?73:100;
  s+=arrow(cx,yy+32,cx,cy-r-24,C.blue,2.5)+m('h',cx+24,(yy+32+cy-r-24)/2,40,36,25,C.blue);
  s+=axes(cx,cy,r+14);
  for(let j=0;j<24;j++){
    const active=j%3,a=.18+.78*(Math.floor(j/3)/7),p=point(DIRECTIONS[active].map(v=>a*v),cx,cy,r);
    const p0=[cx,yy+36],u=clamp(q*1.35-j/24*.35);
    if(u>0)s+=circle(lerp(p0[0],p[0],u),lerp(p0[1],p[1],u),4,colors[active]);
  }
  s+=text('Activation dataset',cx,ctx.height-22,ctx.mobile?22:25);
  return s;
}
function codeCells(x,y,values,{cell=42,color=C.blue,vertical=true,progress=1}={}){
  let s='';values.forEach((v,j)=>{
    const xx=vertical?x:x+j*cell,yy=vertical?y+j*cell:y;
    s+=rect(xx-cell/2,yy-cell/2,cell-2,cell-2,C.paper,C.rule,0,'stroke-width="1.3"');
    if(v>0)s+=rect(xx-cell/2+4,yy-cell/2+4,(cell-10)*clamp(progress),cell-10,color,'none',0,'fill-opacity=".13"');
    s+=text(num(v*progress),xx-1,yy+7,22,v>0?color:C.muted);
  });return s;
}
function wideCode(t,ctx){
  const q=ease(t),p1=clamp(q*2),p2=clamp(q*2-1),w=ctx.width;
  if(ctx.mobile){
    let s=m(String.raw`h\in\mathbb R^2`,72,38,135,38,23)+codeCells(72,83,[.8,0],{cell:41,progress:1});
    s+=arrow(100,130,166,174,C.muted,2)+text('encode',108,180,18,C.muted);
    s+=m(String.raw`z\in\mathbb R^3`,w/2,154,150,38,23,C.blue)+codeCells(w/2-43,203,[.8,0,0],{cell:43,vertical:false,progress:p1});
    s+=arrow(255,230,310,309,C.muted,2)+text('decode',298,231,18,C.muted);
    s+=m(String.raw`\widehat h\in\mathbb R^2`,346,266,145,38,23)+codeCells(346,309,[.8,0],{cell:41,progress:p2});
    s+=text('A wider code, few active features',w/2,390,19,C.muted);return s;
  }
  const yy=210;let s=m(String.raw`h\in\mathbb R^2`,90,110,150,42,28)+codeCells(90,yy,[.8,0],{cell:58});
  s+=arrow(130,yy+27,295,yy+27,C.muted,2.5)+text('encoder',210,yy+5,22,C.muted);
  s+=m(String.raw`z\in\mathbb R^3`,360,110,170,42,28,C.blue)+codeCells(360,yy-29,[.8,0,0],{cell:58,progress:p1});
  s+=arrow(406,yy+27,585,yy+27,C.muted,2.5)+text('decoder',495,yy+5,22,C.muted);
  s+=m(String.raw`\widehat h\in\mathbb R^2`,630,110,170,42,28)+codeCells(630,yy,[.8,0],{cell:58,progress:p2});
  return s+text('A wider code, few active features',w/2,415,25,C.muted);
}
function reconstruct(t,ctx){
  const q=ease(t),a=clamp(q*2.3),b=clamp(q*2.3-1),c=clamp(q*3-2),r=ctx.mobile?173:240;
  const ox=ctx.mobile?152:250,oy=ctx.mobile?138:150;
  const p1=point([.6*a,0],ox,oy,r),current=[.6*a+.8*b*DIRECTIONS[2][0],.8*b*DIRECTIONS[2][1]],p2=point(current,ox,oy,r),target=point(TOY_ACTIVATION,ox,oy,r);
  let s=axes(ox,oy,ctx.mobile?70:100);
  if(a>.001)s+=arrow(ox,oy,...p1,C.blue,3);
  s+=m('0.6d_1',(ox+p1[0])/2,oy-23,120,38,ctx.mobile?24:27,C.blue);
  if(b>.001)s+=arrow(...p1,...p2,C.purple,3,'stroke-dasharray="7 4"');
  s+=m('0.8d_3',p1[0]+32,(p1[1]+p2[1])/2+12,120,38,ctx.mobile?24:27,C.purple);
  if(b>.001)s+=group(arrow(ox,oy,...p2,C.ink,2),.55);
  s+=circle(...p2,6,C.paper,`stroke="${C.ink}" stroke-width="2"`)+m(String.raw`\widehat h`,p2[0]-25,p2[1]+24,65,40,26);
  const end=[lerp(p2[0],target[0],c),lerp(p2[1],target[1],c)];
  if(c>.001)s+=arrow(...p2,...end,C.rust,3)+circle(...end,5,C.rust)+m('h',end[0]+20,end[1]-9,48,38,27,C.rust)+m('r',(p2[0]+end[0])/2+7,(p2[1]+end[1])/2+20,35,32,23,C.rust);
  s+=m(String.raw`\widehat h=${vectorTex(current)}^\top`,ctx.width/2,ctx.height-62,ctx.width-15,42,ctx.mobile?24:30);
  s+=m(String.raw`\|r\|_2^2=0.0325`,ctx.width/2,ctx.height-18,ctx.width-15,38,ctx.mobile?23:27,C.rust);
  return s;
}
function objective(t,ctx){
  const lambda=lerp(.05,.45,ease(t)),costs=sparsityTradeoff(lambda),w=ctx.width,left=ctx.mobile?45:95,plotW=ctx.mobile?310:520,scale=plotW/.8,ys=ctx.mobile?[150,258]:[175,300];
  let s=m(String.raw`\lambda=${num(lambda)}`,w/2,ctx.mobile?50:57,200,44,30,C.blue);
  costs.forEach((c,j)=>{
    const y=ys[j];s+=text(j===0?'Two active features':'One active feature',left,y-34,ctx.mobile?21:25,C.ink,'start');
    s+=rect(left,y-20,c.reconstruction*scale,35,C.paper,C.ink,0,'stroke-width="1.8"');
    s+=rect(left+c.reconstruction*scale,y-20,c.sparsity*scale,35,C.teal,'none',0,'fill-opacity=".75"');
    s+=line(left,y+15,left+plotW,y+15,C.rule,1);
    s+=text(num(c.total,3),left+c.total*scale+12,y+7,ctx.mobile?22:27,C.ink,'start');
  });
  const legendY=ctx.mobile?331:390;
  s+=rect(left,legendY-14,20,18,C.paper,C.ink,0,'stroke-width="1.5"')+text('Reconstruction',left+29,legendY+2,ctx.mobile?19:22,C.muted,'start');
  const lx=ctx.mobile?235:390;
  s+=rect(lx,legendY-14,20,18,C.teal,'none',0,'fill-opacity=".75"')+text('Sparsity',lx+29,legendY+2,ctx.mobile?19:22,C.muted,'start');
  const best=costs[0].total<costs[1].total?'Two-active code has lower loss':'One-active code has lower loss';
  s+=text(best,w/2,ctx.height-20,ctx.mobile?20:24,C.teal);
  return s;
}
function dictionaryAlternatives(t,ctx){
  const q=ease(t),a=25*Math.PI/180*q,cx=ctx.mobile?115:220,cy=ctx.mobile?185:230,r=ctx.mobile?180:280;
  const e1=[Math.cos(a),Math.sin(a)],e2=[Math.cos(a),-Math.sin(a)],coefficient=1/(2*Math.cos(a));
  let s=axes(cx,cy,ctx.mobile?75:110);
  s+=arrow(cx,cy,cx+r,cy,C.ink,3)+m('h=d_1',cx+r+30,cy,100,42,ctx.mobile?25:29);
  if(q>.001){
    const p1=point(e1,cx,cy,r),p2=point(e2,cx,cy,r);
    s+=group(arrow(cx,cy,...p1,C.teal,2.5)+arrow(cx,cy,...p2,C.purple,2.5,'stroke-dasharray="7 4"'),q);
    s+=m('e_1',p1[0]+15,p1[1]-20,60,38,25,C.teal)+m('e_2',p2[0]+15,p2[1]+29,60,38,25,C.purple);
    // The scaled arrows sum exactly to h at every intermediate angle.
    const half1=point(e1.map(v=>v*coefficient),cx,cy,r);
    s+=line(...half1,cx+r,cy,C.purple,1.5,'stroke-dasharray="4 4"');
  }
  s+=m(String.raw`h\approx${num(coefficient,3)}e_1+${num(coefficient,3)}e_2`,ctx.width/2,ctx.height-58,ctx.width-16,45,ctx.mobile?24:29);
  s+=m(String.raw`\|z_{\rm split}\|_1=${num(2*coefficient,3)}\quad\text{vs.}\quad1`,ctx.width/2,ctx.height-17,ctx.width-16,38,ctx.mobile?21:25,C.muted);
  return s;
}

export const saeChapter={
  id:'sparse-autoencoders',label:'Sparse autoencoders',title:'Learning a dictionary of features',
  intro:'In a real network, we do not know the useful directions. A sparse autoencoder learns a new representation of the network’s own activations.',
  scenes:[
    {id:'frozen-activation-data',title:'The activations become a new dataset',body:'Freeze the language model and collect activation vectors from one chosen layer across many inputs. The sparse autoencoder will learn from these vectors. It does not retrain the original language model.',formula:String.raw`\{h_1,\ldots,h_n\},\qquad h_i\in\mathbb R^d`,detail:'The moving points are a constructed illustration of activation collection, not measurements from a language model.',visual:'Inputs pass through a model whose weights stay fixed. Vectors branch from an internal layer into a two-dimensional activation dataset.',sources:[BRICKEN,CUNNINGHAM],draw:frozenActivations},
    {id:'wide-sparse-code',title:'A wider code can still be sparse',body:'The encoder maps an activation into a larger set of feature strengths. Only a few should be active for each input. The decoder combines their directions to reconstruct the original activation.',formula:String.raw`\begin{aligned}z&=\operatorname{ReLU}(W_{\rm enc}h+b_{\rm enc})\\\widehat h&=Dz+b_{\rm dec}\end{aligned}`,detail:'A constructed two-coordinate input is represented by a three-entry code with one active feature. The bottleneck is sparse activity, not necessarily code width.',visual:'A two-entry activation is encoded into three feature strengths, with only the first nonzero. The decoder reconstructs the original two-entry vector.',sources:[BRICKEN,CUNNINGHAM],draw:wideCode},
    {id:'sparse-reconstruction',title:'The decoder adds active directions',body:'Choose a code with two active features. Add their scaled directions to obtain the reconstruction. The remaining vector is the reconstruction residual. Training tries to make that residual small while keeping the code sparse.',formula:String.raw`h=0.6d_1+0.8d_3+r`,detail:'Constructed values: r=(0.15, 0.10), so its squared length is 0.0325. The code is specified by hand; no SAE has been fitted here.',visual:'A horizontal contribution of 0.6 times the taxation direction is followed by 0.8 times the defense direction. Their sum is the reconstruction; a short rust arrow reaches the observed activation.',sources:[CUNNINGHAM],draw:reconstruct},
    {id:'sae-objective',title:'Reconstruction and sparsity compete',body:'Increase the sparsity penalty for two candidate codes representing the same activation. The cheaper code changes. The training objective rewards accurate reconstruction and sparse activity; it does not directly reward the names we give the features.',formula:String.raw`\mathcal L=\|h-\widehat h\|_2^2+\lambda\|z\|_1,\qquad \|d_j\|_2=1`,detail:'This is an exact comparison of two fixed candidate codes, not a fitted regularization path. Normalized dictionary columns prevent arbitrary rescaling of codes and directions.',visual:'Two stacked loss bars separate fixed reconstruction loss from a sparsity penalty that grows with lambda. The two-active code starts cheaper; the one-active code ends cheaper.',sources:[BRICKEN,CUNNINGHAM],draw:objective},
    {id:'dictionary-is-a-model',title:'The dictionary is also a modeling choice',body:'SAEs can reveal useful structure without producing a unique, complete list of indivisible concepts. Changing dictionary size or training choices can change the features. A useful decomposition still needs interpretation and behavioral tests.',formula:String.raw`h\approx Dz`,detail:'These decompositions reconstruct one activation equally well; their full SAE losses differ. With unit directions, splitting raises the code’s L1 cost from 1 to about 1.103. Leask et al. provide empirical evidence of incomplete and non-atomic dictionaries.',visual:'One direction splits into two symmetric directions. Their weighted sum equals the same activation, but the displayed L1 cost rises above the original code’s cost of one.',sources:[LEASK],draw:dictionaryAlternatives}
  ]
};
