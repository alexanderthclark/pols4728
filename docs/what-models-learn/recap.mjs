import {C,clamp,ease,lerp,num,m,text,line,rect,circle,arrow,group} from './shared.mjs';

const mitchell={label:'Mitchell · Key Ideas in Machine Learning',url:'https://www.cs.cmu.edu/~tom/mlbook/keyIdeas.pdf'};
const tabicl={label:'TabICL documentation',url:'https://tabicl.readthedocs.io/en/latest/'};
const autogluon={label:'AutoGluon documentation',url:'https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html'};
const dml={label:'Chernozhukov et al. · Double/debiased machine learning',url:'https://www.nber.org/papers/w23564'};

export const lossSample=Object.freeze([1,1,1,5]);
export const squaredLoss=a=>lossSample.reduce((s,y)=>s+(y-a)**2,0)/lossSample.length;
export const absoluteLoss=a=>lossSample.reduce((s,y)=>s+Math.abs(y-a),0)/lossSample.length;
export const bearRows=Object.freeze([[0,0],[0,1],[1,0],[1,1]].map(([B,A])=>Object.freeze({B,A,BA:B*A,p:1/(1+Math.exp(-(-1+2*Number(B===A))))})));
// Means of the instructor's paired 12-seed experiment; these are fixed results,
// not browser-generated model fits. The README records the design and settings.
export const bearAuc=Object.freeze([
  {name:'Oracle',short:'Oracle',raw:.730,product:.730},
  {name:'Random forest',short:'Forest',raw:.525,product:.644},
  {name:'TabICLv2',short:'TabICLv2',raw:.695,product:.728},
  {name:'AutoGluon',short:'AutoGluon',raw:.693,product:.723}
]);
export const signal=x=>.5+.19*Math.sin(2*Math.PI*x);
const xs=[.06,.18,.3,.43,.57,.7,.82,.94];
const noise=[.11,-.12,.14,-.12,.13,-.14,.1,-.09];
export const noiseSample=Object.freeze(xs.map((x,i)=>Object.freeze({x,y:signal(x)+noise[i]})));
export function interpolatingRule(x){
  if(x<=xs[0])return signal(x)+noise[0];
  if(x>=xs.at(-1))return signal(x)+noise.at(-1);
  const j=xs.findIndex(v=>v>=x),q=(x-xs[j-1])/(xs[j]-xs[j-1]);
  return signal(x)+lerp(noise[j-1],noise[j],q);
}
const curve=(fn,x0,y0,w,h,xmax=1,ymax=1)=>`<path d="${Array.from({length:121},(_,i)=>{const x=i*xmax/120;return `${i?'L':'M'}${x0+x/xmax*w},${y0+h-fn(x)/ymax*h}`;}).join(' ')}" fill="none" stroke="${C.blue}" stroke-width="3"/>`;

function lossDrawing(t,{mobile,width}){
  const q=ease(t),out=[];
  const panels=mobile?[{x:48,y:40,w:334,h:112,title:'Squared loss',fn:squaredLoss,target:2,color:C.blue},{x:48,y:238,w:334,h:112,title:'Absolute loss',fn:absoluteLoss,target:1,color:C.rust}]:[{x:48,y:90,w:275,h:270,title:'Squared loss',fn:squaredLoss,target:2,color:C.blue},{x:405,y:90,w:275,h:270,title:'Absolute loss',fn:absoluteLoss,target:1,color:C.rust}];
  for(const p of panels){
    out.push(text(p.title,p.x+p.w/2,p.y-12,mobile?21:24,p.color));
    out.push(line(p.x,p.y+p.h,p.x+p.w,p.y+p.h,C.rule),line(p.x,p.y,p.x,p.y+p.h,C.rule));
    out.push(curve(p.fn,p.x,p.y,p.w,p.h,5,13).replace(`stroke="${C.blue}"`,`stroke="${p.color}"`));
    for(const x of [0,1,2,3,4,5])out.push(text(x,p.x+x/5*p.w,p.y+p.h+22,mobile?17:19,C.muted));
    const a=lerp(4.5,p.target,q),cx=p.x+a/5*p.w,cy=p.y+p.h-p.fn(a)/13*p.h;
    out.push(line(cx,cy,cx,p.y+p.h,p.color,1.5,'stroke-dasharray="4 5"'),circle(cx,cy,6,p.color));
    out.push(m(`a=${num(a)}`,cx,Math.max(p.y+15,cy-26),116,42,mobile?21:23,p.color));
  }
  if(!mobile)out.push(text('Prediction',width/2,423,22,C.muted),text('loss',20,80,19,C.muted,'start'));
  return out.join('');
}
function fitDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?46:65,y0=mobile?58:68,w=width-x0-30,h=height-y0-74;
  const out=[line(x0,y0+h,x0+w,y0+h,C.rule),line(x0,y0,x0,y0+h,C.rule),text('Outcome',x0,y0-25,21,C.ink,'start'),text('Predictor',x0+w/2,y0+h+43,21,C.muted)];
  for(const v of [0,.5,1])out.push(text(v,x0-14,y0+h-v*h+6,18,C.muted,'end'));
  out.push(curve(signal,x0,y0,w,h).replace(`stroke="${C.blue}"`,`stroke="${C.muted}" stroke-dasharray="7 6"`));
  const f=x=>lerp(signal(x),interpolatingRule(x),q);
  out.push(curve(f,x0,y0,w,h));
  noiseSample.forEach(({x,y})=>{const px=x0+x*w,py=y0+h-y*h;out.push(line(px,py,px,y0+h-f(x)*h,C.rust,2),circle(px,py,5,C.paper,`stroke="${C.ink}" stroke-width="2"`));});
  out.push(line(x0+10,y0+12,x0+43,y0+12,C.muted,2,'stroke-dasharray="7 6"'),text('Generating mean',x0+53,y0+19,mobile?18:20,C.muted,'start'));
  out.push(text(q>.98?'Training residuals: zero':'Fitting the sample',x0+w/2,y0+h+70,mobile?19:22,C.blue));
  return out.join('');
}
function bearDrawing(t,{mobile,width,height}){
  const q=ease(t),left=mobile?38:90,right=width-(mobile?28:65),span=right-left;
  const bX=left+span*.06,aX=left+span*.29,baX=lerp(aX,left+span*.53,q),pX=lerp(left+span*.62,left+span*.83,q);
  const header=mobile?54:66,rowH=mobile?66:72,top=header+48;
  let out=m('B',bX,header,50,45,25)+m('A',aX,header,50,45,25)+group(m('BA',baX,header,70,45,25,C.rust),q)+m('\\Pr(Y=1)',pX,header,mobile?110:145,45,mobile?22:25);
  out+=line(left-7,header+25,right,header+25,C.rule);
  bearRows.forEach((r,i)=>{
    const y=top+i*rowH;
    out+=text(r.B,bX,y,24)+text(r.A,aX,y,24)+group(text(r.BA,baX,y,24,C.rust),q)+text(r.p.toFixed(3),pX,y,24,r.B===r.A?C.blue:C.muted);
  });
  out+=line(left-7,top+3*rowH+20,right,top+3*rowH+20,C.rule);
  out+=text('The same four cases',width/2,height-13,mobile?20:23,C.muted);
  return out;
}
function aucDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?130:240,x1=width-38,w=x1-x0,top=mobile?66:85,gap=mobile?73:79,base=top+3*gap+43;
  const X=v=>x0+(v-.5)/.25*w;
  let out=circle(mobile?31:92,18,5,C.paper,`stroke="${C.muted}" stroke-width="2"`)+text('Without interaction',mobile?44:105,24,mobile?17:19,C.muted,'start');
  out+=circle(mobile?252:425,18,5,C.blue)+text('With interaction',mobile?265:438,24,mobile?17:19,C.blue,'start');
  out+=line(x0,base,x1,base,C.rule);
  for(const v of [.5,.6,.7,.75])out+=line(X(v),base,X(v),base+5,C.rule)+text(v.toFixed(2),X(v),base+26,mobile?17:19,C.muted);
  bearAuc.forEach((r,i)=>{
    const y=top+i*gap,v=lerp(r.raw,r.product,q);
    out+=text(mobile?r.short:r.name,x0-18,y+6,mobile?19:23,C.ink,'end');
    out+=line(X(r.raw),y,X(v),y,C.blue,3)+circle(X(r.raw),y,6,C.paper,`stroke="${C.muted}" stroke-width="2"`)+circle(X(v),y,4.2,C.blue);
    out+=text(`${r.raw.toFixed(3)} → ${v.toFixed(3)}`,x0+w/2,y+27,mobile?19:21,C.muted);
  });
  return out;
}
export const residualToy=Object.freeze({d:[-1,-.5,.5,1],y:[-.7,-.5,.5,.7],md:[1.1,.8,.45,1.3],my:[.8,1.25,.9,1.6]});
export const residualSlope=residualToy.d.reduce((s,d,i)=>s+d*residualToy.y[i],0)/residualToy.d.reduce((s,d)=>s+d*d,0);
function dmlDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?54:75,y0=mobile?55:70,w=width-x0-35,h=height-y0-70;
  const X=v=>x0+(v+1.5)/4.5*w,Y=v=>y0+h-(v+1.5)/4.5*h;
  let out=line(x0,Y(0),x0+w,Y(0),C.rule)+line(X(0),y0,X(0),y0+h,C.rule);
  out+=text('Outcome',x0,y0-20,mobile?19:22,C.muted,'start')+text('Treatment',x0+w/2,height-9,mobile?19:22,C.muted);
  residualToy.d.forEach((d,i)=>{
    const y=residualToy.y[i],rawD=d+residualToy.md[i],rawY=y+residualToy.my[i];
    const dx=lerp(rawD,d,q),dy=lerp(rawY,y,q);
    out+=circle(X(rawD),Y(rawY),5,C.paper,`stroke="${C.light}" stroke-width="2"`);
    out+=line(X(rawD),Y(rawY),X(dx),Y(dy),C.light,2,'stroke-dasharray="4 4"');
    out+=circle(X(dx),Y(dy),6,C.blue);
  });
  out+=group(line(X(-1.25),Y(-1.25*residualSlope),X(1.25),Y(1.25*residualSlope),C.rust,3),q);
  out+=text(q>.99?'Residuals enter the final regression':'Subtract cross-fitted predictions',width/2,height-40,mobile?18:21,C.blue);
  return out;
}

export const recapChapter={
  id:'big-ideas',label:'Big ideas',title:'What did we ask the model to learn?',
  intro:'An objective defines success. A representation makes some patterns easier to learn. Neither choice disappears when the fitting procedure becomes more powerful.',
  scenes:[
    {id:'objective',title:'Choose the target',body:'The same observations can support different optimal predictions. Squared loss favors their mean; absolute loss favors a median. Choosing a loss is part of deciding what a good answer means.',formula:'a_{\\mathrm{squared}}=2,\\qquad a_{\\mathrm{absolute}}=1',detail:'Constructed sample: 1, 1, 1, 5. Both curves show average loss on these four observations, on the same vertical scale.',visual:'Two loss curves. Scrolling moves a candidate prediction toward the mean of 2 under squared loss and the median of 1 under absolute loss.',sources:[mitchell],draw:lossDrawing},
    {id:'fitting-noise',title:'Training success is evidence about the sample',body:'An increasingly flexible rule can pass through every observed outcome. Its training residuals vanish, including the noise. Generalization asks how the rule performs on new observations from the population we care about.',formula:'\\widehat f(x_i)=y_i\\;\\nRightarrow\\;\\widehat f(x)=\\mathbb E[Y\\mid X=x]',detail:'Constructed illustration: eight outcomes around a known generating mean. The blue curve interpolates the sample; the dashed curve is the generating mean.',visual:'The fitted curve bends toward each of eight observations while the generating mean stays fixed. Vertical training residuals shrink to zero.',sources:[mitchell],draw:fitDrawing},
    {id:'interaction',title:'A hint can change what is easy to learn',body:'In the simulated bear example, survival is more likely when bear type and response match. Appending their product makes the interaction explicit. It adds a coordinate without adding information.',formula:'\\mathbf 1[B=A]=1-B-A+2BA',detail:'B = 1 for brown, 0 for black. A = 1 for lying down, 0 for fighting. This is a synthetic classification problem.',visual:'Four original bear-type and response combinations remain fixed while a product column is constructed beside them. Conditional survival probabilities do not change.',draw:bearDrawing},
    {id:'auc',title:'Better coordinates help sophisticated learners',body:'TabICLv2 is a tabular foundation model: pretrained weights use labeled rows as context. AutoGluon automates fitting, selection, and ensembling of candidate models. Both improve when we supply the interaction. Automation still leaves choices about the target and representation.',detail:'Mean test AUC; axis detail 0.50–0.75. Twelve paired datasets: 256 training rows, 2,000 test rows, ten noise features. AutoGluon: medium preset, 30-second CPU budget, no TFM candidates. The oracle already knows the probabilities; stochastic outcomes keep its AUC below one.',visual:'Paired dot plots show unchanged oracle AUC 0.730, forest 0.525 to 0.644, TabICLv2 0.695 to 0.728, and AutoGluon 0.693 to 0.723. Hollow circles mark the original features and filled circles the added interaction.',sources:[tabicl,autogluon],draw:aucDrawing},
    {id:'dml',title:'Prediction can serve another estimation goal',body:'In partially linear DML, ML predicts the outcome and treatment from covariates. We subtract those predictions and estimate one coefficient from the residuals. The nuisance predictions and the final research target have different jobs.',formula:'\\widehat\\theta=\\frac{\\sum_i\\widetilde D_i\\widetilde Y_i}{\\sum_i\\widetilde D_i^2}',detail:'The geometry is constructed. Both nuisance fits exclude the observation’s fold. Orthogonality reduces first-order sensitivity to nuisance errors; identification and sufficient estimation accuracy remain necessary.',visual:'Four observed points move by subtracting their outcome and treatment predictions. The final residual points enter a scalar regression through the origin.',sources:[dml],draw:dmlDrawing}
  ]
};
