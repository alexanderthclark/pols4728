import {C,clamp,ease,lerp,num,m,text,line,rect,circle,arrow,group,axes} from './shared.mjs';

// These are exact classroom constructions, not measurements of fitted models.
export const optimizationSample=Object.freeze([[0,.1],[.25,.35],[.5,.45],[.75,.8],[1,1.1]].map(Object.freeze));
export const optimalSlope=optimizationSample.reduce((s,[x,y])=>s+x*y,0)/optimizationSample.reduce((s,[x])=>s+x*x,0);
export const optimizationLoss=theta=>optimizationSample.reduce((s,[x,y])=>s+(y-theta*x)**2,0)/optimizationSample.length;
export const bernoulliLogLoss=p=>-.7*Math.log(p)-.3*Math.log(1-p);
export const binaryEntropy=p=>-p*Math.log(p)-(1-p)*Math.log(1-p);
export const correlatedShap=rho=>({interventional:[.5,0],conditional:[.5-.25*rho,.25*rho]});
export const reluBottleneck=(x1,x2)=>({h1:Math.max(0,x1),h2:Math.max(0,x1-x2),output:Math.max(0,x1)-Math.max(0,x1-x2)});
export const minShap=(x1,x2)=>{const v1=x1-x1*x1/2,v2=x2-x2*x2/2,f=Math.min(x1,x2);return [.5*(v1-1/3+f-v2),.5*(v2-1/3+f-v1)];};
export const mechanismFunctions=Object.freeze([
  {name:'Minimum',fn:(x,y)=>Math.min(x,y),color:C.blue,dash:''},
  {name:'Geometric mean',fn:(x,y)=>Math.sqrt(x*y),color:C.teal,dash:'7 4'},
  {name:'Arithmetic mean',fn:(x,y)=>(x+y)/2,color:C.rust,dash:'2 4'},
  {name:'Maximum',fn:(x,y)=>Math.max(x,y),color:C.purple,dash:'9 3 2 3'}
]);
const path=(fn,X,Y,color=C.blue,dash='')=>`<path d="${Array.from({length:101},(_,i)=>`${i?'L':'M'}${X(i/100)},${Y(fn(i/100))}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2.7"${dash?` stroke-dasharray="${dash}"`:''}/>`;

export function optimizationDrawing(t,{mobile,width,height}){
  const theta=lerp(.15,optimalSlope,ease(t)),x0=mobile?48:70,y0=mobile?62:66,w=width-x0-35,h=height-y0-99;
  const X=x=>x0+x*w,Y=y=>y0+h-y/1.2*h;
  let s=line(x0,y0+h,x0+w,y0+h,C.rule)+line(x0,y0,x0,y0+h,C.rule);
  s+=text('Observed outcome',x0,y0-24,mobile?20:23,C.ink,'start');
  [0,.5,1].forEach(v=>s+=text(v,x0-13,Y(v)+6,mobile?17:20,C.muted,'end'));
  s+=line(X(0),Y(0),X(1),Y(theta),C.blue,3);
  optimizationSample.forEach(([x,y])=>s+=line(X(x),Y(y),X(x),Y(theta*x),C.rust,2)+circle(X(x),Y(y),5,C.paper,`stroke="${C.ink}" stroke-width="2"`));
  s+=m(String.raw`\widehat y=\theta x`,width*.70,y0+26,180,40,mobile?24:28,C.blue);
  s+=m(String.raw`\theta\approx${num(theta,3)}`,width*.70,y0+68,180,40,mobile?23:27,C.blue);
  s+=text('Predictor',x0+w/2,y0+h+33,21,C.muted);
  s+=text(`Average squared loss: ${num(optimizationLoss(theta),3)}`,width/2,height-15,mobile?21:24,C.rust);
  return s;
}

export function logLossDrawing(t,{mobile,width,height}){
  const p=lerp(.2,.7,ease(t)),x0=mobile?47:73,y0=mobile?73:75,w=width-x0-(mobile?25:45),h=height-y0-92;
  const X=x=>x0+x*w,Y=y=>y0+h-y/3*h;
  let s=line(x0,y0+h,x0+w,y0+h,C.rule)+line(x0,y0,x0,y0+h,C.rule);
  s+=text('Average log loss',x0,y0-27,mobile?21:24,C.ink,'start');
  const curve=u=>bernoulliLogLoss(.02+.96*u);
  s+=path(curve,u=>X(.02+.96*u),Y,C.blue);
  for(const v of [.1,.3,.5,.7,.9])s+=text(v,X(v),y0+h+24,18,C.muted);
  s+=line(X(.7),y0+h,X(.7),Y(binaryEntropy(.7)),C.light,2,'stroke-dasharray="5 5"');
  s+=line(X(p),y0+h,X(p),Y(bernoulliLogLoss(p)),C.rust,1.6,'stroke-dasharray="4 4"')+circle(X(p),Y(bernoulliLogLoss(p)),6,C.rust);
  s+=m(`p=${num(p)}`,X(p),Y(bernoulliLogLoss(p))-30,130,38,25,C.rust);
  s+=text('Predicted probability of Y = 1',width/2,height-22,mobile?20:23,C.muted);
  s+=text('7 ones · 3 zeros',width*.73,49,mobile?19:22,C.muted);
  return s;
}

export function transferDrawing(t,{mobile,width,height}){
  const q=ease(t),cx=width/2,cy=mobile?235:269,r=mobile?102:132;
  let s=text('The committee passed the [MASK].',cx,mobile?32:43,mobile?20:27,C.ink);
  s+=rect(cx-(mobile?100:125),mobile?59:75,mobile?200:250,53,C.paper,C.rule);
  s+=text('Predict the missing word',cx,mobile?92:109,mobile?19:23,C.blue);
  s+=arrow(cx,mobile?121:140,cx,mobile?151:174,C.muted,2);
  s+=axes(cx,cy,r+14);
  const words=['vote','ballot','election','judge','court','appeal'];
  const start=[[-.7,.1],[.15,-.4],[.65,.5],[-.2,.5],[.55,-.3],[-.6,-.5]];
  const end=[[-.7,.32],[-.48,.60],[-.25,.28],[.28,-.48],[.59,-.25],[.70,-.57]];
  // Keep names in distinct callout slots while their points move. Direct labels
  // would collide as related words converge, particularly in the narrow view.
  const labelRows=[-.18,-.80,.40,.53,-.08,1.03];
  words.forEach((word,i)=>{
    const x=cx+r*lerp(start[i][0],end[i][0],q),y=cy-r*lerp(start[i][1],end[i][1],q),color=i<3?C.blue:C.rust;
    const labelX=cx+(i<3?-1:1)*(r+(mobile?12:44)),labelY=cy+r*labelRows[i];
    s+=line(labelX+(i<3?6:-6),labelY-5,x,y,color,1,'opacity="0.45"');
    s+=circle(x,y,4.5,color)+text(word,labelX,labelY,mobile?17:20,color,i<3?'end':'start');
  });
  s+=group(line(cx-r*.05,cy-r*.9,cx-r*.05,cy+r*.9,C.muted,1.7,'stroke-dasharray="5 5"'),q);
  s+=text('Reuse the representation for another task',cx,height-20,mobile?18:23,C.ink);
  return s;
}

export function shapDefinitionsDrawing(t,{mobile,width,height}){
  const rho=ease(t),values=correlatedShap(rho),panels=mobile?[{x:35,y:108,rows:[156,201],center:210,name:'Interventional',v:values.interventional},{x:35,y:252,rows:[295,340],center:210,name:'Conditional',v:values.conditional}]:[{x:55,y:155,rows:[235,330],center:185,name:'Interventional',v:values.interventional},{x:395,y:155,rows:[235,330],center:525,name:'Conditional',v:values.conditional}];
  let s=m(String.raw`f(x_1,x_2)=x_1,\qquad x=(1,1)`,width/2,30,width-20,40,mobile?23:29);
  s+=m(String.raw`\rho=${num(rho)}`,width/2,mobile?68:91,180,38,mobile?22:26,C.muted);
  for(const p of panels){
    s+=text(p.name,p.center,p.y,mobile?23:28,C.ink);
    const barX=p.x+48,barW=mobile?230:168;
    p.v.forEach((v,j)=>{const y=p.rows[j],color=j===0?C.blue:C.rust;s+=m(String.raw`\phi_${j+1}`,p.x+12,y+3,50,38,25,color);s+=line(barX,y+17,barX+barW,y+17,C.light);s+=rect(barX,y-12,barW*v/.5,26,color);s+=text(num(v),barX+barW*v/.5+11,y+9,mobile?23:27,color,'start');});
  }
  if(!mobile)s+=text(rho>.99?'X₂ perfectly copies X₁':'The predictors become more correlated',width/2,height-38,24,C.muted);
  return s;
}

export function reluDrawing(t,{mobile,width,height}){
  const x1=.8,x2=lerp(.3,1,ease(t)),r=reluBottleneck(x1,x2),left=mobile?147:240,right=width-45,w=right-left,ys=mobile?[113,210,307]:[140,258,376];
  let s=text(`Capacity: 800 · Records: ${Math.round(x2*1000)}`,width/2,42,mobile?21:27,C.ink);
  const labels=[['Capacity','h_1',r.h1,C.blue],['Unused','h_2',r.h2,C.rust],['Outreach','h_1-h_2',r.output,C.teal]];
  labels.forEach(([label,math,value,color],i)=>{const y=ys[i];s+=text(label,left-18,y+7,mobile?20:26,C.ink,'end');s+=m(math,left-55,y+36,125,35,mobile?20:24,color);s+=line(left,y+20,right,y+20,C.light,1);s+=rect(left,y-14,w*value,32,color);s+=text(Math.round(value*1000),left+w*value+10,y+10,mobile?21:26,color,'start');});
  s+=text(x2<x1?'Usable records are the bottleneck':'Volunteer capacity is the bottleneck',width/2,height-15,mobile?20:24,C.muted);
  return s;
}

export function compressionDrawing(t,{mobile,width,height}){
  const x=lerp(.1,.8,ease(t)),fixed=.3,x0=mobile?43:68,y0=mobile?46:57,w=mobile?245:450,h=mobile?168:218;
  const X=u=>x0+u*w,Y=v=>y0+h-v*h;
  let s=line(x0,y0+h,x0+w,y0+h,C.rule)+line(x0,y0,x0,y0+h,C.rule);
  s+=text('Output',x0,y0-18,21,C.muted,'start');
  s+=line(X(x),y0,X(x),y0+h,C.light,2);
  mechanismFunctions.forEach((f,i)=>{s+=path(u=>f.fn(u,fixed),X,Y,f.color,f.dash);s+=circle(X(x),Y(f.fn(x,fixed)),5,f.color);const yy=Y(f.fn(1,fixed)),labelOffset=i===1?3:i===2?-3:0;const name=mobile?['min','geometric','arithmetic','max'][i]:f.name;s+=text(name,x0+w+12,yy+6+labelOffset,mobile?17:21,f.color,'start');});
  s+=m(String.raw`x_1=${num(x)},\quad x_2=0.3`,x0+w/2,y0+h+29,mobile?280:370,mobile?36:40,mobile?21:24,C.muted);
  const by=mobile?326:390,bx=mobile?66:135,bw=mobile?288:450;
  s+=text('Each global importance summary',width/2,by-24,mobile?20:24,C.ink);
  s+=rect(bx,by,bw/2,28,C.blue)+rect(bx+bw/2,by,bw/2,28,C.rust);
  s+=text('X₁: 50%',bx+bw/4,by+20,19,C.paper)+text('X₂: 50%',bx+bw*.75,by+20,19,C.paper);
  s+=text('Same shares; different response functions',width/2,height-12,mobile?18:22,C.muted);
  return s;
}

export function embeddingsDrawing(t,{mobile,width,height}){
  const q=ease(t),cx=width/2,cy=mobile?260:287,r=mobile?108:145;
  let s=text('The party won the election.',width/2,mobile?35:47,mobile?22:27,C.blue);
  s+=text('The party ended at midnight.',width/2,mobile?75:91,mobile?22:27,C.rust);
  s+=text('The same token, different contexts',width/2,mobile?118:141,mobile?19:23,C.muted);
  s+=axes(cx,cy,r+10);
  const endpoints=[[-.77,.46],[.70,-.43]];
  endpoints.forEach((end,j)=>{const x=cx+end[0]*r*q,y=cy-end[1]*r*q,color=j===0?C.blue:C.rust;s+=line(cx,cy,x,y,color,2,j?'stroke-dasharray="5 4"':'');s+=circle(x,y,6,C.paper,`stroke="${color}" stroke-width="2.5"`);s+=m(j?String.raw`h_{\rm social}`:String.raw`h_{\rm political}`,x+(j?17:-12),y+(j?32:-24),165,38,mobile?23:28,color);});
  s+=text('Context changes the token representation',width/2,height-14,mobile?18:23,C.ink);
  return s;
}

export function orthogonalityDrawing(t,{mobile,width,height}){
  const e=lerp(.85,.12,ease(t)),x0=mobile?48:73,y0=mobile?53:66,w=width-x0-(mobile?30:50),h=height-y0-94;
  const X=u=>x0+u*w,Y=v=>y0+h-v*h;
  let s=line(x0,y0+h,x0+w,y0+h,C.rule)+line(x0,y0,x0,y0+h,C.rule);
  s+=text('Score perturbation',x0,y0-22,mobile?20:24,C.ink,'start');
  s+=path(u=>u,X,Y,C.rust,'6 5')+path(u=>u*u,X,Y,C.blue);
  s+=line(X(e),Y(0),X(e),Y(e),C.light,2)+circle(X(e),Y(e),6,C.rust)+circle(X(e),Y(e*e),6,C.blue);
  s+=m(String.raw`\varepsilon`,X(.62),Y(.62)-27,80,40,28,C.rust);
  s+=m(String.raw`\varepsilon^2`,X(.76),Y(.76*.76)+32,100,42,28,C.blue);
  s+=text('Nuisance perturbation',width/2,height-39,mobile?20:24,C.muted);
  s+=text('Local first-order term vanishes',width/2,height-10,mobile?18:22,C.blue);
  return s;
}

export function crossFittingDrawing(t,{mobile,width,height}){
  const q=ease(t),rows=mobile?[107,213,319]:[137,265,393],left=mobile?99:180,right=mobile?331:563,bw=mobile?122:174,colors=[C.blue,C.rust,C.teal];
  let s=text('Fit on other folds',left,mobile?38:55,mobile?21:26,C.ink)+text('Predict held-out',right,mobile?38:55,mobile?20:26,C.ink);
  s+=text('nuisance models',left,mobile?66:85,mobile?18:22,C.muted)+text('observations',right,mobile?66:85,mobile?18:22,C.muted);
  rows.forEach((y,j)=>{const p=clamp(q*3-j),color=colors[j],train=['B + C','A + C','A + B'][j],test=['A','B','C'][j];s+=rect(left-bw/2,y-24,bw,58,C.paper,C.rule);s+=text(train,left,y+13,25,C.ink);s+=rect(right-(mobile?42:58),y-24,mobile?84:116,58,C.paper,color,0,'stroke-width="2"');s+=text(test,right,y+13,25,color);const x1=left+bw/2+7,x2=right-(mobile?42:58)-8;if(p>.01)s+=arrow(x1,y+5,lerp(x1,x2,p),y+5,color,2.4);s+=group(text('score',right,y+60,mobile?18:21,color),p);});
  return s;
}

export function aucTableDrawing(t,{mobile,width,height},rows){
  const q=ease(t),xName=mobile?20:56,xRaw=mobile?243:450,xProduct=mobile?349:611,top=mobile?95:116,gap=mobile?74:82;
  let s=text('Without BA',xRaw,42,mobile?18:23,C.muted)+text('With BA',xProduct,42,mobile?18:23,C.blue);
  s+=line(xName,61,width-20,61,C.rule);
  rows.forEach((r,i)=>{const y=top+i*gap,barX=mobile?177:335,barW=mobile?190:300,gain=r.product-r.raw;
    s+=text(mobile?r.short:r.name,xName,y,mobile?19:23,C.ink,'start');
    s+=text(r.raw.toFixed(3),xRaw,y,mobile?24:28,C.muted);
    s+=text(r.product.toFixed(3),xProduct,y,mobile?24:28,C.blue);
    s+=line(barX,y+22,barX+barW,y+22,C.light,1);
    s+=line(barX,y+22,barX+barW*(gain/.15)*q,y+22,C.blue,4);
  });
  s+=text('Mean AUC · blue lines show the gain',width/2,height-10,mobile?18:23,C.muted);
  return s;
}
