import {C,clamp,lerp,ease,num,m,text,line,rect,circle,arrow,group} from './shared.mjs';

const papers = {
  jain:{label:'Jain & Wallace (2019)',url:'https://aclanthology.org/N19-1357/'},
  wiegreffe:{label:'Wiegreffe & Pinter (2019)',url:'https://aclanthology.org/D19-1002/'},
  kobayashi:{label:'Kobayashi et al. (2020)',url:'https://aclanthology.org/2020.emnlp-main.574/'}
};

// Exact, constructed examples. These are not measurements from a language model.
export function attentionExample(projectedB=10) {
  const weights=[.8,.2], projected=[1,projectedB];
  const contributions=weights.map((a,j)=>a*projected[j]);
  return {weights,projected,contributions,score:contributions.reduce((a,b)=>a+b,0)};
}
export function alternativeAttention(t) {
  const p=clamp(t), weights=[lerp(.1,.45,p),lerp(.8,.1,p),lerp(.1,.45,p)];
  return {weights,values:[0,1,2],aggregate:weights[1]+2*weights[2]};
}

function vectorCard(x,y,latex,width=126,height=84,color=C.ink) {
  return rect(x-width/2,y-height/2,width,height,C.paper,C.light,3)+m(latex,x,y,width-6,height-4,25,color);
}

function mixing(t,{mobile,width,height}) {
  const p=ease(t), arrive=ease(clamp((t-.25)/.75));
  if(mobile) {
    const xa=100,xb=320,sourceY=77,weightY=166,targetY=316;
    let out=text('Position A',xa,23,21,C.blue)+text('Position B',xb,23,21,C.rust);
    out+=vectorCard(xa,sourceY,'\\begin{bmatrix}1\\\\0\\end{bmatrix}',108,76,C.blue);
    out+=vectorCard(xb,sourceY,'\\begin{bmatrix}0\\\\1\\end{bmatrix}',108,76,C.rust);
    out+=m('\\times\\,0.8',xa,weightY,116,44,24,C.blue)+m('\\times\\,0.2',xb,weightY,116,44,24,C.rust);
    out+=arrow(xa,193,lerp(xa,173,arrive),lerp(194,268,arrive),C.blue,3);
    out+=arrow(xb,193,lerp(xb,247,arrive),lerp(194,268,arrive),C.rust,3);
    out+=group(vectorCard(210,targetY,'h=\\begin{bmatrix}0.8\\\\0.2\\end{bmatrix}',185,86,C.ink),p);
    return out;
  }
  const xa=120,xb=120,ya=115,yb=325,targetX=585,targetY=220;
  let out=text('Position A',xa,48,23,C.blue)+text('Position B',xb,258,23,C.rust);
  out+=vectorCard(xa,ya,'\\begin{bmatrix}1\\\\0\\end{bmatrix}',130,95,C.blue);
  out+=vectorCard(xb,yb,'\\begin{bmatrix}0\\\\1\\end{bmatrix}',130,95,C.rust);
  out+=m('\\times\\,0.8',280,ya,145,48,28,C.blue)+m('\\times\\,0.2',280,yb,145,48,28,C.rust);
  out+=arrow(357,ya,lerp(358,targetX-94,arrive),lerp(ya,targetY-27,arrive),C.blue,3);
  out+=arrow(357,yb,lerp(358,targetX-94,arrive),lerp(yb,targetY+27,arrive),C.rust,3);
  out+=group(vectorCard(targetX,targetY,'h=\\begin{bmatrix}0.8\\\\0.2\\end{bmatrix}',183,104),p);
  out+=group(m('\\text{weighted sum}',targetX,332,214,40,22,C.muted),p);
  return out;
}

function scoreBars(t,ctx,negative=false) {
  const {mobile,width}=ctx;
  const value=negative?lerp(10,-10,ease(t)):lerp(1,10,ease(t));
  const state=attentionExample(value);
  let out='';
  if(mobile) {
    out+=text('Attention weights',210,24,22);
    [65,115].forEach((y,j)=>{
      const c=j?C.rust:C.blue, a=state.weights[j], x0=95, scale=270;
      out+=text(j?'B':'A',40,y+7,22,c);
      out+=line(x0,y+17,x0+scale,y+17,C.light,1);
      out+=rect(x0,y-12,scale*a,24,c);
      out+=m(num(a),x0+scale*a+27,y,54,34,22,c);
    });
    out+=text('Score contributions',210,183,22);
    out+=m(`w^\\top v=(1,\\,${num(value)})`,210,216,395,42,22);
    const x0=210,scale=65;
    out+=line(x0,242,x0,338,C.rule,1.3);
    [268,316].forEach((y,j)=>{
      const c=j?C.rust:C.blue, term=state.contributions[j], end=x0+term*scale;
      out+=text(j?'B':'A',30,y+7,22,c);
      out+=line(65,y+16,375,y+16,C.light,1);
      out+=rect(Math.min(x0,end),y-11,Math.max(.2,Math.abs(term)*scale),22,c);
      if(term<0) {
        const labelX=(x0+end)/2;
        out+=rect(labelX-30,y-36,60,24,C.paper);
        out+=m(num(term),labelX,y-24,60,30,22,c);
      } else {
        out+=m(num(term),end+27,y,54,34,22,c);
      }
    });
    out+=m(`s=0.8${state.contributions[1]<0?'':'+'}${num(state.contributions[1])}=${num(state.score)}`,210,373,408,44,25);
    return out;
  }
  out+=text('Attention weights',195,52,25)+text('Score contributions',524,52,25);
  const xWeight=100,weightScale=170,zero=516,scoreScale=61;
  out+=line(338,90,338,360,C.light,1);
  out+=line(zero,108,zero,349,C.rule,1.3);
  [159,290].forEach((y,j)=>{
    const c=j?C.rust:C.blue, a=state.weights[j], term=state.contributions[j], end=zero+term*scoreScale;
    out+=text(j?'B':'A',52,y+8,25,c);
    out+=line(xWeight,y+19,xWeight+weightScale,y+19,C.light,1);
    out+=rect(xWeight,y-15,a*weightScale,30,c);
    out+=m(num(a),xWeight+a*weightScale+26,y,53,40,25,c);
    out+=m(`w^\\top v_${j?'B':'A'}=${num(state.projected[j])}`,520,y-48,265,42,24,c);
    out+=line(354,y+19,680,y+19,C.light,1);
    out+=rect(Math.min(zero,end),y-15,Math.max(.2,Math.abs(term)*scoreScale),30,c);
    out+=m(num(term),end+(term<0?-30:30),y,60,40,26,c);
  });
  out+=m(`s=0.8${state.contributions[1]<0?'':'+'}${num(state.contributions[1])}=${num(state.score)}`,width/2,417,600,56,31);
  return out;
}

function alternatives(t,{mobile,width,height}) {
  const state=alternativeAttention(ease(t));
  const original=[.1,.8,.1], center=width/2;
  const baseline=mobile?292:350, scale=mobile?180:245;
  const xs=mobile?[96,210,324]:[185,360,535];
  const barWidth=mobile?57:78;
  let out=m('v=(0,\\,1,\\,2)',center,mobile?37:41,width-10,48,mobile?25:30);
  out+=text('Initial',mobile?95:224,mobile?83:91,20,C.muted);
  out+=rect(mobile?36:157,mobile?69:77,19,17,'none',C.muted,0,'stroke-dasharray="4 3"');
  out+=text('Alternative',mobile?290:474,mobile?83:91,20,C.rust);
  out+=rect(mobile?210:370,mobile?69:77,19,17,C.rust);
  out+=line(xs[0]-barWidth,baseline,xs[2]+barWidth,baseline,C.rule,1.5);
  xs.forEach((x,j)=>{
    const current=state.weights[j], oldH=original[j]*scale, newH=current*scale;
    out+=rect(x-barWidth/2-5,baseline-oldH,barWidth+10,oldH,'none',C.muted,0,'stroke-width="1.5" stroke-dasharray="5 4"');
    out+=rect(x-barWidth/2,baseline-newH,barWidth,newH,C.rust);
    out+=m(num(current),x,baseline-newH-22,95,40,25,C.rust);
    out+=m(`v_${j+1}=${j}`,x,baseline+31,mobile?112:140,42,mobile?22:26);
  });
  out+=m('\\sum_j\\alpha_jv_j=1',center,mobile?371:439,width-14,51,mobile?27:32);
  return out;
}

function computationalGraph(t,{mobile,width}) {
  const p=ease(t);
  if(mobile) {
    const top=45, rep=144, branch=250,out=355;
    let s=vectorCard(210,top,'x',110,52);
    s+=arrow(210,72,210,lerp(73,114,p),C.blue,2.5);
    s+=text('encoder',281,102,19,C.muted);
    s+=vectorCard(210,rep,'H',110,58,C.blue);
    s+=arrow(180,174,lerp(180,116,p),lerp(175,216,p),C.blue,2.5);
    s+=arrow(240,174,lerp(240,304,p),lerp(175,216,p),C.blue,2.5);
    s+=vectorCard(105,branch,'\\alpha(H)',162,60,C.rust);
    s+=vectorCard(315,branch,'V(H)',155,60,C.teal);
    s+=arrow(117,281,lerp(117,174,p),lerp(282,322,p),C.rust,2.5);
    s+=arrow(303,281,lerp(303,246,p),lerp(282,322,p),C.teal,2.5);
    s+=vectorCard(210,out,'h=V^\\top\\alpha',247,62);
    return s;
  }
  const token=[66,240], rep=[240,240], attention=[437,121],value=[437,357],output=[626,240];
  let s=vectorCard(...token,'x',86,70);
  s+=arrow(111,240,lerp(113,188,p),240,C.blue,2.5);
  s+=text('encoder',153,207,20,C.muted);
  s+=vectorCard(...rep,'H',100,80,C.blue);
  s+=arrow(287,217,lerp(288,367,p),lerp(216,144,p),C.blue,2.5);
  s+=arrow(287,263,lerp(288,367,p),lerp(264,334,p),C.blue,2.5);
  s+=vectorCard(...attention,'\\alpha(H)',145,80,C.rust);
  s+=vectorCard(...value,'V(H)',145,80,C.teal);
  s+=arrow(506,145,lerp(507,579,p),lerp(146,209,p),C.rust,2.5);
  s+=arrow(506,333,lerp(507,579,p),lerp(332,271,p),C.teal,2.5);
  s+=vectorCard(...output,'h',90,80);
  s+=m('h=V^\\top\\alpha',width/2,443,380,46,28);
  return s;
}

function experimentalQuestions(t,{mobile,width}) {
  const p=ease(t), xs=mobile?[67,210,353]:[121,360,599];
  const nodeWidth=mobile?88:136, nodeHeight=mobile?65:76;
  const rows=mobile?[108,292]:[130,336];
  let out='';
  rows.forEach((y,row)=>{
    const repColor=row?C.rust:C.blue, changed=row?p:0;
    out+=text(row?'Train the whole model':'Replace only the weights',width/2,y-(mobile?62:75),mobile?21:25);
    out+=rect(xs[0]-nodeWidth/2,y-nodeHeight/2,nodeWidth,nodeHeight,C.paper,repColor,3,`stroke-width="${1.5+changed*2}"`);
    out+=m(row?'H^{\\prime}':'H',xs[0],y-7,nodeWidth-6,38,27,repColor);
    // Schematic component strokes show which objects may change; no fitted values are asserted.
    [0,1].forEach(j=>out+=line(xs[0]-nodeWidth*.28,y+14+j*10,xs[0]-nodeWidth*.28+nodeWidth*lerp(j?.42:.55,j?.56:.3,changed),y+14+j*10,repColor,2.8));
    out+=arrow(xs[0]+nodeWidth/2+5,y,xs[1]-nodeWidth/2-5,y,C.muted,2);
    out+=rect(xs[1]-nodeWidth/2,y-nodeHeight/2,nodeWidth,nodeHeight,C.paper,C.rust,3,'stroke-width="2"');
    const a=lerp(.8,.3,p),b=1-a;
    out+=m(row?'\\alpha^{\\prime}':'\\widetilde\\alpha',xs[1],y-10,nodeWidth-4,38,27,C.rust);
    out+=rect(xs[1]-nodeWidth*.33,y+12,nodeWidth*.66*a,5,C.rust);
    out+=rect(xs[1]-nodeWidth*.33,y+23,nodeWidth*.66*b,5,C.rust);
    out+=arrow(xs[1]+nodeWidth/2+5,y,xs[2]-nodeWidth/2-5,y,C.muted,2);
    out+=vectorCard(xs[2],y,row?'s^{\\prime}':'\\widetilde s',nodeWidth,nodeHeight);
    const branchY=y+(mobile?66:75);
    out+=line(xs[0],y+nodeHeight/2+2,xs[0],branchY,repColor,1.7);
    out+=line(xs[0],branchY,xs[2],branchY,repColor,1.7);
    out+=arrow(xs[2],branchY,xs[2],y+nodeHeight/2+2,repColor,1.7);
    out+=rect(xs[1]-(mobile?45:70),branchY-16,mobile?90:140,32,C.paper);
    out+=m(row?'V^{\\prime}':'V\\;\\text{fixed}',xs[1],branchY,mobile?110:160,38,mobile?21:24,repColor);
  });
  return out;
}

// Exact classroom diagnostic: fixed alpha=(.6,.1,.3), values=(x_A,10x_B,x_C).
// At x=(1,1,1), derivatives and zero-ablation effects both equal (.6,1,.3).
export const sensitivityExample=Object.freeze({
  weights:Object.freeze([.6,.1,.3]),
  valueMultipliers:Object.freeze([1,10,1]),
  gradients:Object.freeze([.6,1,.3]),
  zeroAblation:Object.freeze([.6,1,.3])
});

function sensitivityComparison(t,{mobile,width,height}) {
  const q=ease(t),xs=mobile?[97,210,323]:[160,360,560];
  const base=mobile?285:350,scale=mobile?180:235,bw=mobile?29:45;
  let s=text('Attention',width*.29,30,mobile?20:24,C.blue)+text('Sensitivity / deletion',width*.71,30,mobile?18:24,C.rust);
  s+=line(mobile?38:65,base,width-(mobile?38:65),base,C.rule);
  xs.forEach((x,j)=>{
    const a=sensitivityExample.weights[j],g=sensitivityExample.gradients[j],c=lerp(a,g,q);
    s+=rect(x-bw-3,base-scale*a,bw,scale*a,C.blue);
    s+=rect(x+3,base-scale*c,bw,scale*c,C.rust);
    s+=m(num(a),x-bw*.55-3,base-scale*a-24,70,35,mobile?23:27,C.blue);
    s+=m(num(c),x+bw*.55+3,base-scale*c-24,70,35,mobile?23:27,C.rust);
    s+=text(['A','B','C'][j],x,base+30,mobile?24:27);
  });
  s+=m('x_A=x_B=x_C=1',width/2,height-45,width-24,44,mobile?23:28);
  return s;
}

function primitiveIntervention(t,{mobile,width,height}) {
  const q=ease(t),a=alternativeAttention(q).weights;
  const H=mobile?[210,64]:[140,235],A=mobile?[105,222]:[370,120],V=mobile?[315,222]:[370,345],out=mobile?[210,355]:[610,235];
  let s=vectorCard(...H,'H',mobile?130:150,mobile?62:84,C.blue);
  s+=text('fixed representations',H[0],mobile?20:H[1]+67,mobile?17:23,C.blue);
  if(mobile){
    s+=group(arrow(180,97,125,182,C.blue,2.5),1-q);
    s+=arrow(240,97,296,182,C.blue,2.5);
    s+=group(text('free map',105,145,20,C.rust)+arrow(105,157,105,182,C.rust,2.5),q);
    s+=arrow(120,263,174,322,C.rust,2.5)+arrow(300,263,246,322,C.teal,2.5);
  }else{
    s+=group(arrow(215,210,282,144,C.blue,2.5),1-q);
    s+=arrow(215,260,282,324,C.blue,2.5);
    s+=group(text('free map',370,39,23,C.rust)+arrow(370,51,370,76,C.rust,2.5),q);
    s+=arrow(460,144,510,209,C.rust,2.5)+arrow(460,324,510,262,C.teal,2.5);
  }
  s+=rect(A[0]-(mobile?78:85),A[1]-40,mobile?156:170,80,C.paper,C.rust,3);
  s+=m(q===0?'A_\\theta(H)':'\\widetilde\\alpha',A[0],A[1]-18,mobile?148:162,36,mobile?23:26,C.rust);
  a.forEach((v,j)=>s+=rect(A[0]-45,A[1]+6+j*9,90*v,5,C.rust));
  s+=vectorCard(...V,'V(H)',mobile?155:170,80,C.teal);
  s+=vectorCard(...out,'h=V^\\top\\alpha',mobile?245:195,mobile?62:84);
  if(!mobile)s+=text('Cut one dependency; keep the values fixed',width/2,height-24,23,C.muted);
  return s;
}

function nonexclusivity(t,{mobile,width,height}) {
  const q=ease(t),left=mobile?50:85,right=width-(mobile?50:85),Y=mobile?199:236;
  const X=a=>left+a/.5*(right-left),a=lerp(.1,.45,q),chosen=X(.1),candidate=X(a);
  let s=m('\\alpha(a)=(a,\\,1-2a,\\,a)',width/2,mobile?44:54,width-12,50,mobile?24:30);
  s+=line(left,Y,right,Y,C.rule,3);
  for(const v of [0,.1,.25,.5])s+=line(X(v),Y-6,X(v),Y+6,C.rule)+m(num(v),X(v),Y+31,65,34,mobile?21:24,C.muted);
  s+=circle(chosen,Y,11,C.paper,`stroke="${C.blue}" stroke-width="3"`);
  s+=circle(candidate,Y,5,C.rust);
  s+=text('Learned map',chosen,mobile?112:136,mobile?21:25,C.blue);
  s+=arrow(chosen,mobile?125:150,chosen,Y-16,C.blue,2);
  const labelX=clamp(candidate,105,width-105);
  s+=text('Alternative map',labelX,mobile?277:350,mobile?21:25,C.rust);
  s+=m(`a=${num(a)}`,labelX,mobile?309:383,125,34,mobile?23:26,C.rust);
  s+=m('\\alpha(a)^\\top(0,1,2)=1',width/2,height-35,width-16,48,mobile?25:31);
  return s;
}

// Published positive-class F1, Wiegreffe & Pinter (2019), Table 2:
// reproduced learned-attention LSTM versus a model trained with uniform attention.
export const uniformBaselineF1=Object.freeze([
  {name:'Diabetes',learned:.775,uniform:.706},
  {name:'Anemia',learned:.938,uniform:.899},
  {name:'IMDb',learned:.902,uniform:.879},
  {name:'SST',learned:.831,uniform:.822},
  {name:'AG News',learned:.964,uniform:.960},
  {name:'20 News',learned:.942,uniform:.934}
].map(Object.freeze));

function uniformComparison(t,{mobile,width,height}) {
  const q=ease(t),x0=mobile?130:245,x1=width-28,X=v=>x0+(v-.65)/.35*(x1-x0),top=mobile?61:83,gap=mobile?45:51,base=mobile?335:407;
  let s=circle(mobile?89:230,20,5,C.blue)+text('Learned',mobile?105:246,26,mobile?18:22,C.blue,'start');
  s+=circle(mobile?252:468,20,5,C.paper,`stroke="${C.muted}" stroke-width="2"`)+text('Uniform',mobile?268:484,26,mobile?18:22,C.muted,'start');
  uniformBaselineF1.forEach((r,i)=>{
    const y=top+i*gap,shown=lerp(r.learned,r.uniform,q);
    s+=text(r.name,x0-17,y+5,mobile?18:23,C.ink,'end');
    s+=line(X(r.learned),y,X(shown),y,C.blue,2.5)+circle(X(r.learned),y,5,C.blue)+circle(X(shown),y,5,C.paper,`stroke="${C.muted}" stroke-width="2"`);
    s+=text(`${r.learned.toFixed(3)} / ${r.uniform.toFixed(3)}`,x0+(x1-x0)*.5,y+22,mobile?18:22,C.muted);
  });
  s+=line(x0,base,x1,base,C.rule);
  for(const v of [.65,.8,1])s+=line(X(v),base,X(v),base+5,C.rule)+text(v.toFixed(2),X(v),base+25,mobile?17:20,C.muted);
  s+=text('F1, positive class · published Table 2',width/2,height-10,mobile?17:21,C.muted);
  return s;
}

// Schematic normalized maps, not the paper's measured random-seed results.
export const seedAttentionMaps=Object.freeze([
  [.62,.08,.20,.10],[.58,.12,.18,.12],[.64,.07,.16,.13],[.55,.15,.18,.12],
  [.60,.10,.15,.15],[.57,.08,.24,.11],[.61,.09,.19,.11],[.56,.14,.20,.10]
].map(Object.freeze));

function seedCalibration(t,{mobile,width,height}) {
  const q=ease(t),x0=mobile?130:245,cell=mobile?61:95,cellW=mobile?51:80,top=mobile?63:74,gap=mobile?30:35;
  const ref=[.6,.1,.2,.1];
  let s='';
  for(let j=0;j<4;j++)s+=text(['A','B','C','D'][j],x0+j*cell+cellW/2,26,mobile?21:25,C.muted);
  seedAttentionMaps.forEach((row,i)=>{
    const y=top+i*gap;
    s+=text(`Seed ${i+1}`,x0-24,y+6,mobile?18:22,C.muted,'end');
    row.forEach((v,j)=>{
      s+=line(x0+j*cell,y+10,x0+j*cell+cellW,y+10,C.light);
      s+=rect(x0+j*cell,y-8,cellW*lerp(ref[j],v,q),16,C.blue);
    });
  });
  const y=mobile?334:402;
  s+=line(mobile?28:90,y-25,width-(mobile?27:50),y-25,C.light);
  s+=text('Adversary',x0-24,y+6,mobile?18:22,C.rust,'end');
  [.1,.05,.75,.1].forEach((v,j)=>s+=rect(x0+j*cell,y-8,cellW*lerp(ref[j],v,q),16,C.rust));
  s+=text('Schematic weights · compare with normal variation',width/2,height-12,mobile?16:21,C.muted);
  return s;
}

// Published IMDb diagnostic MLP positive-class F1, Table 3. The adversarial
// guide uses lambda=.001; do not combine this with the different Table 4 run.
export const diagnosticImdbF1=Object.freeze([
  {name:'Uniform',score:.863},
  {name:'MLP learns weights',score:.888},
  {name:'Base LSTM guide',score:.905},
  {name:'Adversarial guide',score:.700}
].map(Object.freeze));

function diagnosticGuides(t,{mobile,width,height}) {
  const q=ease(t),x0=mobile?179:270,x1=width-(mobile?42:55),span=x1-x0,top=mobile?70:94,gap=mobile?66:76,base=mobile?323:391;
  const colors=[C.muted,C.sky,C.blue,C.rust];
  let s=text('Same noncontextual MLP; different guides',width/2,25,mobile?18:24);
  diagnosticImdbF1.forEach((r,i)=>{
    const y=top+i*gap,filled=clamp(q*1.4-i*.12);
    if(mobile&&i>0){
      const labels=[null,['MLP learns','its weights'],['Base LSTM','guide'],['Adversarial','guide']][i];
      s+=text(labels[0],x0-15,y-4,18,colors[i],'end')+text(labels[1],x0-15,y+18,18,colors[i],'end');
    }else s+=text(r.name,x0-18,y+6,mobile?18:23,colors[i],'end');
    s+=rect(x0,y-11,span*r.score,23,C.paper,C.light,0,'stroke-width="1.5"');
    s+=rect(x0,y-11,span*r.score*filled,23,colors[i]);
    s+=text(r.score.toFixed(3),x0+span*r.score+9,y+7,mobile?19:24,colors[i],'start');
  });
  s+=line(x0,base,x1,base,C.rule);
  for(const v of [0,.5,1])s+=line(x0+span*v,base,x0+span*v,base+5,C.rule)+text(num(v),x0+span*v,base+25,mobile?17:20,C.muted);
  s+=text('IMDb F1, positive class · published Table 3',width/2,height-12,mobile?17:21,C.muted);
  return s;
}

function sharedAdversary(t,{mobile,width,height}) {
  const q=ease(t),cx=mobile?192:342,cy=mobile?200:236,bw=mobile?125:160,bh=mobile?145:165;
  const left=mobile?40:80,right=mobile?340:605,rows=mobile?[81,200,319]:[98,236,374];
  let s=text('One fitted rule across all examples',width/2,26,mobile?21:27);
  s+=rect(cx-bw/2,cy-bh/2,bw,bh,C.paper,C.rust,3,`stroke-width="${1.5+2*q}"`);
  s+=m('\\mathcal M_a',cx,cy-26,bw-5,45,mobile?31:37,C.rust);
  s+=text('shared',cx,cy+12,mobile?19:23,C.muted)+text('parameters',cx,cy+38,mobile?19:23,C.muted);
  rows.forEach((y,i)=>{
    s+=m(`x_${i+1}`,left,y,mobile?60:85,43,mobile?26:31,C.blue);
    s+=arrow(left+(mobile?28:45),y,cx-bw/2-5,cy+(i-1)*bh*.29,C.blue,2);
    s+=arrow(cx+bw/2+5,cy+(i-1)*bh*.29,right-(mobile?62:80),y,C.rust,2);
    s+=rect(right-(mobile?60:78),y-40,mobile?120:156,80,C.paper,C.light,3);
    const a=lerp([.75,.3,.65][i],[.3,.7,.2][i],q),w=mobile?75:105;
    s+=rect(right-w/2,y-23,w*a,7,C.rust)+rect(right-w/2,y-10,w*(1-a),7,C.rust);
    s+=m('p_a\\approx p_b',right,y+20,mobile?112:150,34,mobile?20:25);
  });
  s+=text('Different maps; similar predictions is the training goal',width/2,height-13,mobile?16:22,C.muted);
  return s;
}

export const attentionChapter={
  id:'attention',
  label:'Attention debate',
  title:'Attention is not not Explanation',
  intro:'Jain and Wallace ask whether attention weights faithfully identify the input tokens responsible for a prediction. Wiegreffe and Pinter accept important parts of that challenge, but dispute the counterfactual experiments and the breadth of the conclusion. Their reply proposes four concrete tests, not a blanket endorsement of attention heatmaps.',
  scenes:[
    {
      id:'attention-debate',title:'Does a heatmap explain a prediction?',paper:'Two papers, two explanatory claims',debateRole:'framing',
      body:'Attention is not Explanation challenges attention as token responsibility. Attention is not not Explanation argues that the conclusion depends on the explanatory claim and the experiment. We will distinguish the weighting that a model computes, the usefulness of those weights, and a faithful account of input influence.',
      detail:'Jain & Wallace (2019); Wiegreffe & Pinter (2019). Their experiments primarily concern recurrent text models, not modern transformers in general.',
      visual:'A computational graph is constructed from input x to hidden representations H, then to attention weights and value vectors, which meet in a weighted representation. The graph separates a readable intermediate weighting from a claim about input responsibility.',
      notes:[
        'The titles appear to contradict each other, but the dispute is partly about what an explanation is supposed to establish. A heatmap can accurately show an intermediate attention distribution without identifying the total effect of changing an input word. A weighting can also be useful for another prediction task without uniquely identifying the computation that produced the original prediction.',
        'Jain and Wallace study text classification, natural-language inference, and question answering, with particular concern about recurrent encoders. Wiegreffe and Pinter concentrate on classification with bidirectional LSTMs. The debate supplies experimental questions for other architectures; its results are not a universal theorem about every attention head in a transformer.'
      ],sources:[papers.jain,papers.wiegreffe],draw:computationalGraph
    },
    {
      id:'attention-mixing',title:'A weight multiplies a value',debateRole:'mechanism',
      body:'For one attention head, each position supplies a value vector. The head combines those vectors using attention weights. In this constructed two-position example, A receives weight 0.8 and B receives weight 0.2. The result is a weighted representation, which later computation can use.',
      formula:'h=\\sum_j\\alpha_jv_j',
      detail:'The weights sum to one. Contextual encoders can place information from other tokens inside a position’s value vector.',
      visual:'Two unit value vectors are scaled by 0.8 and 0.2 and combined into the vector with coordinates 0.8 and 0.2.',
      notes:[
        'The index j labels a position, alpha is the attention distribution, and v is the value supplied at that position. In the recurrent models of the 2019 debate, the weighted vectors are contextual hidden states. In a transformer, the value vectors are learned projections of contextual representations.',
        'A large weight means that the head mixes more of the corresponding vector into its result. It does not ensure that the vector contains only information from that token, that its magnitude is large, or that it points in a direction that increases the output of interest.'
      ],sources:[papers.jain,papers.kobayashi],draw:mixing
    },
    {
      id:'attention-values',title:'A small weight can matter more',debateRole:'mechanism',
      body:'Let the readout add the two coordinates, so w=(1,1). Keep both attention weights fixed and increase B’s second coordinate from 1 to 10. Its direct score contribution grows from 0.2 to 2, overtaking A’s 0.8.',
      formula:'s=w^\\top h=\\sum_j\\alpha_jw^\\top v_j',
      detail:'These are additive terms in a simplified score with the internal quantities fixed. They are not total token attributions.',
      visual:'Attention weights stay at 0.8 and 0.2. B’s projected value rises from 1 to 10, so its contribution rises from 0.2 to 2 and the score reaches 2.8.',
      notes:['This example isolates a basic reason that attention alone is insufficient: an output contribution depends on both the weight and the vector being weighted. The readout direction also matters. Treating attention coefficients as if they were already output contributions discards those other terms.'],
      sources:[papers.kobayashi],draw:(t,ctx)=>scoreBars(t,ctx,false)
    },
    {
      id:'attention-sign',title:'The same weights, an opposing effect',debateRole:'mechanism',
      body:'Now reverse B’s projected value from 10 to −10. The attention distribution does not change, but B’s contribution changes sign. Attention weights alone do not tell us whether an input supports or opposes this score.',
      formula:'0.8(1)+0.2(-10)=-1.2',
      detail:'The plotted score is a real-valued readout, not a probability. The two value experiments are constructed arithmetic, not measurements from either 2019 paper.',
      visual:'The B contribution crosses zero and reaches minus 2 while its attention stays at 0.2; the combined score ends at minus 1.2.',
      notes:['The attention coefficient remains positive while the score contribution becomes negative. Even this signed contribution is only an accounting identity for the chosen readout with other quantities held fixed. Changing an input token can change hidden states, values, attention, and later computations together.'],
      sources:[papers.kobayashi],draw:(t,ctx)=>scoreBars(t,ctx,true)
    },
    {
      id:'attention-sensitivity',title:'Do weights agree with input importance?',paper:'Jain & Wallace: Attention is not Explanation',debateRole:'jain-diagnostics',
      body:'Jain and Wallace compare attention with gradient and leave-one-out importance. The rankings often agree weakly or inconsistently, especially with recurrent encoders. Wiegreffe and Pinter call this evidence convincing; their reply does not dismiss these tests.',
      formula:'s=0.6x_A+1.0x_B+0.3x_C',
      detail:'Constructed diagnostic: α=(0.6,0.1,0.3), values=(xA,10xB,xC), and x=(1,1,1). Derivatives and zero-ablation effects rank B first.',
      visual:'Blue bars show chosen attention weights 0.6, 0.1, 0.3. Rust bars transform into the exact derivative and zero-ablation effects 0.6, 1, 0.3 of the constructed linear score, changing which input ranks first.',
      notes:[
        'The paper compares token rankings using Kendall correlation. For its gradient calculation, the computation graph is disconnected at attention: gradients do not flow through changes in the attention distribution. Its leave-one-out calculation removes a token and measures the resulting difference in the prediction distribution using total variation distance.',
        'The plotted linear calculation is our illustration, not the paper’s measured correlations or exact recurrent model. It makes the ranking problem transparent: a small coefficient on a large value transformation can matter more than a large attention weight. Agreement with any one attribution method is itself a particular criterion for explanation; the methods need not be identical definitions of responsibility.'
      ],sources:[papers.jain,papers.wiegreffe],draw:sensitivityComparison
    },
    {
      id:'attention-alternatives',title:'Can a different map preserve the prediction?',paper:'Jain & Wallace: counterfactual attention',debateRole:'jain-counterfactuals',
      body:'Jain and Wallace permute attention weights, then search for adversarial maps that differ greatly while preserving predictions. Many examples permit such changes. Their challenge is whether highlighting the original tokens faithfully identifies what was responsible for the output.',
      formula:'(0.1,0.8,0.1)\\longrightarrow(0.45,0.1,0.45)',
      detail:'The graphic is an exact scalar illustration: values stay at (0,1,2), and every mixture shown equals 1. Their experiments preserve prediction probabilities approximately.',
      visual:'Three attention bars move from heights 0.1, 0.8, 0.1 to 0.45, 0.1, 0.45. The scalar weighted sum stays exactly 1 throughout the path.',
      notes:[
        'In the permutation experiment, the hidden states and the rest of the fitted network remain fixed while the attention entries are shuffled. In the adversarial experiment, each instance receives a separately optimized replacement map, constrained to keep its prediction sufficiently close to the original. This is a test of output sensitivity to an internal weighting.',
        'The result is a serious warning against reading a heatmap as a unique list of causally responsible words. It leaves a further question: what follows about the particular learned mechanism that generated the original map? That is where the reply focuses its criticism.'
      ],sources:[papers.jain],draw:alternatives
    },
    {
      id:'attention-computed',title:'Attention distribution is not a primitive',paper:'Wiegreffe & Pinter: first objection',debateRole:'not-primitive',
      body:'A fitted attention map is computed from representations by parameters trained with the rest of the network. Choosing a new map separately for each example cuts that dependency. Wiegreffe and Pinter ask for an adversary produced by one trained mechanism across examples.',
      formula:'\\alpha=A_\\theta(H),\\qquad V=V_\\theta(H)',
      detail:'A computed variable can still be intervened on. The objection concerns the freedom and interpretation of the replacement, not a prohibition on intervention.',
      visual:'The learned path from fixed representations H to attention fades while an external free-map input replaces it. The value path and output aggregation remain connected. Reverse scrolling restores the original learned dependency.',
      notes:[
        '“Not a primitive” means that attention is not an independent input supplied to the model. The encoder, attention mechanism, and prediction layers were optimized together. A collection of arbitrary replacement maps need not be obtainable from one set of shared attention parameters applied to all the examples.',
        'This does not make the original fixed-representation intervention illegitimate. In causal reasoning, a computed or endogenous variable can still be intervened on. The intervention answers how the specified output changes when that component is replaced. It does not, by itself, establish that the learned attention mechanism carries no useful information or that every replacement is an equally informative explanation.'
      ],sources:[papers.wiegreffe],draw:primitiveIntervention
    },
    {
      id:'attention-nonexclusivity',title:'Existence does not entail exclusivity',paper:'Wiegreffe & Pinter: second objection',debateRole:'nonexclusivity',
      body:'A classifier compresses many hidden states into a small output. Different mixtures can yield the same prediction. The reply’s logical point is that finding another acceptable map does not, by itself, make the model’s actual map false or meaningless. Uniqueness is a stronger claim.',
      formula:'\\alpha\\ne\\widetilde\\alpha,\\qquad s(\\alpha)=s(\\widetilde\\alpha)',
      detail:'Nonuniqueness still limits a claim to unique, faithful token responsibility. The graphic continues our constructed scalar example.',
      visual:'A learned map stays marked at a=0.1 on a one-dimensional family of normalized attention distributions. An alternative moves toward a=0.45. Every point on the family produces the same scalar output 1.',
      notes:[
        'The reply distinguishes an explanation from the only possible explanation. Many internal degrees of freedom may be collapsed into one binary-classification score, so agreement on that score underdetermines the attention vector. Observing alternative aggregations establishes nonuniqueness, not automatically the absence of all explanatory value.',
        'The desired conclusion matters. A plausible rationale, a readable summary of hidden-state weighting, a useful token-selection guide, and a faithful account of input responsibility impose different requirements. The authors do not establish that the original heatmap is a uniquely faithful explanation; they argue that the broad rejection is not warranted by nonuniqueness alone.'
      ],sources:[papers.wiegreffe],draw:nonexclusivity
    },
    {
      id:'attention-uniform',title:'Test 1: does learned attention help?',paper:'Wiegreffe & Pinter: uniform baseline',debateRole:'alternative-test',testNumber:1,
      body:'Train a comparison model with attention fixed to uniform weights throughout training. If it predicts almost as well, learned attention adds little in that setup. The paper finds little gain on the two news datasets; these provide weak tests of attention’s explanatory value.',
      formula:'\\alpha_j=1/T\\quad\\text{throughout training}',
      detail:'Published positive-class F1, Table 2. Each row compares a reproduced learned-attention LSTM with a separately trained uniform-attention LSTM. This is not a post-training substitution.',
      visual:'Paired points show published learned and uniform-attention LSTM F1 on six datasets. The connectors reveal relatively larger differences for Diabetes and Anemia and small differences for the news datasets.',
      notes:[
        'This control asks whether a learned weighting is useful for predictive performance in the tested architecture and training setup. The encoder and prediction layers can adapt while attention remains uniform. It therefore differs from replacing attention in an already fitted model.',
        'The paper’s reproduced learned and uniform F1 scores are 0.775 and 0.706 for Diabetes, but 0.964 and 0.960 for AG News. Wiegreffe and Pinter subsequently drop the two news datasets from the main analysis and retain SST as a borderline case. Predictive usefulness is a screening question; a gain in F1 alone is not proof of faithful input attribution.'
      ],sources:[papers.wiegreffe],draw:uniformComparison
    },
    {
      id:'attention-seeds',title:'Test 2: calibrate ordinary variation',paper:'Wiegreffe & Pinter: eight random seeds',debateRole:'alternative-test',testNumber:2,
      body:'Train the same architecture from eight random initializations. Compare the adversarial change with the differences that ordinary training already produces. A very different map is less surprising when independently trained models also disagree. The paper finds that this baseline varies by dataset and class.',
      detail:'The eight maps below are schematic, not the paper’s measured weights. Its comparison uses Jensen–Shannon divergence between attention distributions.',
      visual:'Eight normalized schematic attention maps move from a common starting pattern to modestly different patterns across four positions. An adversarial map is displayed separately, emphasizing comparison with ordinary seed-to-seed variation.',
      notes:[
        'The random-seed baseline makes “very different” a comparative claim. A divergence that looks dramatic in isolation may be ordinary for a class whose attention varies substantially across training runs. Conversely, a stable baseline makes a genuinely divergent adversary more informative.',
        'The paper finds relatively stable SST attention under seed changes and substantial ordinary variation for negative Diabetes instances. These are empirical calibration findings, not a guarantee of interpretability. Different seeds also produce different fitted models; the comparison should not be confused with an intervention inside one fixed network.'
      ],sources:[papers.wiegreffe],draw:seedCalibration
    },
    {
      id:'attention-diagnostic',title:'Test 3: can the weights guide another model?',paper:'Wiegreffe & Pinter: diagnostic MLP',debateRole:'alternative-test',testNumber:3,
      body:'Freeze the LSTM’s attention weights for each example and use them to guide a trainable, noncontextual MLP. Its token processor cannot inspect neighboring tokens. On IMDb, the original LSTM guides improve its F1; adversarial guides are much less useful.',
      detail:'Published Table 3: IMDb positive-class F1. The adversarial guide uses λ=0.001. The guide weights themselves may carry contextual information.',
      visual:'Four horizontal bars reveal the published IMDb diagnostic MLP F1 values: uniform guidance 0.863, its own learned weights 0.888, base-LSTM guidance 0.905, and adversarial guidance 0.700.',
      notes:[
        'The diagnostic replaces contextual token processing with a tokenwise affine layer and tanh activation, then aggregates using prescribed per-instance weights during both training and testing. The MLP is trained; the pretrained guide weights are frozen. Comparisons include uniform guides, weights learned by the MLP, base-LSTM guides, and guides from the coherent adversary.',
        'This tests whether the weighting is useful beyond its original network. The tokenwise MLP is noncontextual, but its guide weights can encode contextual information from the source LSTM. Thus success supports useful information in the guide, not a context-free causal interpretation of each token.',
        'The adverse-guide result has an exception: on Anemia, Table 3 reports 0.932 for adversarial guidance and 0.931 for base-LSTM guidance. The displayed IMDb adversary uses the Table 3 setting λ=0.001; it is not the different best-performing IMDb run reported in Table 4.'
      ],sources:[papers.wiegreffe],draw:diagnosticGuides
    },
    {
      id:'attention-trained-adversary',title:'Test 4: train a coherent adversary',paper:'Wiegreffe & Pinter: shared adversarial model',debateRole:'alternative-test',testNumber:4,
      body:'Train one adversarial model across examples to imitate the base predictions while changing attention. Coherent adversaries do exist, with comparable predictive performance. The reply therefore does not establish uniqueness. Their weights are generally weaker diagnostic guides, and their divergence is less extreme than unconstrained per-example replacements.',
      formula:'\\begin{aligned}\\mathcal L&=\\operatorname{TVD}(p_a,p_b)\\\\&\\quad-\\lambda\\operatorname{KL}(\\alpha_a\\|\\alpha_b)\\end{aligned}',
      detail:'The loss is summed over training examples; p is a prediction-probability vector, b the fixed base model, and a the trained adversary. The diagram shows a training goal, not fitted outputs.',
      visual:'Three examples pass through a single model with shared parameters. Its schematic attention maps change together as training seeks predictions similar to the base model. Every example uses the same trained mechanism.',
      notes:[
        'The objective trades off prediction imitation and attention divergence. Total variation distance measures prediction disagreement. The negative KL term rewards moving the adversary’s attention away from the base model. The paper reports attention differences using Jensen–Shannon divergence; JSD is not the divergence written in this training objective.',
        'The trained adversaries can preserve predictive performance while producing different attention maps. The reply does not refute manipulability. It finds a more constrained tradeoff than the independent per-instance search, and the transferred adversarial maps usually perform worse in the diagnostic MLP. The Anemia exception remains important.',
        'Matching outputs over a dataset and being useful as a guide for another model are different empirical criteria. Their divergence illustrates why the phrase “equally good explanation” must specify what the explanation is expected to preserve.'
      ],sources:[papers.wiegreffe],draw:sharedAdversary
    },
    {
      id:'attention-conclusion',title:'What does “not not” establish?',paper:'The conclusion depends on the claim',debateRole:'synthesis',
      body:'The reply challenges a blanket dismissal of attention; it does not certify every heatmap. A weighting of hidden states, a useful guide to another model, and faithful input responsibility are different claims. State the claim, choose the corresponding comparison, and report what remains unidentified.',
      detail:'Replacing attention inside a fixed model and training a different model are both legitimate experiments. They answer different questions.',
      visual:'Two computational comparisons are separated. The first changes only attention while representations and values remain fixed. The second permits representations, attention, and values to change under a jointly trained model.',
      notes:[
        'Jain and Wallace supply evidence against treating attention weights as a ready-made measure of token responsibility. Wiegreffe and Pinter accept the gradient and leave-one-out evidence, object to parts of the counterfactual interpretation, and introduce controls that reveal other kinds of useful information in attention.',
        'For this course, the connection to the big-ideas chapter is direct: interpretability depends partly on the purpose of the summary, while its fidelity to the promised relationship is testable. Neither a visually plausible heatmap nor a replacement map with the same prediction settles all those questions.'
      ],sources:[papers.jain,papers.wiegreffe],draw:experimentalQuestions
    }
  ]
};
