import {C,clamp,lerp,ease,num,m,text,line,rect,arrow,group} from './shared.mjs';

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
      out+=m(num(term),end+(term<0?-27:27),y,54,34,22,c);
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

export const attentionChapter={
  id:'attention',
  label:'Attention',
  title:'What does attention explain?',
  intro:'An attention distribution describes one part of a computation. Its explanatory value depends on the question we ask about that computation.',
  scenes:[
    {
      id:'attention-mixing',title:'A weight multiplies a value',
      body:'For one attention head, each position supplies a value vector. The head combines those vectors using attention weights. Start with a constructed two-position example: A receives weight 0.8 and B receives weight 0.2.',
      formula:'h=\\sum_j\\alpha_jv_j',
      detail:'The vectors and weights here are chosen for illustration. A weight describes mixing at this head.',
      visual:'Two unit value vectors are scaled by 0.8 and 0.2 and combined into the vector with coordinates 0.8 and 0.2.',
      sources:[papers.kobayashi],draw:mixing
    },
    {
      id:'attention-values',title:'A small weight can matter more',
      body:'Let the readout add the two coordinates, so w=(1,1). Keep both attention weights fixed and increase B’s second coordinate from 1 to 10. Its direct score contribution grows from 0.2 to 2, overtaking A’s 0.8.',
      formula:'s=w^\\top h=\\sum_j\\alpha_jw^\\top v_j',
      detail:'These are additive terms in a simplified score with the internal quantities fixed. They are not total token attributions.',
      visual:'Attention weights stay at 0.8 and 0.2. B’s projected value rises from 1 to 10, so its contribution rises from 0.2 to 2 and the score reaches 2.8.',
      sources:[papers.kobayashi],draw:(t,ctx)=>scoreBars(t,ctx,false)
    },
    {
      id:'attention-sign',title:'The same weights, an opposing effect',
      body:'Now reverse B’s projected value from 10 to −10. The attention distribution does not change, but B’s contribution changes sign. Attention weights alone do not tell us whether an input supports or opposes this score.',
      formula:'0.8(1)+0.2(-10)=-1.2',
      detail:'The plotted score is a real-valued readout, not a probability. Value direction as well as magnitude matters.',
      visual:'The B contribution crosses zero and reaches minus 2 while its attention stays at 0.2; the combined score ends at minus 1.2.',
      sources:[papers.kobayashi],draw:(t,ctx)=>scoreBars(t,ctx,true)
    },
    {
      id:'attention-alternatives',title:'Different maps can give the same mixture',
      body:'Hold three scalar values fixed at 0, 1, and 2. Move attention from the middle position to the two outside positions. Every distribution along this path produces the same aggregate, 1.',
      formula:'(0.1,0.8,0.1)\\longrightarrow(0.45,0.1,0.45)',
      detail:'This constructed example shows nonuniqueness of the aggregation. It does not show that a trained mechanism produces every alternative map.',
      visual:'Three attention bars move from heights 0.1, 0.8, 0.1 to 0.45, 0.1, 0.45; the weighted sum stays exactly 1.',
      sources:[papers.jain],draw:alternatives
    },
    {
      id:'attention-computed',title:'Attention is produced by the model',
      body:'A fitted model computes its attention distribution from learned representations. Those representations also supply the values being mixed. The attention mechanism and the encoder therefore belong to the same computational system.',
      formula:'\\alpha=A_\\theta(H),\\qquad V=V_\\theta(H)',
      detail:'Here H denotes hidden representations, V stacks value vectors as rows, and θ denotes learned parameters. Replacing attention while fixing H is one particular intervention.',
      visual:'The input passes through an encoder into representations H. H branches into attention weights and values; both feed the output mixture.',
      sources:[papers.wiegreffe],draw:computationalGraph
    },
    {
      id:'attention-tests',title:'Specify the explanatory claim',
      body:'Jain and Wallace challenge attention as faithful input importance. Wiegreffe and Pinter emphasize the definition of explanation and the experimental comparison. Replacing weights at fixed representations and jointly training another model ask different questions.',
      formula:'\\text{mixing weights}\\;\\neq\\;\\text{total token attribution}',
      detail:'Both are legitimate experiments. Neither a plausible heatmap nor an alternative map, by itself, settles every explanatory claim. The lower diagram is schematic, not a fitted comparison.',
      visual:'In the first experiment, attention changes while representations and values remain fixed. In the second, representations, values, and attention can all change together.',
      sources:[papers.jain,papers.wiegreffe],draw:experimentalQuestions
    }
  ]
};
