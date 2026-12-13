import {C,ease,lerp,num,m,text,line,rect,circle,arrow,group} from './shared.mjs';

const amnesic={label:'Elazar et al. · Amnesic Probing',url:'https://aclanthology.org/2021.tacl-1.10/'};
const scaling={label:'Templeton et al. · Scaling Monosemanticity',url:'https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html'};
const goldenGate={label:'Anthropic · Golden Gate Claude',url:'https://www.anthropic.com/research/golden-gate-claude'};
const leask={label:'Leask et al. · SAE units of analysis',url:'https://arxiv.org/abs/2502.04878'};

export function probeToy(stance,speaker){return {prediction:stance,probe:speaker};}
function routeDrawing(t,{mobile,width},intervene=false){
  const q=ease(t),stance=intervene?lerp(1,0,q):1,speaker=intervene?1:lerp(1,0,q);
  const left=mobile?28:70,boxW=mobile?148:190,right=mobile?300:555,top=mobile?92:105,gap=mobile?118:150;
  let out=text('Representation',left+boxW/2,top-42,mobile?19:23,C.muted);
  for(const [i,label,value,color] of [[0,'Stance',stance,C.blue],[1,'Speaker',speaker,C.rust]]){
    const y=top+i*gap;
    out+=rect(left,y-24,boxW,65,C.paper,C.rule,0);
    out+=text(label,left+13,y+1,mobile?19:21,C.ink,'start');
    out+=rect(left+13,y+18,(boxW-26)*value,8,color);
    out+=arrow(left+boxW+8,y+8,right-46,y+8,color,2.5,i===1?'stroke-dasharray="5 4"':'');
    out+=m(i===0?'\\widehat y=h_1':'q(h)=h_2',right,y-18,mobile?135:190,45,mobile?22:27,color);
    out+=text(i===0?'Model output':'Probe output',right,y+48,mobile?18:22,C.muted);
    out+=m(num(value),right,y+14,70,35,mobile?22:26,color);
  }
  out+=text(intervene?'Change stance; the model output changes.':'Change speaker; the model output stays fixed.',width/2,mobile?365:430,mobile?18:22,C.ink);
  return out;
}
function bridgeDrawing(t,{mobile,width,height}){
  const q=ease(t),cx=width/2;
  let out='';
  // This is a schematic of published experimental steps. There is no numerical
  // response curve, invented model output, or claim to rerun Claude in this page.
  if(mobile){
    out+=text('Unrelated prompt, held fixed',cx,31,22);
    out+=arrow(cx,48,cx,86,C.muted,2);
    out+=rect(cx-120,96,240,76,C.paper,C.rule);
    out+=text('Discovered SAE feature',cx,124,20,C.blue);
    out+=line(cx-86,149,cx+86,149,C.light,8)+line(cx-86,149,lerp(cx-50,cx+86,q),149,C.blue,8);
    out+=arrow(cx,184,cx,224,C.rust,2.5);
    out+=text('Amplify its activation',cx,247,22,C.rust);
    out+=group(arrow(cx,262,cx,296,C.rust,2.5)+text('More bridge-focused',cx,322,22)+text('generated responses',cx,350,22),q);
  }else{
    const x1=112,x2=360,x3=609;
    out+=text('Unrelated prompt',x1,185,22)+text('held fixed',x1,217,21,C.muted)+arrow(x1+90,201,x2-105,201,C.muted,2);
    out+=rect(x2-100,145,200,125,C.paper,C.rule)+text('SAE feature',x2,177,25,C.blue);
    out+=line(x2-73,213,x2+73,213,C.light,9)+line(x2-73,213,lerp(x2-43,x2+73,q),213,C.blue,9);
    out+=text('Amplify',x2,247,21,C.rust);
    out+=group(arrow(x2+110,201,x3-90,201,C.rust,2.5)+text('Bridge-focused',x3,185,24)+text('responses',x3,217,24),q);
    out+=text('An intervention on a learned feature',cx,347,24,C.ink);
  }
  return out+text('Published experiment · schematic',cx,height-10,mobile?17:19,C.muted);
}
function stanceDrawing(t,{mobile,width,height}){
  const q=ease(t),left=mobile?21:40,right=width-(mobile?21:45),rowYs=mobile?[55,155,255]:[80,202,324];
  const sentences=mobile?[
    ['“We must intervene militarily.”'],
    ['“We must not intervene militarily.”'],
    ['“We must intervene,”','said the senator.']
  ]:[['“We must intervene militarily.”'],['“We must not intervene militarily.”'],['“We must intervene,” said the senator.']];
  const tags=['Support','Opposition','Reported speech'];
  let out='';
  sentences.forEach((lines,i)=>{
    const y=rowYs[i];
    out+=line(left,y-27,right,y-27,C.light);
    lines.forEach((s,j)=>out+=text(s,left,y+j*25,mobile?20:24,C.ink,'start'));
    const labelY=y+(mobile?43:48)+(lines.length-1)*15;
    out+=group(text('Military-intervention topic',left,labelY,mobile?18:21,C.blue,'start'),1-q);
    out+=group(text(tags[i],left+lerp(25,0,q),labelY,mobile?19:22,i===0?C.blue:i===1?C.rust:C.muted,'start'),q);
    out+=line(left,labelY+12,left+lerp(275,i===0?85:i===1?115:163,q),labelY+12,i===0?C.blue:i===1?C.rust:C.muted,2);
  });
  return out;
}

export const evidenceChapter={
  id:'evidence',label:'Evidence',title:'What would establish the interpretation?',
  intro:'Finding a readable feature is a beginning. Predicting from it, changing it, and using it as a research measure require different kinds of evidence.',
  scenes:[
    {id:'probe',title:'Recoverable information need not be used',body:'Suppose a representation contains stance and speaker information. A probe can recover speaker identity even when the model’s prediction uses only stance. Changing the speaker coordinate leaves this model output fixed.',formula:'h=(h_1,h_2),\\qquad\\widehat y=h_1,\\qquad q(h)=h_2',detail:'Constructed example. A successful probe establishes recoverability by that probe on the tested distribution. Probe capacity, baselines, and held-out evaluation still matter.',visual:'Separate paths run from the stance coordinate to the original model output and from the speaker coordinate to a probe. Only the probe output changes when the speaker coordinate changes.',sources:[amnesic],draw:(t,ctx)=>routeDrawing(t,ctx,false)},
    {id:'intervene',title:'Intervene on the proposed mechanism',body:'Now change the stance coordinate. The output changes because this constructed model uses that coordinate. In a real network, test a specified intervention and check for unintended disruption of other computations.',formula:'h_1\\longmapsto h_1+\\delta\\quad\\Rightarrow\\quad\\widehat y\\longmapsto\\widehat y+\\delta',detail:'This is a causal effect inside the specified model under the specified intervention. It does not establish a causal effect of a political stance on an outcome in society.',visual:'The stance activation and original model score decrease together, while the speaker coordinate and its probe output remain fixed.',sources:[amnesic],draw:(t,ctx)=>routeDrawing(t,ctx,true)},
    {id:'published-feature',title:'A discovered feature can influence behavior',body:'In Claude 3 Sonnet, researchers identified a feature responsive to the Golden Gate Bridge. Artificially amplifying it shifted responses toward the bridge even for unrelated prompts. This provides evidence of influence under that intervention.',detail:'A schematic of a published experiment, not a model run on this page. Strong artificial activation does not by itself explain the model’s ordinary behavior.',visual:'An unrelated prompt stays fixed while a discovered bridge feature is amplified. Responses become bridge-focused. This schematic reports a published intervention; no numerical effect size is claimed.',sources:[scaling,goldenGate],draw:bridgeDrawing},
    {id:'measurement',title:'A feature label is a hypothesis',body:'All three passages mention military intervention, but they make different statements. A feature called “hawkishness” might detect the topic rather than endorsement. Validate the proposed construct on new examples, including opposition and quotation.',detail:'These passages are invented. A feature’s computational role and its validity as a social-science measure are separate questions. SAE dictionaries also need not be unique or complete.',visual:'Three invented statements share a military-intervention topic. As the scroll advances, they separate into support, opposition, and reported speech.',sources:[leask],draw:stanceDrawing}
  ]
};
