// Every displayed cut, leaf, and membership comes from the exported GRF tree.
const NS = "http://www.w3.org/2000/svg";
const C = {blue:"#234e70",rust:"#a54f32",ink:"#242424",muted:"#606060",rule:"#767676",light:"#dedede",pale:"#eff3f6"};
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
const mix=(a,b,t)=>a+(b-a)*t;
const ease=t=>{t=clamp(t);return t*t*(3-2*t);};
const num=n=>Number(n).toLocaleString("en-US");
const cutText=n=>Number(n).toFixed(2);
const effectText=n=>(n>=0?"+":"−")+Math.abs(n).toFixed(3);
const featureName=f=>f===0?"Voter":"Canvasser";
function add(g,tag,attrs={},value){
  const e=document.createElementNS(NS,tag);
  for(const [k,v] of Object.entries(attrs))if(v!==undefined)e.setAttribute(k,v);
  if(value!==undefined)e.textContent=value;
  g.append(e);return e;
}
function text(g,x,y,value,opts={}){
  const attrs={x,y,fill:C.muted,"font-family":"Arial,Helvetica,sans-serif","font-size":14,"text-anchor":opts.anchor||"start",...opts};
  attrs.style=`font-family:${attrs["font-family"]};font-size:${attrs["font-size"]}px;fill:${attrs.fill};`;
  return add(g,"text",attrs,value);
}
function line(g,x1,y1,x2,y2,opts={}){return add(g,"line",{x1,y1,x2,y2,stroke:C.rule,"stroke-width":1.2,...opts});}
function box(g,x,y,w,h,opts={}){return add(g,"rect",{x,y,width:Math.max(0,w),height:Math.max(0,h),fill:"white",...opts});}
function dot(g,x,y,r=3,opts={}){return add(g,"circle",{cx:x,cy:y,r,fill:C.blue,...opts});}

function topology(tree){
  const nodes=new Map(tree.nodes.map(n=>[n.id,{...n}]));
  const root=nodes.get(tree.root??tree.nodes[0]?.id);
  const isLeaf=n=>n.feature===null||n.feature===undefined||n.left===null||n.left===undefined||n.left===n.id;
  const internal=[],leaves=[];
  function visit(node,rect,depth,parent){
    if(!node)return;
    node.rect=node.rect||rect;node.depth=depth;node.parent=parent;
    if(isLeaf(node)){node.isLeaf=true;leaves.push(node);return;}
    node.isLeaf=false;internal.push(node);
    const [x0,x1,y0,y1]=node.rect;
    visit(nodes.get(node.left),node.feature===0?[x0,node.cut,y0,y1]:[x0,x1,y0,node.cut],depth+1,node.id);
    visit(nodes.get(node.right),node.feature===0?[node.cut,x1,y0,y1]:[x0,x1,node.cut,y1],depth+1,node.id);
  }
  visit(root,[0,1,0,1],0,null);
  internal.sort((a,b)=>a.depth-b.depth||a.id-b.id);
  const order=new Map(internal.map((n,i)=>[n.id,i]));
  return {nodes,root,internal,leaves,order,maxDepth:Math.max(1,...Array.from(nodes.values(),n=>n.depth||0))};
}
function targetPath(tree,T,target){
  const path=[];let n=T.root;
  while(n){path.push(n.id);if(n.isLeaf)break;n=T.nodes.get((n.feature===0?target.x1:target.x2)<=n.cut?n.left:n.right);}
  return path;
}
function scales(panel){return {x:v=>panel.x+v*panel.s,y:v=>panel.y+(1-v)*panel.s};}
function axes(g,p){
  const {x,y}=scales(p);
  box(g,p.x,p.y,p.s,p.s,{fill:"white",stroke:C.rule,"stroke-width":1});
  for(const a of [0,.5,1]){
    line(g,x(a),y(0),x(a),y(0)+4);text(g,x(a),y(0)+20,a.toFixed(a===.5?1:0),{anchor:"middle"});
    line(g,x(0)-4,y(a),x(0),y(a));text(g,x(0)-9,y(a)+4,a.toFixed(a===.5?1:0),{anchor:"end"});
  }
  text(g,p.x+p.s/2,y(0)+42,"Voter ideology",{anchor:"middle",fill:C.ink});
  text(g,p.x-43,p.y+p.s/2,"Canvasser ideology",{anchor:"middle",fill:C.ink,transform:`rotate(-90 ${p.x-43} ${p.y+p.s/2})`});
}
function surface(g,p){
  const {x,y}=scales(p),fills=["#8ba9bf","#dbe5ed","#fff"];
  for(let k=0;k<3;k++){
    box(g,x(k/3),y(1),p.s/3,p.s,{fill:fills[k]});
    if(k)line(g,x(k/3),y(0),x(k/3),y(1),{stroke:C.rule,"stroke-dasharray":"3 4"});
    text(g,x((k+.5)/3),y(.78),k===2?"0":"+"+(2-k),{anchor:"middle",fill:C.blue,"font-size":22});
  }
  text(g,p.x,p.y-13,"True CATE · score points",{fill:C.ink});
}
function memberIds(node,key){return new Set(node?.[key]||[]);}
function pointsFor(data){
  const points=data.points||[];
  // The exporter may supply a compact display sample. Otherwise select an even,
  // reproducible slice; geometry and all numerical weights still use the full fit.
  if(points.length<=180)return points;
  return Array.from({length:180},(_,i)=>points[Math.floor(i*(points.length-1)/179)]);
}
function mark(g,x,y,role,opacity=1,r=2.6){
  if(role==="estimate")return box(g,x-r,y-r,2*r,2*r,{fill:"white",stroke:C.rust,"stroke-width":1.4,opacity});
  return dot(g,x,y,r,{fill:role==="split"?C.blue:C.rule,opacity});
}
function scatter(g,p,points,{role=null,selected=null,opacity=1}={}){
  const {x,y}=scales(p);
  for(const a of points){
    if(role&&a.role!==role)continue;
    const selectedOpacity=selected&&!selected.has(a.id)?.13:1;
    mark(g,x(a.x1),y(a.x2),a.role,opacity*selectedOpacity,selected&&selected.has(a.id)?3.1:2.4);
  }
}
function boundaries(g,p,T,count,activeId=null){
  const {x,y}=scales(p);
  for(const n of T.internal){
    const f=clamp(count-T.order.get(n.id));if(f<=0)continue;
    const [x0,x1,y0,y1]=n.rect,color=n.id===activeId?C.rust:C.blue;
    if(n.feature===0)line(g,x(n.cut),y(y0),x(n.cut),y(mix(y0,y1,f)),{stroke:color,"stroke-width":n.id===activeId?2.8:1.8});
    else line(g,x(x0),y(n.cut),x(mix(x0,x1,f)),y(n.cut),{stroke:color,"stroke-width":n.id===activeId?2.8:1.8});
  }
}
function region(g,p,rect,opts={}){
  const {x,y}=scales(p),[x0,x1,y0,y1]=rect;
  return box(g,x(x0),y(y1),(x1-x0)*p.s,(y1-y0)*p.s,{fill:C.rust,"fill-opacity":.1,...opts});
}
function positions(T,r){
  const pos=new Map(),leafN=T.leaves.length;
  T.leaves.forEach((n,i)=>pos.set(n.id,{x:r.x+(i+.5)*r.w/leafN,y:r.y+n.depth*r.h/T.maxDepth}));
  function place(n){if(pos.has(n.id))return pos.get(n.id);const a=place(T.nodes.get(n.left)),b=place(T.nodes.get(n.right));const q={x:(a.x+b.x)/2,y:r.y+n.depth*r.h/T.maxDepth};pos.set(n.id,q);return q;}
  place(T.root);return pos;
}
function drawTree(g,T,r,count,{path=[],pathProgress=1,activeId=null,leafCounts=false}={}){
  const pos=positions(T,r),pathIndex=new Map(path.map((id,i)=>[id,i]));
  for(const n of T.nodes.values()){
    const q=pos.get(n.id);if(!q)continue;
    const parent=T.nodes.get(n.parent),parentStage=parent?clamp(count-T.order.get(parent.id)):1;
    if(parentStage<=0)continue;
    if(parent){
      const start=pos.get(parent.id),frac=ease(parentStage),end={x:mix(start.x,q.x,frac),y:mix(start.y,q.y,frac)};
      line(g,start.x,start.y,end.x,end.y,{stroke:C.light,"stroke-width":1.6});
      if(pathIndex.has(n.id)){
        const a=clamp(pathProgress*(path.length-1)-(pathIndex.get(n.id)-1));
        if(a>0)line(g,start.x,start.y,mix(start.x,q.x,a),mix(start.y,q.y,a),{stroke:C.rust,"stroke-width":2.8});
      }
    }
    const highlight=n.id===activeId||pathIndex.has(n.id)&&pathProgress*(path.length-1)>=pathIndex.get(n.id);
    const color=highlight?C.rust:C.blue;
    if(n.isLeaf){
      box(g,q.x-5,q.y-5,10,10,{fill:highlight?C.rust:"white",stroke:color,"stroke-width":1.7,opacity:parentStage});
      if(leafCounts)text(g,q.x,q.y+24,"n = "+num((n.estimationIds||[]).length),{anchor:"middle",fill:color,opacity:parentStage});
    }else{
      dot(g,q.x,q.y,5,{fill:"white",stroke:color,"stroke-width":1.7,opacity:parentStage});
      text(g,q.x,q.y-14,featureName(n.feature)+" ≤ "+cutText(n.cut),{anchor:"middle",fill:color,opacity:parentStage});
    }
  }
  return pos;
}
function compactTree(g,T,p,count,path,mode,area){
  // A small viewport follows one actual branch instead of shrinking an entire
  // tree to unreadable text. The whole partition remains visible above it.
  const id=mode==="grow"?T.internal[Math.min(T.internal.length-1,Math.max(0,Math.ceil(count)-1))]?.id:T.root.id;
  const node=mode==="target"||mode==="weights"?T.nodes.get(path[Math.min(path.length-1,Math.floor(p*(path.length-1)))]):T.nodes.get(id);
  const cx=area.x+area.w/2,cy=area.y+24;
  if(!node)return;
  if(node.isLeaf){
    box(g,cx-5,cy-5,10,10,{fill:C.rust});text(g,cx,cy+26,"Target leaf · "+num((node.estimationIds||[]).length)+" neighbors",{anchor:"middle",fill:C.ink});return;
  }
  text(g,cx,area.y+4,featureName(node.feature)+" ≤ "+cutText(node.cut),{anchor:"middle",fill:C.blue});
  dot(g,cx,cy,4,{fill:"white",stroke:C.blue,"stroke-width":1.5});
  const left=area.x+area.w*.26,right=area.x+area.w*.74,by=cy+32;
  line(g,cx,cy,left,by,{stroke:path.includes(node.left)?C.rust:C.rule});
  line(g,cx,cy,right,by,{stroke:path.includes(node.right)?C.rust:C.rule});
  dot(g,left,by,3,{fill:path.includes(node.left)?C.rust:C.blue});dot(g,right,by,3,{fill:path.includes(node.right)?C.rust:C.blue});
  text(g,left,by+19,"Yes",{anchor:"middle"});text(g,right,by+19,"No",{anchor:"middle"});
}
function rootCandidates(data,tree){return tree.rootCandidates||data.rootCandidates||[];}
function nearestCandidate(candidates,f,value){
  return candidates.filter(c=>c.feature===f&&c.eligible!==false).reduce((best,c)=>!best||Math.abs(c.cut-value)<Math.abs(best.cut-value)?c:best,null);
}
function splitSearch(g,p,T,tree,data,progress,r,narrow){
  const root=T.root,candidates=rootCandidates(data,tree),{x,y}=scales(p);
  const sweeping=progress<.72,raw=sweeping?mix(.12,.88,progress/.72):mix(.88,root.cut,ease((progress-.72)/.28));
  const candidate=nearestCandidate(candidates,root.feature,raw),value=candidate?.cut??raw;
  const signed=v=>(v>=0?"+":"−")+Math.abs(v).toFixed(3);
  const shares=candidate?[candidate.nLeft/(candidate.nLeft+candidate.nRight),candidate.nRight/(candidate.nLeft+candidate.nRight)]:null;
  const gap=candidate?Math.abs(candidate.meanLeft-candidate.meanRight):0;
  const arithmetic=candidate?`${shares[0].toFixed(3)} × ${shares[1].toFixed(3)} × ${gap.toFixed(3)}² ≈ ${Number(candidate.gain).toPrecision(3)}`:"";
  if(root.feature===0)line(g,x(value),y(0),x(value),y(1),{stroke:C.rust,"stroke-width":2.4});
  else line(g,x(0),y(value),x(1),y(value),{stroke:C.rust,"stroke-width":2.4});
  if(narrow){
    text(g,r.x+r.w/2,r.y+9,featureName(root.feature)+" ≤ "+cutText(value)+(progress>=.99?" · chosen":""),{anchor:"middle",fill:C.rust});
    if(candidate){
      text(g,r.x+r.w/2,r.y+35,`Mean effect signal: ${signed(candidate.meanLeft)} | ${signed(candidate.meanRight)}`,{anchor:"middle","font-size":13});
      text(g,r.x+r.w/2,r.y+61,arithmetic,{anchor:"middle","font-size":12.5,fill:C.blue});
    }
    return;
  }
  const plot={x:r.x+27,y:r.y+25,w:r.w-45,h:145};
  const max=Math.max(1e-12,...candidates.map(c=>c.gain||0));
  text(g,plot.x,plot.y-15,"Split score · gradient approximation",{fill:C.ink});
  line(g,plot.x,plot.y+plot.h,plot.x+plot.w,plot.y+plot.h);
  line(g,plot.x,plot.y,plot.x,plot.y+plot.h);
  text(g,plot.x-7,plot.y+plot.h+4,"0",{anchor:"end"});
  text(g,plot.x-7,plot.y+4,max.toPrecision(2),{anchor:"end"});
  for(const f of [0,1]){
    const series=candidates.filter(c=>c.feature===f&&c.eligible!==false).sort((a,b)=>a.cut-b.cut);
    if(!series.length)continue;
    const d=series.map((c,i)=>(i?"L":"M")+(plot.x+c.cut*plot.w)+","+(plot.y+plot.h*(1-c.gain/max))).join(" ");
    add(g,"path",{d,fill:"none",stroke:f===0?C.blue:C.rust,"stroke-width":2,"stroke-dasharray":f===0?undefined:"5 4"});
  }
  for(const v of [0,.5,1])text(g,plot.x+v*plot.w,plot.y+plot.h+22,v,{anchor:"middle"});
  text(g,plot.x+plot.w/2,plot.y+plot.h+43,"Candidate threshold",{anchor:"middle"});
  if(candidate){
    const gy=plot.y+plot.h*(1-candidate.gain/max);
    dot(g,plot.x+candidate.cut*plot.w,gy,4,{fill:C.rust,stroke:"white","stroke-width":1});
  }
  const chosen=progress>=.99;
  text(g,r.x+r.w/2,r.y+244,featureName(root.feature)+" ≤ "+cutText(value)+(chosen?" · chosen":""),{anchor:"middle",fill:C.blue,"font-size":19});
  if(candidate){
    text(g,r.x+r.w/2,r.y+274,`Mean effect signal: left ${signed(candidate.meanLeft)} · right ${signed(candidate.meanRight)}`,{anchor:"middle"});
    text(g,r.x+r.w/2,r.y+302,"Score = "+arithmetic,{anchor:"middle","font-size":14,fill:C.blue});
  }
}

export function drawTreeScene(svg,width,height,progress,mode,data){
  svg.replaceChildren();
  const p=clamp(progress),tree=data.trees?.[0];
  if(!tree?.nodes?.length)throw Error("A fitted tree is required for the tree scenes");
  const T=topology(tree),target=data.target||{x1:.72,x2:.25},path=targetPath(tree,T,target),leaf=T.nodes.get(path.at(-1));
  const points=pointsFor(data),narrow=width<700;
  const side=mode==="truth"||(narrow&&mode==="leaf-effects")?Math.max(100,Math.min(width-87,height-92)):narrow?Math.max(100,Math.min(width-87,height-170)):Math.min(height-92,width*.42);
  const panel={x:narrow||mode==="truth"?(width-side)/2+13:64,y:26,s:side};
  const right=narrow?{x:8,y:panel.y+side+65,w:width-16,h:90}:{x:panel.x+side+65,y:24,w:width-panel.x-side-85,h:height-65};
  const scale=scales(panel),splitCount=mode==="grow"?clamp(p)*T.internal.length:["honesty","leaf-effects","target","weights"].includes(mode)?T.internal.length:0;
  axes(svg,panel);
  if(mode==="truth"){
    surface(svg,panel);
    return "Ideology runs from left-wing (0) to right-wing (1). More left-wing voters have larger effects.";
  }
  if(mode==="sample"){
    const est=points.filter(a=>a.role==="estimate"),t=ease(p);
    if(narrow){
      for(const a of points)mark(svg,scale.x(a.x1),scale.y(a.x2),a.role,a.role==="unused"?mix(1,.12,t):mix(.25,1,t),2.6);
      text(svg,width/2,right.y+15,"Circles: choose splits",{anchor:"middle",fill:C.blue});
      text(svg,width/2,right.y+43,"Squares: estimate effects",{anchor:"middle",fill:C.rust});
      return "Honesty: this tree uses 600 observations for splitting and a separate 600 for estimation.";
    }
    for(const a of points.filter(a=>a.role!=="estimate"))mark(svg,scale.x(a.x1),scale.y(a.x2),a.role,a.role==="unused"?mix(1,.12,t):1,2.4);
    const cols=narrow?14:Math.max(8,Math.floor(right.w/13));
    est.forEach((a,i)=>{
      const destX=right.x+12+(i%cols)*13,destY=right.y+65+Math.floor(i/cols)*13;
      mark(svg,mix(scale.x(a.x1),destX,t),mix(scale.y(a.x2),destY,t),"estimate",1,2.8);
    });
    text(svg,right.x+(narrow?right.w/2:0),right.y+21,"Reserve for leaf estimation",{anchor:narrow?"middle":"start",fill:C.rust});
    if(!narrow){
      text(svg,right.x,right.y+42,"Their outcomes do not choose this tree’s splits.");
      text(svg,right.x,right.y+right.h-35,"A fixed display sample is shown.");
    }
    return "Honesty: this tree uses 600 observations for splitting and a separate 600 for estimation.";
  }
  if(mode==="split"){
    scatter(svg,panel,points,{role:"split",opacity:.55});
    splitSearch(svg,panel,T,tree,data,p,right,narrow);
    return "Signal = (treatment − parent’s treated share) × (outcome − parent’s mean for that treatment arm). Score = left share × right share × squared difference in mean signals.";
  }
  if(mode==="grow"){
    scatter(svg,panel,points,{role:"split",opacity:.35});
    const active=T.internal[Math.min(T.internal.length-1,Math.max(0,Math.floor(splitCount)))]?.id;
    boundaries(svg,panel,T,splitCount,active);
    if(narrow)compactTree(svg,T,p,splitCount,[],mode,right);
    else drawTree(svg,T,{x:right.x,y:58,w:right.w,h:height-125},splitCount,{activeId:active});
    return "Each new cut stays inside its parent region. The square and tree show the same fitted splits.";
  }
  if(mode==="honesty"){
    boundaries(svg,panel,T,splitCount);
    const t=ease(p),est=points.filter(a=>a.role==="estimate");
    est.forEach((a,i)=>{
      const startX=narrow?panel.x+(i%12)*panel.s/11:right.x+(i%12)*12,startY=narrow?right.y+45+Math.floor(i/12)*9:right.y+30+Math.floor(i/12)*12;
      mark(svg,mix(startX,scale.x(a.x1),t),mix(startY,scale.y(a.x2),t),"estimate",.3+.7*t,2.7);
    });
    if(narrow)text(svg,width/2,right.y+14,"Fixed branches · fresh leaf observations",{anchor:"middle",fill:C.ink});
    else drawTree(svg,T,{x:right.x,y:58,w:right.w,h:height-125},splitCount,{leafCounts:p>.85});
    return "Each leaf retains its estimation observations, including their treatment assignments and outcomes.";
  }
  if(mode==="leaf-effects"){
    text(svg,panel.x,panel.y-13,"Estimated CATE · score points",{fill:C.ink,"font-size":narrow?13:14});
    const reveals=new Map(T.leaves.map((n,i)=>[n.id,ease(clamp(p*T.leaves.length-i))]));
    for(const n of T.leaves){
      region(svg,panel,n.rect,{fill:C.blue,"fill-opacity":reveals.get(n.id)*(.03+.28*clamp(n.estimate/2))});
    }
    scatter(svg,panel,points,{role:"estimate",opacity:.3*(1-p)});
    boundaries(svg,panel,T,splitCount);
    for(const n of T.leaves){
      const [x0,x1,y0,y1]=n.rect,cx=scale.x((x0+x1)/2),cy=scale.y((y0+y1)/2),opacity=reveals.get(n.id);
      text(svg,cx,cy,effectText(n.estimate),{anchor:"middle",fill:C.blue,"font-size":narrow?17:22,opacity});
      text(svg,cx,cy+22,"n = "+num((n.estimationIds||[]).length),{anchor:"middle","font-size":12,opacity});
      if(narrow)text(svg,cx,cy-23,Number(n.treatedMean).toFixed(2)+" − "+Number(n.controlMean).toFixed(2),{anchor:"middle","font-size":11.5,opacity});
    }
    if(!narrow){
      text(svg,right.x+right.w/2,21,"Treated mean − control mean",{anchor:"middle",fill:C.ink});
      const pos=drawTree(svg,T,{x:right.x,y:58,w:right.w,h:height-180},splitCount,{leafCounts:true});
      for(const n of T.leaves){
        const q=pos.get(n.id);
        text(svg,q.x,q.y+47,Number(n.treatedMean).toFixed(3)+" − "+Number(n.controlMean).toFixed(3),{anchor:"middle","font-size":13,opacity:reveals.get(n.id)});
        text(svg,q.x,q.y+70,"= "+effectText(n.estimate),{anchor:"middle",fill:C.blue,"font-size":20,opacity:reveals.get(n.id)});
      }
    }
    return "Leaf CATE = treated mean − control mean, using only the reserved estimation observations. Displayed arithmetic is rounded.";
  }
  if(mode==="target"||mode==="weights"){
    const estIds=memberIds(leaf,"estimationIds"),travel=mode==="weights"?1:ease(p);
    const activeNode=T.nodes.get(path[Math.min(path.length-1,Math.floor(travel*(path.length-1)))]);
    region(svg,panel,activeNode.rect,{"fill-opacity":.12});
    boundaries(svg,panel,T,splitCount);
    scatter(svg,panel,points,{role:"estimate",selected:mode==="weights"?estIds:null,opacity:.8});
    if(narrow){
      compactTree(svg,T,travel,splitCount,path,mode,right);
      if(mode==="weights"){
        text(svg,width/2,right.y+76,"Weight per neighbor: 1/"+num(estIds.size),{anchor:"middle",fill:C.rust});
      }
    }else{
      drawTree(svg,T,{x:right.x,y:58,w:right.w,h:height-155},splitCount,{path,pathProgress:travel,leafCounts:true});
      if(mode==="weights"){
        text(svg,right.x+right.w/2,height-48,"Weight per neighbor: 1/"+num(estIds.size),{anchor:"middle",fill:C.rust,"font-size":19});
        text(svg,right.x+right.w/2,height-22,"All other observations: 0",{anchor:"middle"});
      }
    }
    return mode==="weights"?"Equal weights within the target’s leaf; zero elsewhere. The forest averages these observation weights across trees.":"The target follows the fitted rules. Its terminal region identifies this tree’s estimation neighbors.";
  }
  throw Error("Unknown tree scene: "+mode);
}
