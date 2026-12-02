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
function mark(g,x,y,role,treated,opacity=1,r=3){
  const color=role==="estimate"?C.rust:role==="split"?C.blue:C.rule;
  const attrs={fill:"none",stroke:color,"stroke-width":1.5,opacity,"data-observation":"true"};
  if(treated)return add(g,"path",{d:`M${x-r},${y-r}L${x+r},${y+r}M${x-r},${y+r}L${x+r},${y-r}`,...attrs});
  return dot(g,x,y,r,attrs);
}
function scatter(g,p,points,{role=null,selected=null,opacity=1}={}){
  const {x,y}=scales(p);
  for(const a of points){
    if(role&&a.role!==role)continue;
    const selectedOpacity=selected&&!selected.has(a.id)?.13:1;
    mark(g,x(a.x1),y(a.x2),a.role,a.w===1,opacity*selectedOpacity,selected&&selected.has(a.id)?3.8:3);
  }
}
function assignmentKey(g,cx,y,size=13){
  // Treatment shape is independent of this tree's honesty assignment.
  mark(g,cx-90,y-4,"unused",true,1,3.5);
  text(g,cx-81,y,"Treated",{"font-size":size});
  mark(g,cx+5,y-4,"unused",false,1,3.5);
  text(g,cx+15,y,"Control",{"font-size":size});
}
function pairedLayout(w,h){
  const narrow=w<700,s=Math.max(82,Math.min(narrow?(w-72)/2:w*.30,h-(narrow?204:157)));
  return {narrow,left:{x:narrow?34:w*.25-s/2,y:32,s},right:{x:narrow?w/2+18:w*.75-s/2,y:32,s},stats:32+s+58};
}
function pairAxes(g,p,{narrow=false,yLabels=true}={}){
  const {x,y}=scales(p);
  box(g,p.x,p.y,p.s,p.s,{fill:"white",stroke:C.rule,"stroke-width":1});
  for(const v of [0,.5,1]){
    line(g,x(v),y(0),x(v),y(0)+3);
    text(g,x(v),y(0)+17,v,{anchor:"middle","font-size":narrow?11:13});
    if(yLabels)text(g,p.x-7,y(v)+4,v,{anchor:"end","font-size":narrow?11:13});
  }
}
function pairFrame(g,w,h,L,tree,{leftOpacity=1,rightOpacity=1,leftTitle,rightTitle}={}){
  const {left,right,narrow}=L;
  const lg=add(g,"g",{opacity:leftOpacity,"data-sample-panel":"split"});pairAxes(lg,left,{narrow});
  const rg=add(g,"g",{opacity:rightOpacity,"data-sample-panel":"estimate"});pairAxes(rg,right,{narrow,yLabels:!narrow});
  text(lg,left.x+left.s/2,16,leftTitle||(narrow?"Choose splits":"Choose splits · "+tree.splitCount),{anchor:"middle",fill:C.blue,"font-size":narrow?13:16});
  text(rg,right.x+right.s/2,16,rightTitle||(narrow?"Estimate effects":"Estimate effects · "+tree.estimationCount),{anchor:"middle",fill:C.rust,"font-size":narrow?13:16});
  const xx=left.x-(narrow?27:39),yy=left.y+left.s/2;
  text(lg,xx,yy,"Canvasser ideology",{anchor:"middle",fill:C.ink,"font-size":narrow?11:14,transform:`rotate(-90 ${xx} ${yy})`});
  if(narrow)text(g,w/2,left.y+left.s+37,"Voter ideology",{anchor:"middle",fill:C.ink,"font-size":12});
  else for(const [a,group] of [[left,lg],[right,rg]])text(group,a.x+a.s/2,a.y+a.s+38,"Voter ideology",{anchor:"middle",fill:C.ink});
  assignmentKey(g,w/2,h-3,narrow?12:13);
  return {left:lg,right:rg};
}
function cutLine(g,p,feature,value,{opacity=1,fraction=1,chosen=false}={}){
  const {x,y}=scales(p);
  // A neutral line avoids reusing sample color to encode a candidate threshold.
  if(feature===0)line(g,x(value),y(0),x(value),y(fraction),{stroke:C.ink,"stroke-width":2,opacity,"stroke-dasharray":chosen?undefined:"5 3"});
  else line(g,x(0),y(value),x(fraction),y(value),{stroke:C.ink,"stroke-width":2,opacity,"stroke-dasharray":chosen?undefined:"5 3"});
}
function sampleScene(g,w,h,p,tree,points){
  const L=pairedLayout(w,h),t=ease((p-.23)/.57),assigned=clamp(p/.2);
  pairFrame(g,w,h,L,tree,{rightOpacity:clamp(p/.2),leftTitle:p<.2?(L.narrow?"Tree subsample":"This tree’s subsample · "+tree.drawnCount):undefined});
  const a=scales(L.left),b=scales(L.right);
  for(const point of points.filter(a=>a.role!=="unused")){
    const travel=point.role==="estimate"?t:0;
    mark(g,mix(a.x(point.x1),b.x(point.x1),travel),mix(a.y(point.x2),b.y(point.x2),travel),assigned<.5?"unused":point.role,point.w===1,1,L.narrow?2.6:3.4);
  }
  if(p>.2&&p<.8&&!L.narrow){
    const yy=L.left.y+L.left.s*.5,x1=L.left.x+L.left.s+18,x2=L.right.x-18;
    line(g,x1,yy,x2,yy,{stroke:C.rust,"stroke-width":1.4});
    line(g,x2,yy,x2-7,yy-4,{stroke:C.rust});line(g,x2,yy,x2-7,yy+4,{stroke:C.rust});
  }
  const y=L.stats,cx=L.narrow?w/2:L.left.x+L.left.s/2;
  text(g,cx,y,L.narrow?`${tree.splitCount} choose splits · ${tree.estimationCount} estimate effects`:"Outcomes choose the branches",{anchor:"middle",fill:C.blue,"font-size":L.narrow?13:15});
  text(g,L.narrow?w/2:L.right.x+L.right.s/2,L.narrow?y+23:y,"Outcomes reserved until branches are fixed",{anchor:"middle",fill:C.rust,"font-size":L.narrow?12:15});
  return "One random subsample, two separate jobs. Each observation keeps its covariates and treatment assignment as it moves. A fixed subset is shown.";
}
function boundaries(g,p,T,count,activeId=null){
  const {x,y}=scales(p);
  for(const n of T.internal){
    const f=clamp(count-T.order.get(n.id));if(f<=0)continue;
    const [x0,x1,y0,y1]=n.rect,color=C.ink;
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
function splitScene(g,w,h,p,T,tree,data,points){
  const L=pairedLayout(w,h),{left,right,narrow,stats}=L,root=T.root,candidates=rootCandidates(data,tree);
  // Transfer attention only once the cut is fixed. Restore estimation first,
  // then quiet the split sample; reversing scroll restores the earlier focus.
  const rightOpacity=mix(.2,1,ease((p-.62)/.08));
  const leftOpacity=mix(1,.25,ease((p-.70)/.08));
  const panels=pairFrame(g,w,h,L,tree,{leftOpacity,rightOpacity});
  scatter(panels.left,left,points,{role:"split",opacity:.8});
  scatter(panels.right,right,points,{role:"estimate",opacity:.75});
  const search=clamp(p/.62),sweeping=search<.75;
  const raw=sweeping?mix(.12,.88,search/.75):mix(.88,root.cut,ease((search-.75)/.25));
  const candidate=nearestCandidate(candidates,root.feature,search>=1?root.cut:raw),value=candidate?.cut??root.cut;
  const chosen=p>=.62,copy=ease((p-.65)/.13),reveal=ease((p-.80)/.12);
  cutLine(panels.left,left,root.feature,value,{chosen});
  if(copy>0)cutLine(panels.right,right,root.feature,root.cut,{chosen:true,fraction:copy});
  const threshold=featureName(root.feature)+" ≤ "+cutText(value)+(chosen?" · chosen":" · candidate");
  const cx=narrow?w/2:left.x+left.s/2;
  text(panels.left,cx,stats,threshold,{anchor:"middle",fill:C.blue,"font-size":narrow?13:16});
  if(candidate){
    const total=candidate.nLeft+candidate.nRight,a=candidate.nLeft/total,b=candidate.nRight/total,gap=Math.abs(candidate.meanLeft-candidate.meanRight);
    text(panels.left,cx,stats+(narrow?18:23),`Mean signal: ${effectText(candidate.meanLeft)} | ${effectText(candidate.meanRight)}`,{anchor:"middle","font-size":narrow?12:14});
    text(panels.left,cx,stats+(narrow?36:46),`Score = ${a.toFixed(3)} × ${b.toFixed(3)} × ${gap.toFixed(3)}² ≈ ${Number(candidate.gain).toPrecision(3)}`,{anchor:"middle",fill:C.blue,"font-size":narrow?12:14});
  }
  const means=add(panels.right,"g",{opacity:reveal,"data-heldout-means":"true"});
  const children=[T.nodes.get(root.left),T.nodes.get(root.right)];
  const yy=narrow?stats+58:stats,cxR=narrow?w/2:right.x+right.s/2;
  text(means,cxR,yy,narrow?"Fixed cut: treated − control":"Fixed cut · treated mean − control mean",{anchor:"middle",fill:C.rust,"font-size":narrow?12:14});
  children.forEach((node,i)=>{
    const label=featureName(root.feature)+(i===0?" ≤ ":" > ")+cutText(root.cut);
    const arithmetic=Number(node.treatedMean).toFixed(3)+" − "+Number(node.controlMean).toFixed(3)+" = "+effectText(node.estimate);
    text(means,cxR,yy+(narrow?17:23)*(i+1),label+":  "+arithmetic,{anchor:"middle",fill:C.rust,"font-size":narrow?11.5:14});
  });
  if(!chosen)text(panels.right,right.x+right.s/2,right.y+right.s*.55,"Reserved",{anchor:"middle",fill:C.rust,"font-size":narrow?14:19,"paint-order":"stroke",stroke:"white","stroke-width":5});
  return "Only the blue sample scores cuts: left share × right share × squared difference in mean effect signals. After the cut is fixed, the rust sample estimates each region’s effect.";
}
function growScene(g,w,h,p,T,tree,points){
  const L=pairedLayout(w,h),{left,right,narrow}=L;
  pairFrame(g,w,h,L,tree);scatter(g,left,points,{role:"split",opacity:.7});scatter(g,right,points,{role:"estimate",opacity:.7});
  // The first cut was fixed in the preceding scene. Grow only the remaining
  // branches here, copying each one after it is chosen from the split sample.
  const remaining=Math.max(0,T.internal.length-1),q=p*remaining;
  const leftCount=1+Math.min(remaining,q*1.25),rightCount=1+Math.min(remaining,Math.max(0,(q-.2)*1.25));
  boundaries(g,left,T,leftCount);boundaries(g,right,T,rightCount);
  text(g,narrow?w/2:left.x+left.s/2,L.stats,"Search inside the blue parent region",{anchor:"middle",fill:C.blue,"font-size":narrow?13:15});
  text(g,narrow?w/2:right.x+right.s/2,L.stats+(narrow?22:0),"Copy each fixed cut to the rust sample",{anchor:"middle",fill:C.rust,"font-size":narrow?13:15});
  return "The estimation outcomes never choose a later split. Every copied boundary stays within the same parent region in both boxes.";
}

export function drawTreeScene(svg,width,height,progress,mode,data){
  svg.replaceChildren();
  const p=clamp(progress),tree=data.trees?.[0];
  if(!tree?.nodes?.length)throw Error("A fitted tree is required for the tree scenes");
  const T=topology(tree),target=data.target||{x1:.72,x2:.25},path=targetPath(tree,T,target),leaf=T.nodes.get(path.at(-1));
  const points=pointsFor(data),narrow=width<700;
  const leafSequence=mode==="honesty"||mode==="leaf-effects";
  const side=mode==="truth"||(narrow&&leafSequence)?Math.max(100,Math.min(width-87,height-92)):narrow?Math.max(100,Math.min(width-87,height-170)):Math.min(height-92,width*.42);
  const panel={x:narrow||mode==="truth"?(width-side)/2+13:64,y:26,s:side};
  const right=narrow?{x:8,y:panel.y+side+65,w:width-16,h:90}:{x:panel.x+side+65,y:24,w:width-panel.x-side-85,h:height-65};
  // Hold both the feature box and tree nodes fixed when leaf effects appear.
  const leafTree={x:right.x,y:58,w:right.w,h:height-180};
  const scale=scales(panel),splitCount=mode==="grow"?clamp(p)*T.internal.length:["honesty","leaf-effects","target","weights"].includes(mode)?T.internal.length:0;
  if(mode==="sample")return sampleScene(svg,width,height,p,tree,points);
  if(mode==="split")return splitScene(svg,width,height,p,T,tree,data,points);
  if(mode==="grow")return growScene(svg,width,height,p,T,tree,points);
  axes(svg,panel);
  if(mode==="truth"){
    surface(svg,panel);
    return "Ideology runs from left-wing (0) to right-wing (1). More left-wing voters have larger effects.";
  }
  if(mode==="honesty"){
    // Continue from the two feature boxes, bringing the estimation box forward
    // while the equivalent tree appears. No observations start in a fake grid.
    svg.replaceChildren();
    const L=pairedLayout(width,height),t=ease(p/.7);
    const fading=add(svg,"g",{opacity:1-ease(p/.25)});
    pairFrame(fading,width,height,L,tree);scatter(fading,L.left,points,{role:"split",opacity:.7});boundaries(fading,L.left,T,T.internal.length);
    const moving={x:mix(L.right.x,panel.x,t),y:mix(L.right.y,panel.y,t),s:mix(L.right.s,panel.s,t)};
    axes(svg,moving);scatter(svg,moving,points,{role:"estimate",opacity:.8});boundaries(svg,moving,T,T.internal.length);
    const g=add(svg,"g",{opacity:ease((p-.55)/.45)});
    if(!narrow)drawTree(g,T,leafTree,splitCount,{leafCounts:true});
    return "The fixed partitions assign every reserved observation to a leaf. Treatment and outcome stay with each observation; × is treated, ○ is control.";
  }
  if(mode==="leaf-effects"){
    text(svg,panel.x,panel.y-13,"Estimated CATE · score points",{fill:C.ink,"font-size":narrow?13:14});
    const reveals=new Map(T.leaves.map((n,i)=>[n.id,ease(clamp(p*T.leaves.length-i))]));
    for(const n of T.leaves){
      region(svg,panel,n.rect,{fill:C.blue,"fill-opacity":reveals.get(n.id)*(.03+.28*clamp(n.estimate/2))});
    }
    scatter(svg,panel,points,{role:"estimate",opacity:.8*(1-p)});
    boundaries(svg,panel,T,splitCount);
    for(const n of T.leaves){
      const [x0,x1,y0,y1]=n.rect,cx=scale.x((x0+x1)/2),cy=scale.y((y0+y1)/2),opacity=reveals.get(n.id);
      text(svg,cx,cy,effectText(n.estimate),{anchor:"middle",fill:C.blue,"font-size":narrow?17:22,opacity});
      text(svg,cx,cy+22,"n = "+num((n.estimationIds||[]).length),{anchor:"middle","font-size":12,opacity});
      if(narrow)text(svg,cx,cy-23,Number(n.treatedMean).toFixed(2)+" − "+Number(n.controlMean).toFixed(2),{anchor:"middle","font-size":11.5,opacity});
    }
    if(!narrow){
      text(svg,right.x+right.w/2,21,"Treated mean − control mean",{anchor:"middle",fill:C.ink});
      const pos=drawTree(svg,T,leafTree,splitCount,{leafCounts:true});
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
