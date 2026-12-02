// Forest prediction is built from observation weights, not averaged tree CATEs.
const NS="http://www.w3.org/2000/svg";
const BLUE="#234e70", RUST="#a54f32", INK="#242424", MUTED="#606060", RULE="#d6d6d6";
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const ease=x=>{x=clamp(x);return x*x*(3-2*x);};
const mix=(a,b,t)=>a+(b-a)*t;
const num=(x,d=3)=>Number(x).toFixed(d);
function el(g,tag,attrs={},text){const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;g.append(n);return n;}
function label(g,x,y,text,anchor="start",color=INK,size=14){return el(g,"text",{x,y,"text-anchor":anchor,style:`fill:${color};font-size:${size}px`},text);}
function line(g,x1,y1,x2,y2,color=RULE,width=1,dash){return el(g,"line",{x1,y1,x2,y2,stroke:color,"stroke-width":width,...(dash?{"stroke-dasharray":dash}:{})});}
function diamond(g,x,y,r=5){return el(g,"path",{d:`M${x},${y-r}l${r},${r} -${r},${r} -${r},-${r}Z`,fill:RUST,stroke:"white","stroke-width":1.5});}
function arrow(g,x1,y1,x2,y2,progress,color=BLUE){
  const t=clamp(progress),xx=mix(x1,x2,t),yy=mix(y1,y2,t);
  line(g,x1,y1,xx,yy,color,1.5);
  if(t>.02){
    const angle=Math.atan2(y2-y1,x2-x1),back=7;
    line(g,xx,yy,xx-back*Math.cos(angle-.5),yy-back*Math.sin(angle-.5),color,1.5);
    line(g,xx,yy,xx-back*Math.cos(angle+.5),yy-back*Math.sin(angle+.5),color,1.5);
  }
}
function adjustmentScene(svg,w,h,p){
  const narrow=w<700,t=ease(clamp(p/.5)),flow=ease(clamp((p-.35)/.65));
  const left=narrow?16:w*.1,right=narrow?w-16:w*.9;
  const rawX=narrow?left+15:w*.27,finalX=narrow?left+43:w*.32;
  const predictionX=narrow?w*.48:w*.58;
  const row1=narrow?49:h*.18,row2=narrow?122:h*.42;
  const formulaSize=narrow?26:32,small=narrow?12.5:14;
  label(svg,left,narrow?16:22,"Inputs before growing the trees","start",MUTED,narrow?14:16);
  [
    {y:row1,raw:"Y",subtract:"− m̂(X)",definition:"m̂(X): predicted outcome"},
    {y:row2,raw:"W",subtract:"− ê(X)",definition:"ê(X): predicted treatment probability"}
  ].forEach(row=>{
    label(svg,rawX,row.y,row.raw,"start",BLUE,formulaSize);
    const term=label(svg,mix(predictionX,finalX,t),row.y,row.subtract,"start",RUST,formulaSize);
    term.setAttribute("opacity",.15+.85*t);
    label(svg,left,row.y+25,row.definition,"start",MUTED,small);
  });
  // As adjustment is introduced, its outputs enter tree growth. At p=1 the
  // complete route remains visible for reduced-motion readers.
  const pipelineY=narrow?row2+69:h*.64;
  const g=el(svg,"g",{opacity:.15+.85*flow});
  if(narrow){
    arrow(g,w/2,row2+36,w/2,pipelineY-21,flow);
    label(g,w/2,pipelineY,"Grow trees using the residuals","middle",BLUE,14);
    label(g,w/2,pipelineY+28,"Average the new neighbor weights","middle",BLUE,14);
    label(g,w/2,pipelineY+56,"Fit a weighted residual regression","middle",BLUE,14);
    label(g,w/2,pipelineY+83,"With intercept: slope = CATE","middle",RUST,16);
  }else{
    const centers=[w*.2,w*.5,w*.8],labels=["Grow trees","Average neighbor weights","Fit a weighted regression"];
    arrow(g,(rawX+finalX)/2,row2+35,centers[0],pipelineY-23,flow);
    labels.forEach((text,i)=>label(g,centers[i],pipelineY,text,"middle",BLUE,16));
    for(let i=0;i<2;i++)arrow(g,centers[i]+(i===0?65:112),pipelineY-5,centers[i+1]-(i===0?112:108),pipelineY-5,clamp(flow*2-i));
    label(g,w/2,pipelineY+47,"Regress residual outcome on residual treatment","middle",RUST,19);
    label(g,w/2,pipelineY+75,"Include an intercept; the weighted slope is the CATE.","middle",MUTED,14);
  }
  return "Here, randomization makes e(X) known and constant; outcome adjustment can improve precision. Residualization precedes tree growth and can change the splits and weights.";
}
function curveScene(svg,w,h,p,data){
  const narrow=w<700,left=narrow?43:80,right=w-(narrow?18:50),top=35,bottom=h-65,x=t=>left+t*(right-left),y=v=>bottom-v/2.4*(bottom-top);
  for(const tick of[0,1,2]){line(svg,left,y(tick),right,y(tick),RULE,1,"2 4");label(svg,left-9,y(tick)+4,tick,"end",MUTED);}
  for(const tick of[0,1/3,2/3,1])label(svg,x(tick),bottom+22,tick===1/3?"1/3":tick===2/3?"2/3":tick,"middle",MUTED,14);
  label(svg,left,16,"Effect on intention-to-vote score","start",MUTED,narrow?13:16);
  label(svg,(left+right)/2,h-12,"Voter ideology","middle",MUTED);
  const truth=[[0,2],[1/3,2],[1/3,1],[2/3,1],[2/3,0],[1,0]];
  el(svg,"path",{d:truth.map(([xx,yy],i)=>(i?"L":"M")+x(xx)+","+y(yy)).join(" "),fill:"none",stroke:MUTED,"stroke-width":2,"stroke-dasharray":"6 4"});
  el(svg,"path",{d:data.curve.map((d,i)=>(i?"L":"M")+x(d.x1)+","+y(d.prediction)).join(" "),fill:"none",stroke:BLUE,"stroke-width":2.7});
  const index=Math.min(data.curve.length-1,Math.floor(p*data.curve.length)),point=data.curve[index];
  line(svg,x(point.x1),bottom,x(point.x1),y(point.prediction),RUST,1,"3 3");diamond(svg,x(point.x1),y(point.prediction),6);
  const anchor=point.x1>.7?"end":"start",tx=x(point.x1)+(anchor==="end"?-10:10);
  label(svg,tx,Math.max(top+12,y(point.prediction)-14),num(point.prediction,2),anchor,RUST,15);
  // Separate labeled line samples remain meaningful without color.
  line(svg,right-(narrow?136:224),top+9,right-(narrow?115:196),top+9,BLUE,2.7);label(svg,right-(narrow?109:189),top+14,"Forest", "start",BLUE,13);
  line(svg,right-(narrow?63:98),top+9,right-(narrow?42:70),top+9,MUTED,2,"6 4");label(svg,right-(narrow?36:63),top+14,"Truth","start",MUTED,13);
  return "This slice holds assigned-canvasser ideology at 0.25 and varies voter ideology. The dashed line is known truth.";
}
export function drawForestScene(svg,w,h,p,mode,data){
  svg.replaceChildren();p=clamp(p);svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  if(mode==="curve")return curveScene(svg,w,h,p,data);
  if(mode==="adjustment")return adjustmentScene(svg,w,h,p);
  throw new Error("Unknown forest scene: "+mode);
}
