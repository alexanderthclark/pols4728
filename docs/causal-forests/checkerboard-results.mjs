const NS = 'http://www.w3.org/2000/svg';
const C = {blue:'#234e70',rust:'#a54f32',ink:'#242424',muted:'#606060',rule:'#767676',zero:'#f7f7f7'};
const clamp = x => Math.max(0,Math.min(1,x));
const smooth = x => {const t=clamp(x);return t*t*(3-2*t);};
const number = x => Number(x).toLocaleString('en-US');
const fixed = x => Number(x).toFixed(3);
const signed = x => (x<0?'−':'')+Math.abs(x).toFixed(3);
const color = value => {
  const t=clamp(value),lo=[247,247,247],hi=[35,78,112];
  return `rgb(${lo.map((v,i)=>Math.round(v+(hi[i]-v)*t)).join(',')})`;
};
function add(parent,tag,attrs={},content){
  const el=document.createElementNS(NS,tag);
  for(const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
  if(content!==undefined) el.textContent=content;
  parent.append(el);return el;
}
function label(parent,x,y,content,{size=14,anchor='start',fill=C.muted,...attrs}={}){
  return add(parent,'text',{x,y,'text-anchor':anchor,style:`font:${size}px Arial,Helvetica,sans-serif;fill:${fill}`,...attrs},content);
}
function line(parent,x1,y1,x2,y2,attrs={}){
  return add(parent,'line',{x1,y1,x2,y2,stroke:C.rule,'stroke-width':1,...attrs});
}
function frame(parent,x,y,side,{font=13,ticks=true,yTicks=true}={}){
  add(parent,'rect',{x,y,width:side,height:side,fill:'none',stroke:C.rule,'stroke-width':1});
  if(!ticks)return;
  for(const v of [0,.5,1]){
    const xx=x+v*side,yy=y+(1-v)*side;
    line(parent,xx,y+side,xx,y+side+4);
    label(parent,xx,y+side+18,String(v),{size:font,anchor:'middle'});
    if(yTicks){line(parent,x-4,yy,x,yy);label(parent,x-8,yy+font*.34,String(v),{size:font,anchor:'end'});}
  }
}
function truth(parent,x,y,side,font){
  for(let iy=0;iy<2;iy++) for(let ix=0;ix<2;ix++){
    const v=Number(ix===iy),xx=x+ix*side/2,yy=y+(1-iy)*side/2;
    add(parent,'rect',{x:xx,y:yy,width:side/2,height:side/2,fill:color(v),'data-truth':v});
    label(parent,xx+side/4,yy+side/4+font*.34,v?'+1':'0',{size:font,anchor:'middle',fill:v?'#fff':C.blue});
  }
}
function fitted(parent,defs,x,y,side,config,grid,reveal,index){
  const size=grid.size,cell=side/size,clipId=`checker-fit-clip-${index}`;
  const clip=add(defs,'clipPath',{id:clipId});
  add(clip,'rect',{x,y,width:side*reveal,height:side});
  const group=add(parent,'g',{'clip-path':`url(#${clipId})`,'data-fit-id':config.id});
  config.firstRun.predictions.forEach((value,k)=>{
    const ix=k%size,iy=Math.floor(k/size);
    add(group,'rect',{x:x+ix*cell,y:y+(size-1-iy)*cell,width:cell+.03,height:cell+.03,fill:color(value),'data-cate':value});
  });
}
function legend(parent,defs,x,y,width,height,vertical=false){
  const id='checker-effect-scale',gradient=add(defs,'linearGradient',{id,x1:'0%',y1:vertical?'100%':'0%',x2:vertical?'0%':'100%',y2:'0%'});
  add(gradient,'stop',{offset:'0%','stop-color':C.zero});
  add(gradient,'stop',{offset:'100%','stop-color':C.blue});
  add(parent,'rect',{x,y,width,height,fill:`url(#${id})`,stroke:'#dedede','stroke-width':.6});
  for(const v of [0,.5,1]){
    if(vertical)label(parent,x+width+7,y+(1-v)*height+4,v===1?'+1':String(v),{size:12});
    else label(parent,x+v*width,y+height+17,v===1?'+1':String(v),{size:12,anchor:'middle'});
  }
}
function configurations(data){
  const ids=data.displayConfigIds||['n2400-leaf75','n2400-leaf5'];
  const chosen=ids.map(id=>data.configs.find(config=>config.id===id));
  if(chosen.length!==2||chosen.some(config=>!config)) throw new Error('Checkerboard display requires two fitted configurations.');
  const count=data.grid.size**2;
  for(const config of chosen){
    if(config.firstRun.predictions.length!==count||config.firstRun.predictions.some(v=>!Number.isFinite(v))) throw new Error('Invalid checkerboard prediction grid.');
  }
  return chosen;
}

/** Actual GRF predictions, revealed in place; no cut or estimate is interpolated. */
export function drawCheckerboardResults(svg,width,height,progress,data){
  const fits=configurations(data),p=clamp(progress),narrow=width<700;
  const defs=add(svg,'defs');
  const root=add(svg,'g',{'data-checkerboard-results':'true'});
  const reveals=[smooth(p*2.7+.18),smooth((p-.30)/.50)];
  if(narrow){
    const left=41,gap=25,right=6;
    const side=Math.max(60,Math.min((width-left-right-gap)/2,height-173,200));
    const offset=Math.max(0,(height-(side+163))/2),y=offset+103;
    const xs=[left,left+side+gap];
    // A small exact truth surface leaves room for both learned maps, including
    // the completed reduced-motion state, on short and narrow screens.
    label(root,35,offset+11,'Truth',{size:12,anchor:'middle'});
    truth(root,13,offset+18,44,10);frame(root,13,offset+18,44,{ticks:false});
    const legendX=92,legendWidth=Math.min(150,width-legendX-15);
    label(root,legendX+legendWidth/2,offset+14,'Effect · score points',{size:12,anchor:'middle'});
    legend(root,defs,legendX,offset+28,legendWidth,9);
    const sameN=fits[0].n===fits[1].n,sameMinimum=fits[0].minNodeSize===fits[1].minNodeSize;
    label(root,(xs[0]+xs[1]+side)/2,offset+78,sameN?'min.node.size':sameMinimum?`min.node.size = ${fits[0].minNodeSize}`:'Fitted forests',{size:13,anchor:'middle',fill:C.blue});
    fits.forEach((config,i)=>{
      const title=sameN?String(config.minNodeSize):`n = ${number(config.n)}`;
      label(root,xs[i]+side/2,offset+98,title,{size:13,anchor:'middle',fill:C.blue});
      add(root,'rect',{x:xs[i],y,width:side,height:side,fill:'#fff'});
      fitted(root,defs,xs[i],y,side,config,data.grid,reveals[i],i);
      frame(root,xs[i],y,side,{font:11,yTicks:i===0});
      label(root,xs[i]+side/2,y+side+57,`Run RMSE ${fixed(config.firstRun.rmse)}`,{size:12,anchor:'middle',fill:C.blue});
    });
    label(root,(xs[0]+xs[1]+side)/2,y+side+38,'Voter ideology',{size:13,anchor:'middle'});
    label(root,11,y+side/2,'Canvasser ideology',{size:12,anchor:'middle',transform:`rotate(-90 11 ${y+side/2})`});
  }else{
    const gap=48,side=Math.min((width-60-65-2*gap)/3,height-112,300);
    const left=(width-(3*side+2*gap+40))/2+8,y=(height-side-66)/2+26;
    const xs=[left,left+side+gap,left+2*(side+gap)];
    label(root,xs[0]+side/2,y-30,'Known CATE',{size:16,anchor:'middle',fill:C.blue});
    label(root,xs[0]+side/2,y-11,'+1 in matching halves; 0 otherwise',{size:13,anchor:'middle'});
    truth(root,xs[0],y,side,28);frame(root,xs[0],y,side,{font:13});
    fits.forEach((config,i)=>{
      const x=xs[i+1];
      label(root,x+side/2,y-30,`min.node.size = ${config.minNodeSize}`,{size:16,anchor:'middle',fill:C.blue});
      label(root,x+side/2,y-11,`n = ${number(config.n)} · Run RMSE ${fixed(config.firstRun.rmse)}`,{size:13,anchor:'middle'});
      add(root,'rect',{x,y,width:side,height:side,fill:'#fff'});
      fitted(root,defs,x,y,side,config,data.grid,reveals[i],i);
      frame(root,x,y,side,{font:13,yTicks:false});
    });
    label(root,(xs[0]+xs[2]+side)/2,y+side+45,'Voter ideology',{size:15,anchor:'middle'});
    label(root,xs[0]-43,y+side/2,'Canvasser ideology',{size:15,anchor:'middle',transform:`rotate(-90 ${xs[0]-43} ${y+side/2})`});
    const lx=xs[2]+side+18;
    label(root,lx+6,y-11,'Effect',{size:12,anchor:'middle'});
    legend(root,defs,lx,y,12,side,true);
  }
  const values=fits.flatMap(config=>config.firstRun.predictions),min=Math.min(...values),max=Math.max(...values);
  const means=fits.map(config=>fixed(config.summary.rmseMean)).join(' vs ');
  const range=min<0||max>1?` Colors cap at 0–1; fitted range ${signed(min)} to ${signed(max)}.`:'';
  return `Across ${data.meta.nReplicates} datasets, mean CATE RMSE: ${means}. Constant 0.5 gives 0.500; lower is better.${range}`;
}
